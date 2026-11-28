# EVA-Guard live dashboard

Watches your already-running collector, runs Stage 1 (anomaly) + Stage 2 (eclipse/dos classifier)
on the live stream, and shows a local web dashboard: per-node status, ML flags, attack-type label
and model confidence.

## What's in here

- `dashboard_app.py` -- the Flask backend + background polling loop. This is the only thing you run.
- `stage1_features.py` -- your Stage-1 feature builder (copied in as of your latest upload, exporter group included).
- `stage2_features.py` -- the peer-turnover feature module (Stage 2 only).
- `simulate_network.py` -- replays a recorded run from `data/` as if the network were live (see
  "Simulation mode").
- `static/index.html` -- the dashboard page (vanilla JS, polls the backend every 5s, no build step).
- `requirements.txt`

## What this does NOT do

It does not start your Kurtosis/Docker Ethereum network -- that's still your enclave's job, however
you currently launch it. This only *observes* a network that's already running, the same way your
own `collect_metrics.py` does. If you want a "start/stop the network" control built into the same
dashboard, tell me the Kurtosis command/package you use and I'll add it.

It also does not call Prometheus or the RPC/beacon APIs itself. It watches the exact same output
files your collector already writes (`raw/metrics_long.csv.gz`, `raw/rpc.csv`) -- one collector,
one source of truth. It does call `docker ps` once a cycle, best-effort, just to show each node's
container status next to its metrics; if Docker isn't reachable from wherever you run this, that
part is silently skipped and everything else still works.

## Setup

```bash
pip install -r requirements.txt
```

## Run

1. In one terminal, your collector must already be running (this is your own script, unchanged):

```bash
python collect_metrics.py collect --enclave eva-guard --label live --interval 10 --duration 0
```

2. In another terminal, start the dashboard, pointing it at the same `raw/` folder and (optionally)
   your trained models:

```bash
python dashboard_app.py \
    --raw-dir /path/to/raw \
    --stage1-dir /path/to/model/isolationforest/model \
    --stage2-dir /path/to/model/classifier \
    --port 8787
```

3. Open http://127.0.0.1:8787 in a browser. It polls every 5 seconds.

If you omit `--stage1-dir`/`--stage2-dir`, or a `.joblib` file can't be loaded, the dashboard still
runs and shows live node status -- just without ML scores/flags for that client pair, and it tells
you why in the yellow banner at the top.

## Simulation mode (no Docker / Kurtosis needed)

To test without starting the enclave, replay a recorded run from `data/` as if the network were
live. `simulate_network.py` writes `data/<scenario>/` into a folder one poll at a time, in real time
and in exactly the collector's format, with timestamps shifted to "now". The dashboard reads that
folder the same way it reads a live collector.

```bash
# eclipse run
python dashboard_app.py --simulate ec  --stage1-dir ../model/isolationforest/model --stage2-dir ../model/classifier
# DoS run, 5x faster than real time, restarting when it ends
python dashboard_app.py --simulate dos --speed 5 --loop --stage1-dir ../model/isolationforest/model --stage2-dir ../model/classifier
```

- Replayed files go to `<repo>/sim_raw/port-<port>/` (override with `--raw-dir`), which is wiped on start. The dashboard refuses to start if its port is already taken, so a forgotten earlier dashboard can't steal the page.
  Docker status is turned off in this mode.
- `--data-dir` points at the folder holding `ec/` and `dos/` (default `<repo>/data`).
- `--simulate` also accepts any folder inside `data/`, or a full path to a folder holding
  `metrics_long.csv.gz` (and ideally `rpc.csv`). For example, `--simulate ec/attack_window` replays
  only the eclipse attack window cut by `data/ec/inspectdata.ipynb`.
- `--max-gap 30` caps the wait for long gaps in the recording (`data/ec` has a ~3-minute gap).
- To run the replay on its own, e.g. to feed `eva_guard_pipeline.py watch`, use
  `python simulate_network.py --scenario dos --out-dir ../sim_raw`.
- The header shows a purple **SIMULATION** tag with replay progress.

**If a scenario has no `rpc.csv`,** the simulator builds a stand-in from the
Prometheus metrics in the same run (up, peer counts, head block/slot, sync distance, is_syncing).
Checked against the real `data/dos/rpc.csv`, those columns match exactly, except block/slot, which
are within ±2 about 90% of the time because of scrape timing. What it cannot rebuild:
- The raw peer-ID lists, so the Stage-2 peer-turnover features are empty.
- RPC latencies and errors.
- `el_peers_inbound`/`outbound` for nethermind.

Both `data/ec/` and `data/dos/` now include their real `rpc.csv`, so this fallback isn't used for them.

## Correlation + confirmation (evidence check of each attack flag)

Every flag that Stage 2 labels `eclipse` or `dos_p2p` is checked by two agents in the repo root,
using only evidence columns the ML models never saw:

- **`correlation_agent.py`** gathers the evidence. It compares the 5 minutes before the flag with
  the 2 minutes after it, for up to 6 independent signals: attestation participation,
  exporter sync distance and sync percentage, beacon RPC sync distance and `is_syncing`, and the
  node's head block versus the other nodes of its client pair.
- **`confirmation_agent.py`** decides: **CONFIRMED** if at least 2 signals moved the bad way,
  **NOT_CONFIRMED** if evidence was there but not enough of it, **INCONCLUSIVE** if there was no
  usable evidence.

On the dashboard, an attack card shows "confirming…" until the 2-minute window has passed, then
the verdict (e.g. "confirmed (2/6 signals)") with a yes / no / no-data line per signal. The
Recent flags table has a **Confirmation** column. Nodes 6-8 have at most 5 signals (Teku has no
participation metric). Flags that Stage 2 calls `normal` are not checked.

To check a completed run without the dashboard:

```bash
python ../confirmation_agent.py --detections ../detections.csv --raw-dir ../raw --out confirmations.csv
```

## AI interpretation (optional, `--interpret`)

Adds `interpretation_agent.py` (repo root) to the dashboard. For each new flag episode it sends
the following to a local LLM (`llama3.2:3b` in Ollama, on this machine):
- the Stage-1 score,
- the Stage-2 label and confidence,
- the top features with their training medians,
- matching passages from `corpus/`.

**How the answer is grounded (RAG)**
- **Corpus.** Every `.pdf`, `.md` and `.txt` in `corpus/` is split into passages: by sentence and
  page for the papers, by heading for the notes. The papers' reference lists are dropped.
- **Retrieval.** Each flag gets 6 passages, ranked against its own top features and Stage-2 label.
  There is always at least one passage on each attack type, and at most 2 from any one document, so
  the papers are used, not only `attack_notes.md`.
- **Prompt.** The passages are numbered. The LLM must answer only from them and the feature values,
  and cite a passage number like `[2]` after each claim.

The **AI interpretation** box on a flagged node's card shows:
- the hypothesis (`eclipse` / `dos_p2p` / `normal` / `uncertain`), with a note when it disagrees
  with Stage 2;
- the explanation, with its `[n]` citations;
- an evidence list matching each feature value to a passage;
- each cited passage, expandable to show the document, the page or section, and an excerpt.

The answer is marked **"not grounded"** if it cites no real passage. It shows **"no LLM answer"** if
Ollama failed or the reply wasn't valid JSON, rather than copying the Stage-2 label. The **LLM
hypothesis** column of the Recent flags table shows the hypothesis and how many passages it cites.
The hypothesis is only an explanation: it never changes the ML flag or label.

```powershell
# once: Ollama running (desktop app) and the model pulled
#   ollama pull llama3.2:3b
python dashboard_app.py --simulate ec --interpret --stage1-dir ../model/isolationforest/model --stage2-dir ../model/classifier
```

- **Background calls.** LLM calls run on a background thread, so a slow or unreachable API never
  holds up detection. Cards show "interpreting…" until the answer arrives.
- **One call per episode.** A node that stays flagged is re-flagged on every poll, but it only gets
  a new LLM call when its Stage-2 label changes or after `--interpret-cooldown` seconds
  (default 300, in data time). Other flags in the same episode show "(same episode)". In a DoS
  replay this turned 123 flags into 19 calls.
- **Corpus location.** `--corpus-dir` defaults to `<repo>/corpus`. The TF-IDF index is cached as
  `corpus/.index_cache.joblib` and rebuilt automatically when files in `corpus/` are added,
  removed or changed.
- **Backend.** Always the local Ollama at `http://localhost:11434` with `llama3.2:3b`: no API key,
  nothing leaves your machine. The first answer takes longer (about 1-2 minutes) because Ollama
  loads the model into memory; after that, answers take a few seconds.
- **Not ready.** If Ollama isn't running, `llama3.2:3b` isn't pulled, or the corpus is empty, the
  dashboard runs without interpretation and the yellow banner says what to fix.
- **Changing the model.** Edit `LLM_MODEL` at the top of `interpretation_agent.py` (and pull that
  model first with `ollama pull <name>`).

## Feature monitoring ("why was this flagged")

Every flagged node's card shows a "Top features driving this" panel: the Stage-2 classifier's own
top-8 features by `feature_importances_`, each with its live value next to the training-time
median from the model's `fill_median`. This is pulled from the exact classifier that produced the
label, not a separate guess -- if the model's top feature for `eclipse` is `el_peer_new_ratio` and
the live value is way above its median, that's what's shown, live, under the node. Only appears
for pairs with a loaded Stage-2 model (Stage 1's IsolationForest has no `feature_importances_`, so
unflagged/Stage-1-only nodes don't get this panel).

## One thing to check

`dashboard_app.py` assumes your `if_<pair>.joblib` files are a dict with at least `{"model":
<IsolationForest>, "features": [...]}` -- the same shape your `clf_<pair>.joblib` (Stage 2) files
already use. Your `inspect_model_features.ipynb` only confirms the `"features"` key; if your
IF-training notebook saved a different structure (e.g. the key is spelled differently, or `model`
isn't top-level), `try_load_models()` in `dashboard_app.py` will log a one-line error instead of
crashing, and that pair will just run without Stage-1 flags until you fix the key names (or tell me
what the real structure is and I'll adjust the loader).
