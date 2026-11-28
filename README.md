cd C:\Users\LENOVO\Desktop\eva_guard\eva_guard_dashboard
python dashboard_app.py --simulate ec/attack_window --stage1-dir ../model/isolationforest/model --stage2-dir ../model/classifier


python dashboard_app.py --simulate ec --interpret --stage1-dir ../model/isolationforest/model --stage2-dir ../model/classifier


# EVA-Guard

Agentic blockchain-security pipeline for an 8-node Ethereum devnet (nodes 1-5: geth/lighthouse
with validators; nodes 6-8: nethermind/teku without): Stage 1 (anomaly) + Stage 2 (eclipse/dos
classifier) detection, an independent evidence-only confirmation agent, and either a one-shot/CLI
batch tool or a live local dashboard.

```
eva_guard/
├── raw/                            your collector writes here (see raw/README.md)
├── model/
│   ├── isolationforest/model/      Stage-1 .joblib files (see that folder's README.md)
│   └── classifier/                 Stage-2 .joblib files (see that folder's README.md)
├── stage1_features.py              shared feature builder (training + live, same file)
├── stage2_features.py              shared peer-turnover feature builder
├── confirmation_agent.py           evidence-only confirmation (EVIDENCE_METRICS, confirm_event)
├── eva_guard_pipeline.py           standalone CLI: score-run (batch) / watch (live, JSONL alerts)
└── eva_guard_dashboard/            local live web dashboard (separate, self-contained copy)
```

cd C:\Users\LENOVO\Desktop\eva_guard\eva_guard_dashboard
python dashboard_app.py --simulate ec --interpret --stage1-dir ../model/isolationforest/model --stage2-dir ../model/classifier

## Setup

```bash
pip install -r requirements.txt
```

(`eva_guard_dashboard/requirements.txt` is identical -- it's self-contained so that folder can be
zipped and handed to someone else on its own.)

## Which tool do I run?

- **`eva_guard_pipeline.py`** -- no browser, just CSV/JSONL output. Use `score-run` to score a
  completed run in one shot, or `watch` to tail a live collector and append alerts as they happen.
- **`eva_guard_dashboard/dashboard_app.py`** -- a live local web page: per-node status, Docker
  container state, flags, model confidence, "why was this flagged" feature importances, and the
  confirmation verdict, all auto-refreshing every 5s.

Both read the exact same `raw/` folder and `model/` files -- pick whichever output format you want,
or run both at once (they don't interfere; they only read, never write to `raw/`).

### 1) Score a completed run

```bash
python eva_guard_pipeline.py score-run \
    --raw-dir raw \
    --stage1-dir model/isolationforest/model \
    --stage2-dir model/classifier \
    --out detections.csv
```

### 2) Watch a live collector, write alerts as JSON lines

```bash
python eva_guard_pipeline.py watch \
    --raw-dir raw \
    --stage1-dir model/isolationforest/model \
    --stage2-dir model/classifier \
    --out detections.jsonl --interval 10
```

### 3) Live dashboard

```bash
python eva_guard_dashboard/dashboard_app.py \
    --raw-dir raw \
    --stage1-dir model/isolationforest/model \
    --stage2-dir model/classifier \
    --port 8787
```

Then open http://127.0.0.1:8787 (polls every 5s). See `eva_guard_dashboard/README.md` for what
each panel shows.

In every case, your own `collect_metrics.py` must already be running somewhere, writing into
whatever folder you pass as `--raw-dir` -- none of these tools start your Kurtosis/Docker network
or poll Prometheus/RPC themselves; they only read your collector's output.

## How detection + confirmation fit together

1. **Stage 1** (`IsolationForest`, per client-pair) flags anomalous rows using engineered
   connectivity/peer-turnover/resource features (`stage1_features.py` / `stage2_features.py`).
2. **Stage 2** (`RandomForestClassifier`) labels a flagged row `eclipse` or `dos_p2p`, with a
   confidence score.
3. **Confirmation agent** (`confirmation_agent.py`) independently checks that flag using
   *evidence* columns the ML features never saw -- `beacon_participation_*`, `eth_con_sync_*`,
   `cl_sync_distance`, `cl_is_syncing`, `chain_head_block` / `ethereum_best_known_block_number` --
   comparing a 5-minute baseline window to a 2-minute confirm window. Verdict is `CONFIRMED`,
   `NOT_CONFIRMED`, or `INCONCLUSIVE`, with a signal count either way.

This separation is the project's actual point: if confirmation re-checked the same features
Stage 1/2 already used, it would just be asking the model to grade its own homework.

## One thing to double-check against your real data

`confirmation_agent.py`'s own docstring flags this: `eth_con_sync_percentage`'s exact Prometheus
metric name is inferred from `collect_metrics.py`'s `KEEP_METRICS` wildcard, not confirmed against
a real run. A quick `print(wide["exporter_exporter"].columns.tolist())` on live data will tell you
if it needs adjusting.
