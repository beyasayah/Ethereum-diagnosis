#!/usr/bin/env python3
"""
EVA-Guard dashboard — watches your already-running collector's output, runs Stage 1 (anomaly) +
Stage 2 (eclipse/dos classifier) on it, and serves a live local dashboard: per-node status, ML
flags, attack-type label and model confidence.

-----------------------------------------------------------------------------------------------
WHAT THIS DOES NOT DO

It does not start your Kurtosis/Docker Ethereum network. Spinning up an 8-node
geth/nethermind/lighthouse/teku devnet is your Kurtosis enclave's job (whatever `.yaml`/Kurtosis
package you already use for that) -- this app only *observes* it once it's running, the same way
your own collect_metrics.py does. If you want a one-command "start the network" button too, tell
me which Kurtosis package/command you use to launch it and I'll wire a start/stop control into
this same dashboard.

It also does not poll Prometheus or Docker directly for node metrics. Instead it watches the
*same raw files* your collect_metrics.py already writes (`raw/metrics_long.csv.gz`, `raw/rpc.csv`)
-- one collector, one source of truth, no duplicate load on Prometheus. It does call `docker ps`
once a cycle (best-effort, skipped silently if Docker isn't reachable from here) just to show
each node's container status alongside its metrics.

-----------------------------------------------------------------------------------------------
REQUIREMENTS

  pip install flask pandas numpy scikit-learn joblib

  Already running, in another terminal (your own existing script):
    python collect_metrics.py collect --enclave eva-guard --label live --interval 10 --duration 0

-----------------------------------------------------------------------------------------------
USAGE

  python dashboard_app.py \\
      --raw-dir /path/to/raw \\
      --stage1-dir /path/to/model/isolationforest/model \\
      --stage2-dir /path/to/model/classifier \\
      --port 8787

  Then open http://127.0.0.1:8787

If --stage1-dir/--stage2-dir are omitted or the model files aren't found, the dashboard still
runs and shows live node status -- just without ML scores/flags, and says so in the header.
"""
import argparse
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import deque

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, send_from_directory

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage1_features as s1f
from stage2_features import build_turnover_features, add_turnover

# correlation_agent.py / confirmation_agent.py / interpretation_agent.py live in the repo root
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_DIR not in sys.path:
    sys.path.append(REPO_DIR)
from confirmation_agent import confirm_event, MIN_CORROBORATING_SIGNALS, EPISODE_END_POLLS  # runs correlate_evidence() too
from correlation_agent import PAIR_GROUPS, BASELINE_WINDOW_S, CONFIRM_WINDOW_S

import io
import zlib

def safe_read_gzip_csv(path, **read_csv_kwargs):
    """Read complete CSV lines from complete or currently-open gzip members."""
    with open(path, "rb") as raw:
        data = raw.read()

    chunks = []
    remaining = data
    while remaining:
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        decompressed = decompressor.decompress(remaining)
        if decompressed:
            chunks.append(decompressed)
        if not decompressor.eof:
            break
        consumed = len(remaining) - len(decompressor.unused_data)
        if consumed <= 0:
            break
        remaining = decompressor.unused_data

    if not chunks:
        return pd.DataFrame()

    text = b"".join(chunks).decode("utf-8", errors="replace")
    last_newline = text.rfind("\n")
    if last_newline < 0:
        return pd.DataFrame()
    text = text[:last_newline + 1]
    return pd.read_csv(io.StringIO(text), **read_csv_kwargs)

# How much raw history to keep in memory, so counter rates and per-pair features span poll cycles
# even though each cycle only reads *new* rows off disk. (Unchanged 480s, so features stay the same.)
HISTORY_WINDOW_S = BASELINE_WINDOW_S + CONFIRM_WINDOW_S + 60   # 300 + 120 + 60 margin = 480s

# Stage-2 labels that count as an attack: only these go to the interpretation, correlation and
# confirmation agents (a Stage-1 anomaly that Stage 2 calls "normal" is not an attack).
ATTACK_LABELS = ("eclipse", "dos_p2p")

APP_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(APP_DIR, "static")

PAIRS = {
    "geth_lighthouse": ("el_geth", "cl_lighthouse", "geth", "lighthouse", range(1, 6)),
    "nethermind_teku": ("el_nethermind", "cl_teku", "nethermind", "teku", range(6, 9)),
}
NODE_TO_PAIR = {f"node-{i}": pair for pair, (_, _, _, _, rng) in PAIRS.items() for i in rng}

TIMELINE_MAXLEN = 500
CPU_CANDIDATES = ["el_cpu_sys", "el_cpu", "cl_cpu"]
MEM_CANDIDATES = ["el_mem_used", "el_mem", "cl_mem", "cl_jvm_heap", "el_dotnet_mem"]

SIMULATOR = None   # simulate_network.Replayer when started with --simulate
INTERPRETER = None  # Interpreter when started with --interpret

state_lock = threading.Lock()
STATE = {
    "nodes": {},             # node_name -> dict (see update_node_display below)
    "timeline": deque(maxlen=TIMELINE_MAXLEN),
    "docker": {},             # node_name -> {"status": "...", "names": [...]}
    "last_cycle_at": None,
    "models_loaded": {"stage1": {}, "stage2": {}},
    "errors": [],
}


# --------------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------------

TOP_N_FEATURES = 8
TOP_FEATURES = {}   # pair -> [feature names], most important first (Stage 2 only -- Stage 1's
                    # IsolationForest has no feature_importances_, see pick_display_features below)


def try_load_models(stage1_dir, stage2_dir):
    stage1, stage2 = {}, {}
    for pair in PAIRS:
        if stage1_dir:
            path = os.path.join(stage1_dir, f"if_{pair}.joblib")
            try:
                info = joblib.load(path)
                if "model" in info and "features" in info:
                    stage1[pair] = info
                else:
                    STATE["errors"].append(f"{path}: missing 'model'/'features' keys, skipping Stage 1 for {pair}")
            except Exception as e:
                STATE["errors"].append(f"Stage1 model for {pair} not loaded ({path}): {e}")
        if stage2_dir:
            path = os.path.join(stage2_dir, f"clf_{pair}.joblib")
            try:
                info = joblib.load(path)
                stage2[pair] = info
                model, feats = info["model"], info["features"]
                if hasattr(model, "feature_importances_"):
                    ranked = sorted(zip(feats, model.feature_importances_), key=lambda kv: -kv[1])
                    TOP_FEATURES[pair] = [f for f, _ in ranked[:TOP_N_FEATURES]]
            except Exception as e:
                STATE["errors"].append(f"Stage2 model for {pair} not loaded ({path}): {e}")
    return stage1, stage2


def pick_display_features(pair, x_row, stage2_info):
    """For a flagged node: the top-N features (by the trained classifier's own
    feature_importances_) with their live value vs. the training-time median -- i.e. 'why this
    looks like an attack', using the exact signal the model itself relied on, not a guess."""
    names = TOP_FEATURES.get(pair)
    if not names or x_row is None:
        return []
    fill_median = (stage2_info or {}).get("fill_median", {}) or {}
    out = []
    for name in names:
        if name not in x_row:
            continue
        val = x_row[name]
        out.append({
            "name": name,
            "value": None if pd.isna(val) else float(val),
            "median": fill_median.get(name),
        })
    return out


def fill_missing(X, feats, fill_median):
    X = X.copy()
    for f in feats:
        if f not in X.columns:
            X[f] = np.nan
    med = pd.Series(fill_median) if fill_median else X[feats].median()
    X[feats] = X[feats].fillna(med)
    return X


def score_stage1(X, info):
    feats = info["features"]
    Xf = fill_missing(X, feats, info.get("fill_median"))
    model = info["model"]
    score = -model.decision_function(Xf[feats])            # negated to match training's convention
    threshold = info.get("threshold")
    is_anomaly = (score > threshold) if threshold is not None else (model.predict(Xf[feats]) == -1)
    return is_anomaly, score


def score_stage2(X, info):
    feats = info["features"]
    Xf = fill_missing(X, feats, info.get("fill_median"))
    model = info["model"]
    pred = model.predict(Xf[feats])
    proba = model.predict_proba(Xf[feats])
    classes = list(model.classes_)
    conf = proba[np.arange(len(pred)), [classes.index(p) for p in pred]]
    return pred, conf


# --------------------------------------------------------------------------------------------
# Feature construction (same path as training -- see eva_guard_pipeline.py)
# --------------------------------------------------------------------------------------------

def pivot_wide(df):
    wide = {}
    for (layer, client), g in df.groupby(["layer", "client"], observed=True):
        w = g.pivot_table(index=["timestamp", "node_name", "label"], columns="metric",
                           values="value", aggfunc="last", observed=True).reset_index()
        w.columns.name = None
        w.columns = [str(c) for c in w.columns]
        wide[f"{layer}_{client}"] = w
    return wide


def build_pair_tables(wide, rpc_raw):
    rpc = s1f.build_rpc_features(rpc_raw)
    exp_feats = s1f.build_client_features(wide["exporter_exporter"], "exporter", verbose=False) \
        if "exporter_exporter" in wide else None
    turnover = build_turnover_features(rpc_raw)

    out = {}
    for pair, pair_config in PAIRS.items():
        el_name, cl_name = pair_config[:2]
        el = s1f.build_client_features(wide[el_name], el_name, verbose=False) if el_name in wide else None
        cl = s1f.build_client_features(wide[cl_name], cl_name, verbose=False) if cl_name in wide else None
        if el is None or cl is None:
            out[pair] = None
            continue
        X = s1f.build_node_table(el, cl, rpc, exp_feats)
        out[pair] = add_turnover(X, turnover)
    return out


def pick_first(row, candidates):
    for c in candidates:
        if c in row and pd.notna(row[c]):
            return float(row[c])
    return None


def json_safe(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if value is None or pd.isna(value):
        return None
    return value


# --------------------------------------------------------------------------------------------
# Interpretation agent (optional, --interpret): LLM hypothesis + explanation per flag episode
# --------------------------------------------------------------------------------------------

class Interpreter:
    """Runs interpretation_agent.interpret_event() on a background thread, so slow LLM calls never
    block the poll loop. A node that stays flagged gets flagged again every poll; to avoid one LLM
    call per poll, a node is only re-interpreted when its Stage-2 label changes or `cooldown_s`
    (in data time) has passed since its last interpretation."""

    def __init__(self, corpus_dir, cooldown_s=300.0, max_queue=20):
        import queue
        repo_dir = os.path.dirname(APP_DIR)
        if repo_dir not in sys.path:
            sys.path.append(repo_dir)            # interpretation_agent.py lives in the repo root
        import interpretation_agent as ia
        ia.check_llm()                           # raises with a clear message if the LLM isn't usable
        self.ia = ia
        self.model = ia.LLM_MODEL
        self.index = ia.load_or_build_index(corpus_dir)
        self.cooldown_s = cooldown_s
        self.queue = queue.Queue(maxsize=max_queue)
        self.last = {}                           # node -> (stage2_label, data timestamp)
        threading.Thread(target=self._worker, name="eva-interpreter", daemon=True).start()

    # Only nodes Stage 2 labels as an attack are interpreted. A Stage-1 anomaly that Stage 2 calls
    # "normal" (or that has no Stage-2 label) is not sent to the LLM.
    ATTACK_LABELS = ATTACK_LABELS

    def maybe_submit(self, event, node_state):
        """Called under state_lock for every new flag. Attaches a shared, in-place-updated
        `interpretation` dict to the event (and the node card) when an LLM call is queued."""
        node, label, ts = event["node_name"], event.get("stage2_label"), event["timestamp"]
        if label not in self.ATTACK_LABELS:
            event["interpretation"] = {"status": "skipped_not_attack"}
            node_state["interpretation"] = None   # don't leave an earlier attack's explanation on the card
            self.last.pop(node, None)              # a later attack on this node starts a new episode
            return
        prev = self.last.get(node)
        if prev and prev[0] == label and ts - prev[1] < self.cooldown_s:
            event["interpretation"] = {"status": "reused"}   # same episode as an earlier call
            return
        interp = {"status": "pending"}
        try:
            self.queue.put_nowait((event, interp))
        except Exception:
            event["interpretation"] = {"status": "dropped"}   # queue full: LLM can't keep up
            return
        self.last[node] = (label, ts)
        event["interpretation"] = interp
        node_state["interpretation"] = interp

    def _worker(self):
        while True:
            event, interp = self.queue.get()
            snapshot = {
                f["name"]: (f"{f['value']:.4g}" if f.get("value") is not None else "n/a") +
                           (f" (training median {f['median']:.4g})" if f.get("median") is not None else "")
                for f in event.get("top_features") or []
            }
            try:
                result = self.ia.interpret_event(event, snapshot, self.index)
                update = {"status": "done", **result}
                if result.get("fallback"):
                    msg = f"interpretation_agent: no LLM answer ({result.get('fallback_reason')})"
                    with state_lock:
                        if msg not in STATE["errors"]:
                            STATE["errors"] = STATE["errors"][-9:] + [msg]
            except Exception as e:
                update = {"status": "error", "explanation": f"{type(e).__name__}: {e}"}
                with state_lock:
                    STATE["errors"] = (STATE["errors"][-9:] +
                                       [f"interpretation_agent error for {event['node_name']}: {type(e).__name__}: {e}"])
            with state_lock:
                interp.update(update)
                if update.get("fallback") or update.get("status") == "error":
                    # no usable answer: let the node's next flag try again instead of reusing
                    # this failure for the whole cooldown
                    if self.last.get(event["node_name"], (None, None))[1] == event["timestamp"]:
                        self.last.pop(event["node_name"], None)


# --------------------------------------------------------------------------------------------
# Docker status (best-effort)
# --------------------------------------------------------------------------------------------

KURTOSIS_RE = re.compile(r"(?:^|[^a-z])(el|cl|vc)-(\d+)-([a-z0-9]+)-([a-z0-9]+)")


def fetch_docker_status():
    try:
        out = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Status}}"],
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if out.returncode != 0:
        return {}
    by_node = {}
    for line in out.stdout.splitlines():
        if "\t" not in line:
            continue
        name, status = line.split("\t", 1)
        m = KURTOSIS_RE.search(name.lower())
        if not m:
            continue
        layer, idx = m.group(1), int(m.group(2))
        node = f"node-{idx}"
        n = by_node.setdefault(node, {"containers": []})
        n["containers"].append({"name": name, "layer": layer, "status": status,
                                  "running": status.lower().startswith("up")})
    return by_node


# --------------------------------------------------------------------------------------------
# Background polling loop
# --------------------------------------------------------------------------------------------

# --------------------------------------------------------------------------------------------
# Correlation + confirmation agents: evidence-only check of each attack flag
# --------------------------------------------------------------------------------------------

def queue_confirmation(event, node_state, pending, episode=None):
    """Called under state_lock for each new attack flag. The shared `confirmation` dict is
    updated in place once the confirm window has passed, so the card and table both see it."""
    conf = {"verdict": "PENDING", "available": None, "corroborating": None, "signals": {},
            "needed": MIN_CORROBORATING_SIGNALS}
    event["confirmation"] = conf
    # A node that stays flagged gets a new flag (and a new 2-minute check) every poll. Keep the
    # card on the latest FINISHED verdict and just count the newer checks still running, instead
    # of replacing it with "confirming..." every poll.
    current = node_state.get("confirmation")
    if not current or current.get("verdict") == "PENDING":
        node_state["confirmation"] = conf
    node_state["confirmations_pending"] = node_state.get("confirmations_pending", 0) + 1
    # `episode` is this node's evidence accumulator for the current flagged episode (see
    # confirm_event(state=...)): signals that corroborated once stay counted until the node clears.
    pending.append((event, episode))


def _publish_confirmation(event, conf):
    """Show `conf` on the node card unless the card already shows a newer flag's decided verdict."""
    node_state = STATE["nodes"].get(event["node_name"])
    if node_state is None:
        return
    current = node_state.get("confirmation")
    if (current is None or current is conf or current.get("verdict") == "PENDING"
            or current.get("decided_for", 0) <= event["timestamp"]):
        conf["decided_for"] = event["timestamp"]
        node_state["confirmation"] = conf


def run_due_confirmations(pending, wide_buffer, rpc_buffer, metrics_newest, rpc_newest, force=False):
    """Re-evaluate every pending attack flag on every poll, with the data seen so far in its
    [t, t + CONFIRM_WINDOW_S] window (evidence accumulates per episode, see confirm_event(state=)).

      - as soon as the episode has MIN_CORROBORATING_SIGNALS corroborating signals, the flag is
        CONFIRMED right away -- no need to wait for the end of its window;
      - it keeps collecting until its window closes, so the count can still go up (2/6 -> 4/6);
      - when the window closes (or the replay ended, `force`), the flag gets its final verdict:
        CONFIRMED, NOT_CONFIRMED or INCONCLUSIVE.
    Called under state_lock."""
    for item in pending[:]:
        event, episode = item
        confirm_end = event["timestamp"] + CONFIRM_WINDOW_S
        window_closed = force or (metrics_newest >= confirm_end and rpc_newest >= confirm_end)
        conf = event["confirmation"]
        try:
            result = confirm_event({k: event[k] for k in ("node_name", "pair", "timestamp", "stage2_label")},
                                   wide_buffer, rpc_buffer, PAIR_GROUPS.get(event["pair"], []),
                                   state=episode)
            confirmed_now = result["n_signals_corroborating"] >= MIN_CORROBORATING_SIGNALS
            conf.update({"verdict": "CONFIRMED" if confirmed_now
                                    else (result["verdict"] if window_closed else "PENDING"),
                         "available": result["n_signals_available"],
                         "corroborating": result["n_signals_corroborating"],
                         "signals": json.loads(result["signal_detail"]),
                         "window_closed": window_closed})
        except Exception as e:
            conf.update({"verdict": "ERROR", "error": f"{type(e).__name__}: {e}"})
            STATE["errors"] = (STATE["errors"][-9:] +
                               [f"confirmation error for {event['node_name']}: {type(e).__name__}: {e}"])
            window_closed = True

        if conf["verdict"] != "PENDING":
            _publish_confirmation(event, conf)        # confirmed early, or final verdict
        if window_closed:
            pending.remove(item)
            node_state = STATE["nodes"].get(event["node_name"])
            if node_state is not None:
                node_state["confirmations_pending"] = max(0, node_state.get("confirmations_pending", 1) - 1)


def poll_loop(args, stage1_models, stage2_models):
    last_metrics_ts_seen = 0.0
    last_rpc_ts_seen = 0.0
    last_scored_ts = {}
    pending_confirmations = []
    episodes = {}          # node -> evidence accumulator of its current flagged episode
    clear_streak = {}      # node -> consecutive polls Stage 1 did NOT flag it
    metrics_path = os.path.join(args.raw_dir, "metrics_long.csv.gz")
    rpc_path = os.path.join(args.raw_dir, "rpc.csv")

    # Keep enough history for counter rates across poll cycles.
    metrics_buffer = pd.DataFrame()
    rpc_buffer = pd.DataFrame()

    while True:
        cycle_start = time.time()
        try:
            docker_status = {} if args.simulate else fetch_docker_status()
            with state_lock:
                STATE["docker"] = docker_status

            if not (os.path.exists(metrics_path) and os.path.exists(rpc_path)):
                with state_lock:
                    STATE["errors"] = (STATE["errors"][-9:] +
                                        [f"waiting for {metrics_path} / {rpc_path} to exist..."])
                time.sleep(args.interval)
                continue
            with state_lock:
                STATE["errors"] = [e for e in STATE["errors"] if not e.startswith("waiting for ")]

            metrics_all = safe_read_gzip_csv(metrics_path,
                  dtype={"label": "category", "node_name": "category", "layer": "category",
                         "client": "category", "job": "category", "instance": "category",
                         "metric": "category", "value": "string"})
            if not metrics_all.empty:
                metrics_all["value"] = pd.to_numeric(metrics_all["value"], errors="coerce")
                df = metrics_all[metrics_all["timestamp"] >= last_metrics_ts_seen]
            else:
                df = metrics_all

            rpc_raw_full = pd.read_csv(rpc_path, on_bad_lines="skip")
            rpc_raw = rpc_raw_full[rpc_raw_full["timestamp"] >= last_rpc_ts_seen]

            metrics_count = len(metrics_buffer)
            rpc_count = len(rpc_buffer)
            if not df.empty:
                metrics_buffer = pd.concat([metrics_buffer, df], ignore_index=True).drop_duplicates()
                last_metrics_ts_seen = max(last_metrics_ts_seen, float(df["timestamp"].max()))
            if not rpc_raw.empty:
                rpc_buffer = pd.concat([rpc_buffer, rpc_raw], ignore_index=True).drop_duplicates()
                last_rpc_ts_seen = max(last_rpc_ts_seen, float(rpc_raw["timestamp"].max()))
            metrics_added = len(metrics_buffer) > metrics_count
            rpc_added = len(rpc_buffer) > rpc_count

            cutoff = time.time() - HISTORY_WINDOW_S
            newest = max(
                [v for v in (metrics_buffer["timestamp"].max() if not metrics_buffer.empty else None,
                             rpc_buffer["timestamp"].max() if not rpc_buffer.empty else None) if v is not None],
                default=None,
            )
            if newest is not None:
                cutoff = newest - HISTORY_WINDOW_S
            if not metrics_buffer.empty:
                metrics_buffer = metrics_buffer[metrics_buffer["timestamp"] >= cutoff]
            if not rpc_buffer.empty:
                rpc_buffer = rpc_buffer[rpc_buffer["timestamp"] >= cutoff]

            if not metrics_added and not rpc_added:
                if (pending_confirmations and SIMULATOR and SIMULATOR.status.get("finished")
                        and not metrics_buffer.empty and not rpc_buffer.empty):
                    # replay is over: no more data will come, decide the remaining flags now
                    wide_final = pivot_wide(metrics_buffer)
                    with state_lock:
                        run_due_confirmations(pending_confirmations, wide_final, rpc_buffer,
                                              metrics_buffer["timestamp"].max(),
                                              rpc_buffer["timestamp"].max(), force=True)
                time.sleep(max(0.5, args.interval - (time.time() - cycle_start)))
                continue

            if metrics_buffer.empty or rpc_buffer.empty:
                time.sleep(max(0.5, args.interval - (time.time() - cycle_start)))
                continue

            wide_buffer = pivot_wide(metrics_buffer)
            tables = build_pair_tables(wide_buffer, rpc_buffer)

            latest_rpc = rpc_buffer.sort_values("timestamp").groupby("node_name", observed=True).tail(1)
            latest_rpc = latest_rpc.set_index("node_name")

            new_flags = []
            with state_lock:
                for pair, pair_config in PAIRS.items():
                    el_c, cl_c, node_range = pair_config[2:]
                    X = tables.get(pair)
                    latest_X = None
                    if X is not None and not X.empty:
                        latest_X = X.sort_values("timestamp").groupby("node_name", observed=True).tail(1).set_index("node_name")

                    for i in node_range:
                        node = f"node-{i}"
                        rpc_row = latest_rpc.loc[node] if node in latest_rpc.index else None
                        x_row = latest_X.loc[node] if (latest_X is not None and node in latest_X.index) else None

                        node_state = STATE["nodes"].setdefault(node, {})
                        node_state["node_name"] = node
                        node_state["el_client"] = el_c
                        node_state["cl_client"] = cl_c
                        if rpc_row is not None:
                            node_state["el_up"] = rpc_row.get("el_up")
                            node_state["cl_up"] = rpc_row.get("cl_up")
                            node_state["el_peers"] = rpc_row.get("el_peers")
                            node_state["cl_peers_connected"] = rpc_row.get("cl_peers_connected")
                            node_state["el_head_block"] = rpc_row.get("el_block_number")
                            node_state["cl_head_slot"] = rpc_row.get("cl_head_slot")
                            node_state["cl_sync_distance"] = rpc_row.get("cl_sync_distance")
                            node_state["cl_is_syncing"] = rpc_row.get("cl_is_syncing")
                            node_state["el_rpc_ms"] = rpc_row.get("el_block_number_ms")
                            node_state["cl_rpc_ms"] = rpc_row.get("cl_syncing_ms")
                        if x_row is not None:
                            node_state["cpu"] = pick_first(x_row, CPU_CANDIDATES)
                            node_state["mem"] = pick_first(x_row, MEM_CANDIDATES)

                        node_state.setdefault("flagged", False)
                        node_state.setdefault("stage1_score", None)
                        node_state.setdefault("stage2_label", None)
                        node_state.setdefault("stage2_confidence", None)
                        node_state.setdefault("top_features", [])
                        node_state.setdefault("flag_timestamp", None)
                        node_state.setdefault("confirmation", None)

                    if X is None or X.empty or pair not in stage1_models:
                        continue

                    latest_metric_ts = metrics_buffer["timestamp"].max()
                    complete_rows = X[X["timestamp"] < latest_metric_ts]
                    new_rows = complete_rows[complete_rows.apply(
                        lambda row: row["timestamp"] > last_scored_ts.get((pair, row["node_name"]), 0),
                        axis=1,
                    )]
                    if new_rows.empty:
                        continue
                    new_rows = (new_rows.sort_values("timestamp")
                                .groupby("node_name", observed=True).tail(1)
                                .reset_index(drop=True))
                    is_anomaly, score = score_stage1(new_rows, stage1_models[pair])
                    anomalous_rows = np.flatnonzero(is_anomaly)
                    if len(anomalous_rows) and pair in stage2_models:
                        pred_a, conf_a = score_stage2(new_rows.iloc[anomalous_rows], stage2_models[pair])
                        stage2_by_pos = {
                            int(pos): (str(pred), float(conf))
                            for pos, pred, conf in zip(anomalous_rows, pred_a, conf_a)
                        }
                    else:
                        stage2_by_pos = {}

                    for pos, row in new_rows.iterrows():
                        node = str(row["node_name"])
                        last_scored_ts[(pair, node)] = float(row["timestamp"])
                        node_state = STATE["nodes"].setdefault(node, {})
                        node_state["stage1_score"] = float(score[pos])
                        node_state["flagged"] = bool(is_anomaly[pos])
                        node_state["stage2_label"] = None
                        node_state["stage2_confidence"] = None
                        node_state["top_features"] = []
                        node_state["flag_timestamp"] = float(row["timestamp"])

                        if not is_anomaly[pos]:
                            clear_streak[node] = clear_streak.get(node, 0) + 1
                            if clear_streak[node] >= EPISODE_END_POLLS:
                                episodes.pop(node, None)   # cleared long enough: episode over
                            continue
                        clear_streak[node] = 0

                        node_state["top_features"] = pick_display_features(
                            pair, row, stage2_models.get(pair))
                        if pos in stage2_by_pos:
                            node_state["stage2_label"], node_state["stage2_confidence"] = stage2_by_pos[pos]

                        event = {
                            "timestamp": float(row["timestamp"]),
                            "node_name": node, "pair": pair,
                            "stage1_score": node_state["stage1_score"],
                            "stage2_label": node_state["stage2_label"],
                            "stage2_confidence": node_state["stage2_confidence"],
                            "top_features": node_state["top_features"],
                        }
                        if INTERPRETER is not None:
                            INTERPRETER.maybe_submit(event, node_state)
                        if event["stage2_label"] in ATTACK_LABELS:
                            queue_confirmation(event, node_state, pending_confirmations,
                                               episode=episodes.setdefault(node, {}))
                        else:
                            event["confirmation"] = None
                            node_state["confirmation"] = None   # no stale verdict on a normal node
                            node_state["confirmations_pending"] = 0
                        new_flags.append(event)

                replay_over = bool(SIMULATOR and SIMULATOR.status.get("finished"))
                run_due_confirmations(pending_confirmations, wide_buffer, rpc_buffer,
                                      metrics_buffer["timestamp"].max(), rpc_buffer["timestamp"].max(),
                                      force=replay_over)

                for e in new_flags:
                    STATE["timeline"].append(e)
                STATE["last_cycle_at"] = time.time()

        except Exception as e:
            with state_lock:
                STATE["errors"] = (STATE["errors"][-9:] + [f"cycle error: {type(e).__name__}: {e}"])

        time.sleep(max(0.5, args.interval - (time.time() - cycle_start)))


# --------------------------------------------------------------------------------------------
# Flask app
# --------------------------------------------------------------------------------------------

app = Flask(__name__, static_folder=None)


@app.route("/")
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/static/<path:path>")
def static_files(path):
    return send_from_directory(STATIC_DIR, path)


@app.route("/api/state")
def api_state():
    with state_lock:
        docker = STATE["docker"]
        nodes = []
        for node, n in sorted(STATE["nodes"].items(), key=lambda kv: int(kv[0].split("-")[1])):
            row = dict(n)
            row["docker"] = docker.get(node, {}).get("containers", [])
            nodes.append(json_safe(row))
        return jsonify({
            "nodes": nodes,
            "last_cycle_at": STATE["last_cycle_at"],
            "models_loaded": STATE["models_loaded"],
            "errors": STATE["errors"][-5:],
            "simulation": dict(SIMULATOR.status) if SIMULATOR else None,
            "interpretation": ({"enabled": True, "model": INTERPRETER.model,
                                "queued": INTERPRETER.queue.qsize()} if INTERPRETER else {"enabled": False}),
        })


@app.route("/api/timeline")
def api_timeline():
    with state_lock:
        return jsonify({"events": json_safe(list(STATE["timeline"])[-200:])})


def port_in_use(host, port):
    """True if something is already listening on host:port. On Windows a second Flask server can
    bind the same port without an error, and the browser keeps talking to the OLD one, so check
    before starting anything."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((probe_host, port)) == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=None, help="folder with metrics_long.csv.gz + rpc.csv (your collector's --out dir); "
                                                    "with --simulate, where the replayed files are written (default: <repo>/sim_raw)")
    ap.add_argument("--stage1-dir", default=None, help="folder with if_<pair>.joblib")
    ap.add_argument("--stage2-dir", default=None, help="folder with clf_<pair>.joblib")
    ap.add_argument("--interval", type=int, default=10)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    sim = ap.add_argument_group("simulation (replay a recorded run instead of a live enclave)")
    sim.add_argument("--simulate", default=None, metavar="SCENARIO",
                     help="replay a recorded run instead of reading a live collector: ec, dos, a folder "
                          "inside --data-dir (e.g. ec/attack_window), or a folder path")
    sim.add_argument("--data-dir", default=None, help="folder holding ec/ and dos/ (default: <repo>/data)")
    sim.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier (1 = real time)")
    sim.add_argument("--max-gap", type=float, default=30.0, help="cap on any single wait between replayed polls, seconds")
    sim.add_argument("--loop", action="store_true", help="restart the replay when the recording ends")
    llm = ap.add_argument_group("interpretation agent (LLM hypothesis per flag; local Ollama, llama3.2:3b)")
    llm.add_argument("--interpret", action="store_true",
                     help="explain each new flag episode with interpretation_agent.py (local Ollama, llama3.2:3b)")
    llm.add_argument("--corpus-dir", default=None, help="RAG corpus folder (default: <repo>/corpus)")
    llm.add_argument("--interpret-cooldown", type=float, default=300.0,
                     help="seconds (data time) before re-interpreting a node that stays flagged with the same label")
    args = ap.parse_args()

    if port_in_use(args.host, args.port):
        sys.exit(f"Port {args.port} is already in use -- another EVA-Guard dashboard is probably still "
                 f"running (look for its terminal and press Ctrl+C, or end the python.exe process in "
                 f"Task Manager). Or start this one on another port, e.g. --port {args.port + 1}.")

    global INTERPRETER
    if args.interpret:
        corpus_dir = args.corpus_dir or os.path.join(os.path.dirname(APP_DIR), "corpus")
        try:
            INTERPRETER = Interpreter(corpus_dir, cooldown_s=args.interpret_cooldown)
            print(f"[llm] interpretation agent on ({INTERPRETER.ia.BACKEND}, model {INTERPRETER.model}, corpus {corpus_dir})")
        except Exception as e:
            msg = f"interpretation agent disabled: {type(e).__name__}: {e}"
            STATE["errors"].append(msg)
            print(f"[llm] {msg}")

    global SIMULATOR
    if args.simulate:
        from simulate_network import Replayer, DEFAULT_DATA_DIR
        repo_dir = os.path.dirname(APP_DIR)
        # one folder per port, so two dashboards can never overwrite each other's replay
        args.raw_dir = args.raw_dir or os.path.join(repo_dir, "sim_raw", f"port-{args.port}")
        SIMULATOR = Replayer(args.simulate, args.data_dir or DEFAULT_DATA_DIR, args.raw_dir,
                             speed=args.speed, max_gap=args.max_gap, loop=args.loop)
        # the dashboard's poll interval must not be slower than the sped-up replay's 10s polls
        args.interval = max(1, min(args.interval, int(10 / max(args.speed, 1))))
        SIMULATOR.start_thread()
        print(f"[sim] replaying scenario '{args.simulate}' at {args.speed:g}x into {args.raw_dir} "
              f"(Docker status disabled)")
    elif not args.raw_dir:
        ap.error("--raw-dir is required unless --simulate is given")

    stage1_models, stage2_models = try_load_models(args.stage1_dir, args.stage2_dir)
    STATE["models_loaded"]["stage1"] = {k: True for k in stage1_models}
    STATE["models_loaded"]["stage2"] = {k: True for k in stage2_models}
    for pair in PAIRS:
        if pair not in stage1_models:
            print(f"[info] Stage1 model for {pair} not loaded -- that pair will show metrics only, no flags")
        if pair not in stage2_models:
            print(f"[info] Stage2 model for {pair} not loaded -- flagged nodes won't get an attack-type label")

    t = threading.Thread(target=poll_loop, args=(args, stage1_models, stage2_models), daemon=True)
    t.start()

    print(f"EVA-Guard dashboard on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
