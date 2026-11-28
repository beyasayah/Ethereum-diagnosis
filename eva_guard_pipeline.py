"""
eva_guard_pipeline.py — Stage 1 (anomaly) + Stage 2 (attack-type) inference pipeline.

This is the "wiring" step: given a run's raw collector output (or, in --watch mode, a growing
one), it reproduces the exact same feature-engineering path used for training
(stage1_features.py + stage2_features.py), loads the saved if_*.joblib / clf_*.joblib models, and
emits one structured detection event per (node, timestamp, client-pair) where Stage 1 flags an
anomaly -- enriched with Stage 2's attack-type guess when it does.

It does NOT look at evidence columns (beacon_participation_*, eth_con_sync_*, cl_sync_distance,
cl_is_syncing, chain_head_*) anywhere for detection. Those are reserved for confirmation_agent.py,
on purpose -- mixing them into Stage 1/2's own features would let the confirmation step re-check
the same signal the detector already used, instead of an independent one.

Confirmation IS wired in here, though, as a separate pass after detection: every Stage-1-flagged
DetectionEvent gets an independent confirm_event() call (CONFIRMED / NOT_CONFIRMED / INCONCLUSIVE),
added as extra columns/fields alongside the Stage1/2 output -- never feeding into it.

-----------------------------------------------------------------------------------------------
USAGE

  # 1) Score a completed run's raw/ folder in one shot (same filtering the FE notebook does):
  python eva_guard_pipeline.py score-run \\
      --raw-dir /path/to/ec_a/run2/raw \\
      --stage1-dir /path/to/model/isolationforest/model \\
      --stage2-dir /path/to/model/classifier \\
      --out detections.csv

  # 2) Live mode: poll a collector's output directory every N seconds, score only new rows,
  #    append new detection events as they appear (Ctrl+C to stop):
  python eva_guard_pipeline.py watch \\
      --raw-dir /path/to/live/raw \\
      --stage1-dir /path/to/model/isolationforest/model \\
      --stage2-dir /path/to/model/classifier \\
      --out detections.jsonl --interval 10

-----------------------------------------------------------------------------------------------
EXPECTED MODEL FILES

  stage1-dir/if_geth_lighthouse.joblib, if_nethermind_teku.joblib
      dict with at least {"model": <IsolationForest>, "features": [...]}.
      Optional keys honored if present: "fill_median" (dict, same role as Stage 2's), "threshold"
      (float; if absent, falls back to sklearn's own .predict() which uses its internal offset).
      >>> Check this against however your actual IF-training notebook saved these -- I don't have
      >>> that notebook's save cell in front of me, only the Stage-2 one, so confirm the key names
      >>> match (rename load_stage1_model() below in 30 seconds if not).

  stage2-dir/clf_geth_lighthouse.joblib, clf_nethermind_teku.joblib
      dict {"model": <RandomForestClassifier>, "features": [...], "fill_median": {...},
      "classes": [...]} -- exactly what eva_guard_stage2_classifier.ipynb's save cell writes.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage1_features as s1f
from stage2_features import build_turnover_features, add_turnover
from confirmation_agent import confirm_event, PAIR_GROUPS, BASELINE_WINDOW_S, CONFIRM_WINDOW_S, EPISODE_END_POLLS

PAIRS = {
    "geth_lighthouse": ("el_geth", "cl_lighthouse"),
    "nethermind_teku": ("el_nethermind", "cl_teku"),
}

BASELINE_BUFFER_S = 3600  # only used by score-run, mirrors the FE notebook

# watch mode only: how much raw history to keep in memory so confirm_event() always has a real
# baseline-before / confirm-after window to compare, even though each poll cycle only reads *new*
# rows off disk (a flag fires on the newest row, so there's no "after" yet within that cycle alone).
HISTORY_WINDOW_S = BASELINE_WINDOW_S + CONFIRM_WINDOW_S + 60


# --------------------------------------------------------------------------------------------
# Feature construction (reuses the exact training-time functions, no reimplementation)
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


def build_pair_tables(wide, rpc_raw, turnover_state=None):
    """-> {"geth_lighthouse": X_gl_with_turnover, "nethermind_teku": X_nt_with_turnover}"""
    rpc = s1f.build_rpc_features(rpc_raw)
    exp_feats = s1f.build_client_features(wide["exporter_exporter"], "exporter") if "exporter_exporter" in wide else None
    turnover = build_turnover_features(rpc_raw, state=turnover_state)

    out = {}
    for pair, (el_name, cl_name) in PAIRS.items():
        el = s1f.build_client_features(wide[el_name], el_name) if el_name in wide else None
        cl = s1f.build_client_features(wide[cl_name], cl_name) if cl_name in wide else None
        if el is None or cl is None:
            out[pair] = None
            continue
        X = s1f.build_node_table(el, cl, rpc, exp_feats)
        out[pair] = add_turnover(X, turnover)
    return out


# --------------------------------------------------------------------------------------------
# Model loading + scoring
# --------------------------------------------------------------------------------------------

def load_stage1_model(stage1_dir, pair):
    path = os.path.join(stage1_dir, f"if_{pair}.joblib")
    info = joblib.load(path)
    if not isinstance(info, dict) or "model" not in info or "features" not in info:
        raise ValueError(
            f"{path}: expected a dict with at least 'model' and 'features' keys, got "
            f"{type(info)} -- check your IF-training notebook's save cell and adjust "
            f"load_stage1_model() to match its actual keys."
        )
    return info


def load_stage2_model(stage2_dir, pair):
    return joblib.load(os.path.join(stage2_dir, f"clf_{pair}.joblib"))


def fill_missing(X, feats, fill_median):
    X = X.copy()
    present = [f for f in feats if f in X.columns]
    missing = [f for f in feats if f not in X.columns]
    for f in missing:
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
    if threshold is not None:
        is_anomaly = score > threshold
    else:
        is_anomaly = model.predict(Xf[feats]) == -1        # sklearn default: -1 = anomaly, 1 = normal
    return is_anomaly, score


def score_stage2(X, info):
    feats = info["features"]
    Xf = fill_missing(X, feats, info.get("fill_median"))
    model = info["model"]
    pred = model.predict(Xf[feats])
    proba = model.predict_proba(Xf[feats])
    classes = list(model.classes_)
    confidence = proba[np.arange(len(pred)), [classes.index(p) for p in pred]]
    return pred, confidence


@dataclass
class DetectionEvent:
    timestamp: float
    node_name: str
    pair: str
    stage1_anomaly: bool
    stage1_score: float
    stage2_label: str = None     # None if Stage 1 didn't flag it -> Stage 2 never ran
    stage2_confidence: float = None
    confirmation_verdict: str = None        # CONFIRMED / NOT_CONFIRMED / INCONCLUSIVE / ERROR
    confirmation_signals_available: int = None
    confirmation_signals_corroborating: int = None

    def to_dict(self):
        return asdict(self)


# module-level, alongside your other globals in this file (e.g. near PAIR_GROUPS import)
_confirmation_state: dict[str, dict] = {}   # node_name -> accumulator dict, persists across cycles
_clear_streak: dict[str, int] = {}          # node_name -> consecutive non-flagged polls


def attach_confirmation(event, wide, rpc_df):
    """Run confirm_event() on one flagged DetectionEvent and write the verdict back onto it,
    in place. Only meaningful for stage1_anomaly=True events (nothing to confirm otherwise).

    Evidence is accumulated CUMULATIVELY across polling cycles for the same ongoing episode:
    once a signal corroborates in any cycle, it stays counted even if a later cycle's
    baseline/confirm window drifts and stops seeing it as actively triggering. The
    accumulator for a node resets the moment that node clears back to NOT flagged, so the
    next episode (even a brand new attack on the same node) starts from zero.
    """
    if not event.stage1_anomaly:
        streak = _clear_streak.get(event.node_name, 0) + 1
        _clear_streak[event.node_name] = streak
        if streak >= EPISODE_END_POLLS:                  # cleared long enough: episode over
            _confirmation_state.pop(event.node_name, None)
        return event
    _clear_streak[event.node_name] = 0

    node_state = _confirmation_state.setdefault(event.node_name, {})
    try:
        verdict = confirm_event(
            {"timestamp": event.timestamp, "node_name": event.node_name,
             "pair": event.pair, "stage2_label": event.stage2_label},
            wide, rpc_df, PAIR_GROUPS.get(event.pair, []),
            state=node_state,
        )
        event.confirmation_verdict = verdict["verdict"]
        event.confirmation_signals_available = verdict["n_signals_available"]
        event.confirmation_signals_corroborating = verdict["n_signals_corroborating"]
    except Exception as e:
        event.confirmation_verdict = "ERROR"
        print(f"[warn] confirmation_agent failed for {event.node_name} @ {event.timestamp:.0f}: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
    return event


def run_pipeline_on_table(pair, X, stage1_models, stage2_models):
    """One client pair's feature table -> list[DetectionEvent]."""
    if X is None or X.empty:
        return []
    s1_info = stage1_models[pair]
    is_anomaly, s1_score = score_stage1(X, s1_info)

    events = []
    anomalous_idx = np.where(is_anomaly)[0]
    if len(anomalous_idx):
        s2_info = stage2_models[pair]
        pred, conf = score_stage2(X.iloc[anomalous_idx], s2_info)

    j = 0
    for i in range(len(X)):
        row = X.iloc[i]
        if is_anomaly[i]:
            events.append(DetectionEvent(
                timestamp=float(row["timestamp"]), node_name=row["node_name"], pair=pair,
                stage1_anomaly=True, stage1_score=float(s1_score[i]),
                stage2_label=str(pred[j]), stage2_confidence=float(conf[j]),
            ))
            j += 1
        else:
            events.append(DetectionEvent(
                timestamp=float(row["timestamp"]), node_name=row["node_name"], pair=pair,
                stage1_anomaly=False, stage1_score=float(s1_score[i]),
            ))
    return events


# --------------------------------------------------------------------------------------------
# score-run: one-shot scoring of a completed raw/ folder
# --------------------------------------------------------------------------------------------

def cmd_score_run(args):
    stage1_models = {p: load_stage1_model(args.stage1_dir, p) for p in PAIRS}
    stage2_models = {p: load_stage2_model(args.stage2_dir, p) for p in PAIRS}

    df = pd.read_csv(os.path.join(args.raw_dir, "metrics_long.csv.gz"),
                      dtype={"label": "category", "node_name": "category", "layer": "category",
                             "client": "category", "job": "category", "instance": "category",
                             "metric": "category", "value": "string"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    log_path = os.path.join(args.raw_dir, "attack_log.json")
    if os.path.exists(log_path):
        with open(log_path) as f:
            entries = [e for e in json.load(f) if e.get("end") is not None]
        if entries:
            lo = min(e["start"] for e in entries) - BASELINE_BUFFER_S
            hi = max(e["end"] for e in entries) + BASELINE_BUFFER_S
            df = df[(df["timestamp"] >= lo) & (df["timestamp"] <= hi)]

    wide = pivot_wide(df)
    rpc_path = os.path.join(args.raw_dir, "rpc.csv")
    rpc_raw = pd.read_csv(rpc_path, on_bad_lines="skip") if os.path.exists(rpc_path) else None
    if rpc_raw is None:
        print("no rpc.csv found in raw-dir -- cannot build features, aborting", file=sys.stderr)
        sys.exit(1)

    tables = build_pair_tables(wide, rpc_raw)

    all_events = []
    for pair, X in tables.items():
        events = run_pipeline_on_table(pair, X, stage1_models, stage2_models)
        n_flagged = sum(1 for e in events if e.stage1_anomaly)
        print(f"{pair}: {len(events)} rows scored, {n_flagged} flagged anomalous by Stage 1")
        all_events.extend(events)

    # Confirmation pass: score-run has the WHOLE run's wide/rpc tables in memory already (built
    # above, before any time filtering was dropped), so no rolling buffer is needed here the way
    # watch mode needs one -- confirm_event() can always see the full baseline/confirm windows
    # around every flagged event.
    # Evidence accumulates per node across an ongoing episode (see attach_confirmation), so every
    # row must go through it IN TIME ORDER: a non-flagged row is what ends a node's episode and
    # resets its accumulator. Only flagged rows are counted.
    _confirmation_state.clear()
    _clear_streak.clear()
    n_confirmed = n_not_confirmed = n_inconclusive = 0
    for e in sorted(all_events, key=lambda ev: ev.timestamp):
        attach_confirmation(e, wide, rpc_raw)
        if not e.stage1_anomaly:
            continue
        if e.confirmation_verdict == "CONFIRMED":
            n_confirmed += 1
        elif e.confirmation_verdict == "NOT_CONFIRMED":
            n_not_confirmed += 1
        elif e.confirmation_verdict == "INCONCLUSIVE":
            n_inconclusive += 1
    print(f"confirmation: {n_confirmed} CONFIRMED, {n_not_confirmed} NOT_CONFIRMED, "
          f"{n_inconclusive} INCONCLUSIVE")

    out_df = pd.DataFrame([e.to_dict() for e in all_events]).sort_values(["timestamp", "node_name"])
    out_df.to_csv(args.out, index=False)
    print(f"saved {len(out_df)} rows -> {args.out}")


# --------------------------------------------------------------------------------------------
# watch: poll a growing raw/ folder, score only new rows, append events as JSON lines
# --------------------------------------------------------------------------------------------

def cmd_watch(args):
    stage1_models = {p: load_stage1_model(args.stage1_dir, p) for p in PAIRS}
    stage2_models = {p: load_stage2_model(args.stage2_dir, p) for p in PAIRS}
    turnover_state = {"prev_el": {}, "prev_cl": {}}
    last_ts_seen = 0.0

    # Rolling history buffers (separate from the per-cycle "new rows only" df/rpc_raw above) so
    # confirm_event() has a real baseline-before/confirm-after window around each flag, the same
    # reasoning as dashboard_app.py's poll_loop.
    metrics_buffer = pd.DataFrame()
    rpc_buffer = pd.DataFrame()

    print(f"watching {args.raw_dir} every {args.interval}s -> {args.out} (Ctrl+C to stop)")
    with open(args.out, "a") as out_f:
        while True:
            rpc_path = os.path.join(args.raw_dir, "rpc.csv")
            metrics_path = os.path.join(args.raw_dir, "metrics_long.csv.gz")
            if not (os.path.exists(rpc_path) and os.path.exists(metrics_path)):
                time.sleep(args.interval)
                continue

            df = pd.read_csv(metrics_path,
                              dtype={"label": "category", "node_name": "category", "layer": "category",
                                     "client": "category", "job": "category", "instance": "category",
                                     "metric": "category", "value": "string"})
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df = df[df["timestamp"] > last_ts_seen]
            rpc_raw = pd.read_csv(rpc_path, on_bad_lines="skip")
            rpc_raw = rpc_raw[rpc_raw["timestamp"] > last_ts_seen]

            # Append new rows to the rolling buffers and trim to the last HISTORY_WINDOW_S
            # seconds, regardless of whether this particular cycle's df/rpc_raw are empty.
            if not df.empty:
                metrics_buffer = pd.concat([metrics_buffer, df], ignore_index=True)
            if not rpc_raw.empty:
                rpc_buffer = pd.concat([rpc_buffer, rpc_raw], ignore_index=True)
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

            if df.empty or rpc_raw.empty:
                time.sleep(args.interval)
                continue

            last_ts_seen = max(df["timestamp"].max(), rpc_raw["timestamp"].max())
            wide = pivot_wide(df)
            tables = build_pair_tables(wide, rpc_raw, turnover_state=turnover_state)
            wide_buffer = pivot_wide(metrics_buffer) if not metrics_buffer.empty else {}

            for pair, X in tables.items():
                events = run_pipeline_on_table(pair, X, stage1_models, stage2_models)
                for e in sorted(events, key=lambda ev: ev.timestamp):
                    # every row goes through: a non-flagged one resets that node's evidence
                    attach_confirmation(e, wide_buffer, rpc_buffer)
                    if e.stage1_anomaly:
                        out_f.write(json.dumps(e.to_dict()) + "\n")
                        out_f.flush()
                        print(f"[ALERT] {e.node_name} ({pair}) @ {e.timestamp:.0f}: "
                              f"stage2={e.stage2_label} conf={e.stage2_confidence:.2f} "
                              f"confirmation={e.confirmation_verdict} "
                              f"({e.confirmation_signals_corroborating}/{e.confirmation_signals_available})")

            time.sleep(args.interval)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    common = dict(add_help=False)
    for name, fn in [("score-run", cmd_score_run), ("watch", cmd_watch)]:
        p = sub.add_parser(name)
        p.add_argument("--raw-dir", required=True)
        p.add_argument("--stage1-dir", required=True)
        p.add_argument("--stage2-dir", required=True)
        p.add_argument("--out", required=True)
        if name == "watch":
            p.add_argument("--interval", type=int, default=10)
        p.set_defaults(func=fn)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
