"""
confirmation_agent.py -- the "agent de confirmation" required by the cahier des charges:
applies the explicit decision rule (CONFIRMED / NOT_CONFIRMED / INCONCLUSIVE) to an
evidence package built by correlation_agent.py. This file owns ONLY the decision logic --
all evidence-gathering (multi-source, independent of Stage-1/Stage-2 features) lives in
correlation_agent.py, imported below. Keeping these separate matches the cahier de
charges' explicit split between "agent de corrélation" (rassemble les preuves) and
"agent de confirmation" (statue CONFIRMEE/NON CONFIRMEE selon un seuil de preuves).

-----------------------------------------------------------------------------------------
HOW CONFIRMATION WORKS

For each Stage-1-flagged, Stage-2-labelled event (node, pair, attack_window):
  1. correlate_evidence() (in correlation_agent.py) gathers the multi-source evidence
     package: baseline window vs. confirm window, across the 6 independent signals.
  2. decide_confirmation() here applies the threshold rule:
       CONFIRMED      -- at least MIN_CORROBORATING_SIGNALS crossed threshold
       NOT_CONFIRMED  -- evidence available, but corroboration count below threshold
       INCONCLUSIVE   -- not enough evidence rows in one or both windows to judge (e.g.
                         detection happened too close to the start of the run, or the
                         RPC/beacon API was itself down -- which can happen during a
                         real DoS)

-----------------------------------------------------------------------------------------
USAGE (standalone, against a completed run)

  python confirmation_agent.py \\
      --detections detections.csv \\
      --raw-dir /path/to/run/raw \\
      --out confirmations.csv

For live use (the dashboard), import confirm_event() directly -- see dashboard_app.py.
"""
import argparse
import json
import os

import pandas as pd

from correlation_agent import (
    correlate_evidence, pivot_wide, PAIR_GROUPS,
    BASELINE_WINDOW_S, CONFIRM_WINDOW_S,
)

EPISODE_END_POLLS = 3           # an ongoing flagged episode (and its accumulated evidence) ends
                                 # only after Stage 1 has cleared the node this many polls IN A ROW
                                 # (3 polls = 30 s) -- one normal-looking poll mid-attack is not the
                                 # end of the attack.
MIN_CORROBORATING_SIGNALS = 2   # how many independent signals must move the "bad" way --
                                 # this threshold is the confirmation agent's own decision
                                 # rule, deliberately separate from evidence-gathering.


def decide_confirmation(evidence_package):
    """
    AGENT DE CONFIRMATION -- applies the decision rule to an evidence package produced
    by correlate_evidence(). Pure decision logic, no data access.
    """
    usable = evidence_package["usable"]
    n_corroborating = evidence_package["n_signals_corroborating"]

    if not usable:
        return "INCONCLUSIVE"
    if n_corroborating >= MIN_CORROBORATING_SIGNALS:
        return "CONFIRMED"
    return "NOT_CONFIRMED"

def confirm_event(event, wide, rpc_df, pair_nodes_in_group, state=None):
    """
    Orchestrates correlate_evidence() + decide_confirmation() for one event.

    state: optional dict, owned by the CALLER, used to accumulate corroborating
    evidence across repeated calls for the SAME ongoing flagged episode (same
    node, same attack window). Pass the same dict back in on every polling
    cycle while the node stays flagged. Once a signal corroborates in any
    cycle, it stays counted even if a later cycle's baseline/confirm window
    drifts and no longer sees it as actively triggering -- this is what makes
    the live signal count cumulative (4/6 -> 6/6) instead of decaying
    (4/6 -> 2/6 -> 0/6) as an ongoing attack's baseline window slides into the
    attack period itself.

    The CALLER is responsible for resetting `state` (e.g. state.clear(), or
    just handing in a fresh {} next time) when the node transitions back to
    NOT flagged, so the next flagged episode starts with a clean slate.

    Without `state` (the default, state=None), behaves EXACTLY as before:
    single-cycle evidence only, no accumulation. This keeps the standalone
    CLI below unaffected -- each row of a completed detections.csv is its own
    independent event with no "ongoing episode" concept.
    """
    evidence = correlate_evidence(event, wide, rpc_df, pair_nodes_in_group)

    if state is not None:
        corroborated = state.setdefault("corroborated_signals", set())
        ever_available = state.setdefault("ever_available_signals", set())

        for metric, v in evidence["signal_results"].items():
            if v is not None:
                ever_available.add(metric)
            if v is True:
                corroborated.add(metric)

        n_available = len(ever_available)
        n_corroborating = len(corroborated)
        verdict = decide_confirmation({
            "usable": {m: True for m in ever_available},
            "n_signals_corroborating": n_corroborating,
        })
        # sticky view: True once corroborated, False if seen-but-never-triggered,
        # None if never available this episode
        signal_detail = {
            m: (True if m in corroborated else (False if m in ever_available else None))
            for m in evidence["signal_results"]
        }
    else:
        n_available = evidence["n_signals_available"]
        n_corroborating = evidence["n_signals_corroborating"]
        verdict = decide_confirmation(evidence)
        signal_detail = evidence["signal_results"]

    return {
        **event,
        "verdict": verdict,
        "n_signals_available": n_available,
        "n_signals_corroborating": n_corroborating,
        "signal_detail": json.dumps(signal_detail),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True, help="CSV from eva_guard_pipeline.py's score-run/watch")
    ap.add_argument("--raw-dir", required=True, help="raw/ folder with metrics_long.csv.gz + rpc.csv (same run)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    det = pd.read_csv(args.detections)
    det = det[det["stage1_anomaly"] == True].copy()
    if det.empty:
        print("no Stage-1-flagged rows in --detections, nothing to confirm")
        pd.DataFrame().to_csv(args.out, index=False)
        return

    df = pd.read_csv(os.path.join(args.raw_dir, "metrics_long.csv.gz"),
                      dtype={"label": "category", "node_name": "category", "layer": "category",
                             "client": "category", "job": "category", "instance": "category",
                             "metric": "category", "value": "string"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    wide = pivot_wide(df)

    rpc_path = os.path.join(args.raw_dir, "rpc.csv")
    rpc_df = pd.read_csv(rpc_path, on_bad_lines="skip") if os.path.exists(rpc_path) else pd.DataFrame()

    results = []
    for _, event in det.iterrows():
        nodes_in_group = PAIR_GROUPS.get(event["pair"], [])
        results.append(confirm_event(event.to_dict(), wide, rpc_df, nodes_in_group))

    out_df = pd.DataFrame(results)
    out_df.to_csv(args.out, index=False)

    print(out_df["verdict"].value_counts())
    print(f"saved {len(out_df)} rows -> {args.out}")


if __name__ == "__main__":
    main()