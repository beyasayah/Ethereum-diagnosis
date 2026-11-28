"""
correlation_agent.py -- the "agent de corrélation" required by the cahier des charges:
gathers independent, multi-source evidence for a flagged event, WITHOUT making any
CONFIRMED/NOT_CONFIRMED/INCONCLUSIVE decision. That decision belongs to
confirmation_agent.py's decide_confirmation(), kept deliberately separate so each agent
has one job, per the spec's explicit split between "rassemble les preuves" (corrélation)
and "statue ... selon un seuil de preuves" (confirmation).

This agent never touches a Stage-1/Stage-2 feature column -- it only reads the columns
deliberately kept OUT of FEATURES in stage1_features.py:

    beacon_participation_*      consensus participation (attestations actually included)
    eth_con_sync_distance       slots behind, as reported by the client-agnostic exporter
    eth_con_sync_percentage     sync percentage, same exporter
    cl_sync_distance            same idea, but from the CL's own /eth/v1/node/syncing RPC call
    cl_is_syncing               boolean, same RPC call: CL thinks it is not at head
    chain_head_block            EL's own head block tracking vs. the rest of the pair's nodes

Multi-source by design: these come from 4 independent channels --
  - the Consensus Layer client's own Prometheus metrics (cl_lighthouse / cl_teku)
  - a client-agnostic exporter's Prometheus metrics (exporter_exporter), independent of
    which CL/EL software is actually running
  - the Execution Layer client's own Prometheus metrics (el_geth / el_nethermind),
    compared peer-to-peer across the rest of the pair group, not just self-reported
  - direct RPC/REST polling of the CL's own /eth/v1/node/syncing endpoint (rpc.csv),
    a completely different acquisition mechanism from the Prometheus scrapes above

-----------------------------------------------------------------------------------------
USAGE

Standalone, to inspect evidence packages without a verdict attached:
    python correlation_agent.py --detections detections.csv --raw-dir ./raw --out evidence.csv

Live (dashboard / eva_guard_pipeline.py / confirmation_agent.py):
    from correlation_agent import correlate_evidence, pivot_wide, PAIR_GROUPS
    evidence = correlate_evidence(event, wide, rpc_df, pair_nodes_in_group)
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

BASELINE_WINDOW_S = 300   # look back 5 min before the detection for a "healthy" reference
CONFIRM_WINDOW_S = 60    # look at the 2 min at/after the detection for corroborating evidence
MIN_BASELINE_ROWS = 3     # below this many rows, baseline is too thin to trust
MIN_CONFIRM_ROWS = 2

# metric -> (source, table_or_None, column, direction)
#   source: "wide" (Prometheus, from pivot_wide) or "rpc" (rpc.csv / rpc_raw dataframe)
#   table:  the wide dict key when source == "wide"; ignored for "rpc"
#   direction: "up", "down", "true" (bool flips True), or "lag" (special-cased: vs. the rest
#   of the pair's nodes, not a plain before/after comparison)
EVIDENCE_METRICS = {
    "geth_lighthouse": {
        "beacon_participation_prev_epoch_target_attesting_gwei_total":
            ("wide", "cl_lighthouse", "beacon_participation_prev_epoch_target_attesting_gwei_total", "down"),
        "eth_con_sync_distance":    ("wide", "exporter_exporter", "eth_con_sync_distance", "up"),
        "eth_con_sync_percentage":  ("wide", "exporter_exporter", "eth_con_sync_percentage", "down"),
        "cl_sync_distance":         ("rpc", None, "cl_sync_distance", "up"),
        "cl_is_syncing":            ("rpc", None, "cl_is_syncing", "true"),
        "chain_head_block":         ("wide", "el_geth", "chain_head_block", "lag"),
    },
    "nethermind_teku": {
        "beacon_participation_prev_epoch_target_attesting_gwei_total":
            ("wide", "cl_teku", "beacon_participation_prev_epoch_target_attesting_gwei_total", "down"),
        "eth_con_sync_distance":    ("wide", "exporter_exporter", "eth_con_sync_distance", "up"),
        "eth_con_sync_percentage":  ("wide", "exporter_exporter", "eth_con_sync_percentage", "down"),
        "cl_sync_distance":         ("rpc", None, "cl_sync_distance", "up"),
        "cl_is_syncing":            ("rpc", None, "cl_is_syncing", "true"),
        "chain_head_block":         ("wide", "el_nethermind", "ethereum_best_known_block_number", "lag"),
    },
}

# relative-deviation threshold for "up"/"down" metrics (fraction change from baseline median)
REL_THRESHOLD = 0.25

PAIR_GROUPS = {
    "geth_lighthouse": [f"node-{i}" for i in range(1, 6)],
    "nethermind_teku": [f"node-{i}" for i in range(6, 9)],
}


def pivot_wide(df):
    wide = {}
    for (layer, client), g in df.groupby(["layer", "client"], observed=True):
        w = g.pivot_table(index=["timestamp", "node_name", "label"], columns="metric",
                           values="value", aggfunc="last", observed=True).reset_index()
        w.columns.name = None
        w.columns = [str(c) for c in w.columns]
        wide[f"{layer}_{client}"] = w
    return wide


def _resolve_column(table, column):
    """Prometheus metrics keep their labels in the column name (the exporter's
    'eth_con_sync_distance{module="sync",node="consensus"}', nethermind's
    'ethereum_best_known_block_number{Commit=...,Version=...}'). Match the bare name exactly,
    else the first labelled variant of it; None if the metric isn't in this run at all."""
    if column in table.columns:
        return column
    labelled = sorted(c for c in table.columns if str(c).startswith(column + "{"))
    return labelled[0] if labelled else None


def _window(df, node, t0, t1):
    m = (df["node_name"] == node) & (df["timestamp"] >= t0) & (df["timestamp"] < t1)
    return df[m]


def _network_head_at(df_all_nodes, pair_nodes, t0, t1, column):
    """Median head-block across the OTHER nodes in the pair, same window -- the 'network'
    reference for the chain_head lag check. Excludes the node being evaluated so a real
    eclipse's own stall doesn't pollute its own reference point."""
    sub = df_all_nodes[df_all_nodes["node_name"].isin(pair_nodes) &
                        df_all_nodes["timestamp"].between(t0, t1)]
    return sub.groupby("timestamp")[column].median()


def evaluate_metric(base_vals, confirm_vals, direction):
    if direction == "true":
        return bool((confirm_vals.astype(bool)).mean() > 0.5) and not bool((base_vals.astype(bool)).mean() > 0.5)
    base_med = base_vals.median()
    confirm_med = confirm_vals.median()
    if base_med == 0 or pd.isna(base_med) or pd.isna(confirm_med):
        return False
    rel_change = (confirm_med - base_med) / abs(base_med)
    if direction == "up":
        return bool(rel_change > REL_THRESHOLD)
    if direction == "down":
        return bool(rel_change < -REL_THRESHOLD)
    return False


def correlate_evidence(event, wide, rpc_df, pair_nodes_in_group):
    """
    AGENT DE CORRELATION -- gathers independent, multi-source evidence for a
    Stage-2 hypothesis. Pulls baseline/confirm window values for every
    EVIDENCE_METRICS entry for this pair and evaluates each one in isolation.
    Returns the evidence PACKAGE (what was found) -- makes no
    CONFIRMED/NOT_CONFIRMED decision itself; see confirmation_agent.py.

    event: dict with at least node_name, pair, timestamp.
    wide: dict from pivot_wide(metrics_long_df) -- needs enough history to cover
          [timestamp - BASELINE_WINDOW_S, timestamp + CONFIRM_WINDOW_S].
    rpc_df: the rpc.csv dataframe (or an in-memory equivalent) over the same span.
    pair_nodes_in_group: list of node names in this event's client pair (for the lag check).
    """
    node, pair, t = event["node_name"], event["pair"], event["timestamp"]
    metrics = EVIDENCE_METRICS.get(pair, {})
    base_t0, base_t1 = t - BASELINE_WINDOW_S, t
    conf_t0, conf_t1 = t, t + CONFIRM_WINDOW_S

    signal_results = {}

    for metric, (source, table_key, column, direction) in metrics.items():
        if source == "rpc":
            table = rpc_df
        else:
            table = wide.get(table_key) if wide else None
        column = _resolve_column(table, column) if table is not None else None
        if column is None:
            signal_results[metric] = None
            continue

        if direction == "lag":
            others = [n for n in pair_nodes_in_group if n != node]
            net_head = _network_head_at(table, others, base_t0, conf_t1, column)
            own = _window(table, node, base_t0, conf_t1).set_index("timestamp")[column]
            common_ts = own.index.intersection(net_head.index)
            if len(common_ts) < MIN_BASELINE_ROWS + MIN_CONFIRM_ROWS:
                signal_results[metric] = None
                continue
            lag = (net_head.loc[common_ts] - own.loc[common_ts])
            base_lag = lag[lag.index < t]
            confirm_lag = lag[lag.index >= t]
            if len(base_lag) < MIN_BASELINE_ROWS or len(confirm_lag) < MIN_CONFIRM_ROWS:
                signal_results[metric] = None
                continue
            triggered = (confirm_lag.median() - base_lag.median()) > 2   # >2 blocks further behind than before
            signal_results[metric] = bool(triggered)
            continue

        base_rows = _window(table, node, base_t0, base_t1)
        confirm_rows = _window(table, node, conf_t0, conf_t1)
        if len(base_rows) < MIN_BASELINE_ROWS or len(confirm_rows) < MIN_CONFIRM_ROWS:
            signal_results[metric] = None
            continue
        signal_results[metric] = evaluate_metric(base_rows[column], confirm_rows[column], direction)

    usable = {k: v for k, v in signal_results.items() if v is not None}
    n_corroborating = sum(1 for v in usable.values() if v)

    return {
        "signal_results": signal_results,
        "usable": usable,
        "n_signals_available": len(usable),
        "n_signals_corroborating": n_corroborating,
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
        print("no Stage-1-flagged rows in --detections, nothing to correlate")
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
        event_dict = event.to_dict()
        nodes_in_group = PAIR_GROUPS.get(event_dict["pair"], [])
        evidence = correlate_evidence(event_dict, wide, rpc_df, nodes_in_group)
        results.append({
            **event_dict,
            "n_signals_available": evidence["n_signals_available"],
            "n_signals_corroborating": evidence["n_signals_corroborating"],
            "signal_detail": json.dumps(evidence["signal_results"]),
        })
        print(f"  {event_dict.get('node_name')} @ {event_dict.get('timestamp')}: "
              f"{evidence['n_signals_corroborating']}/{evidence['n_signals_available']} signals corroborating")

    pd.DataFrame(results).to_csv(args.out, index=False)
    print(f"saved {len(results)} rows -> {args.out}")


if __name__ == "__main__":
    main()