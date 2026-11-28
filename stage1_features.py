"""
EVA-Guard — Stage 1 (Isolation Forest) feature builder.

Features are chosen by NODE-HEALTH CATEGORY (attack-agnostic), never from attack data:
    connectivity | p2p traffic | chain progress | resources | service health

Each feature = (regex on the base metric name, kind):
    gauge   -> used as is
    counter -> converted to a per-second rate per node (negative = restart -> NaN)
All series whose base name matches are summed (e.g. per-topic / per-direction labels).

Notebook usage:
    from stage1_features import build_client_features, build_rpc_features, build_node_table
    el = build_client_features(wide["el_geth"], "el_geth")
    cl = build_client_features(wide["cl_lighthouse"], "cl_lighthouse")
    rpc = build_rpc_features(pd.read_csv("rpc.csv"))
    X_geth_lh = build_node_table(el, cl, rpc)          # nodes 1-5
"""
import re

import numpy as np
import pandas as pd

META = ["timestamp", "node_name", "label"]

G, C = "gauge", "counter"
FEATURES = {
    "el_geth": {
        # connectivity
        "peers": (r"^p2p_peers$", G),
        "peers_inbound": (r"^p2p_peers_inbound$", G),
        "peers_outbound": (r"^p2p_peers_outbound$", G),
        "dials": (r"^p2p_dials$", C),
        "dials_success": (r"^p2p_dials_success$", C),
        "dial_errors": (r"^p2p_dials_error_", C),
        "serves": (r"^p2p_serves$", C),
        "serve_errors": (r"^p2p_serves_error_", C),
        "handshake_errors": (r"^eth_protocols_eth_(?:ingress|egress)_handshake_error_", C),
        # p2p traffic
        "p2p_in_bytes": (r"^p2p_ingress$", C),
        "p2p_out_bytes": (r"^p2p_egress$", C),
        "discovery_in": (r"^discover_ingress$", C),
        "discovery_out": (r"^discover_egress$", C),
        # chain progress
        "head_block": (r"^chain_head_block$", C),
        "finalized_block": (r"^chain_head_finalized$", C),
        "txpool_pending": (r"^txpool_pending$", G),
        "txpool_slots": (r"^txpool_slots$", G),              # total pool occupancy (no txpool_queued in this geth)
        "tx_announces_in": (r"^eth_fetcher_transaction_announces_in$", C),
        "tx_broadcasts_in": (r"^eth_fetcher_transaction_broadcasts_in$", C),
        # resources
        "cpu_proc": (r"^system_cpu_procload$", G),
        "cpu_sys": (r"^system_cpu_sysload$", G),
        "cpu_wait": (r"^system_cpu_syswait$", G),
        "goroutines": (r"^system_cpu_goroutines$", G),
        "threads": (r"^system_cpu_threads$", G),
        "mem_used": (r"^system_memory_used$", G),
        "mem_held": (r"^system_memory_held$", G),
        # service health
        "rpc_requests": (r"^rpc_requests$", C),
        "rpc_failures": (r"^rpc_failure$", C),
        "scrape_s": (r"^scrape_duration_seconds$", G),
        "up": (r"^up$", G),
    },
    "el_nethermind": {
        "peers": (r"^ethereum_peer_count$", G),
        "sync_peers": (r"^nethermind_sync_peers$", G),
        "conn_in": (r"^nethermind_incoming_connections$", C),
        "conn_out": (r"^nethermind_outgoing_connections$", C),
        "disc_local": (r"^nethermind_local_disconnects_total$", C),
        "disc_remote": (r"^nethermind_remote_disconnects_total$", C),
        "handshakes": (r"^nethermind_handshakes$", C),
        "handshake_timeouts": (r"^nethermind_handshake_timeouts$", C),
        "p2p_in_msgs": (r"^nethermind_incoming_p2p_messages$", C),
        "p2p_out_msgs": (r"^nethermind_outgoing_p2p_messages$", C),
        "p2p_in_bytes": (r"^nethermind_incoming_p2p_message_bytes$", C),
        "p2p_out_bytes": (r"^nethermind_outgoing_p2p_message_bytes$", C),
        "discovery_in_bytes": (r"^nethermind_discovery_bytes_received$", C),
        "tx_received": (r"^nethermind_pending_transactions_received$", C),
        "tx_sent": (r"^nethermind_pending_transactions_sent$", C),
        "tx_discarded": (r"^nethermind_pending_transactions_discarded$", C),
        "head_block": (r"^ethereum_best_known_block_number$", C),
        "block_proc_ms": (r"^nethermind_last_block_processing_time_in_ms$", G),
        "rpc_requests": (r"^nethermind_json_rpc_requests$", C),
        "rpc_errors": (r"^nethermind_json_rpc_errors$", C),
        "cpu": (r"^process_cpu_seconds_total$", C),
        "mem": (r"^process_working_set_bytes$", G),
        "dotnet_mem": (r"^dotnet_total_memory_bytes$", G),
        "threads": (r"^process_num_threads$", G),
        "handles": (r"^process_open_handles$", G),
        "scrape_s": (r"^scrape_duration_seconds$", G),
        "up": (r"^up$", G),
    },
    "cl_lighthouse": {
        "peers": (r"^libp2p_peers$", G),
        "connect_events": (r"^libp2p_peer_connect_event_total$", C),
        "disconnect_events": (r"^libp2p_peer_disconnect_event_total$", C),
        "mesh_peers": (r"^gossipsub_mesh_peer_counts$", G),
        "mesh_churn": (r"^gossipsub_mesh_peer_churn_events_total$", C),
        "scoring_penalties": (r"^gossipsub_scoring_penalties_total$", C),
        "gossip_recv_msgs": (r"^gossipsub_topic_msg_recv_counts_unfiltered", C),
        "gossip_recv_bytes": (r"^gossipsub_topic_msg_recv_bytes", C),
        "gossip_sent_bytes": (r"^gossipsub_topic_msg_sent_bytes", C),
        "gossip_published": (r"^gossipsub_topic_msg_published_total$", C),
        "rpc_requests": (r"^libp2p_rpc_requests_total$", C),
        "discovery_bytes": (r"^discovery_bytes$", C),
        "discovery_peers_found": (r"^discovery_query_peers_found", C),
        "head_slot": (r"^beacon_head_slot$", C),
        "finalized_epoch": (r"^beacon_finalized_epoch$", C),
        "block_gossip_delay": (r"^beacon_block_delay_gossip$", G),
        "block_verify_delay": (r"^beacon_block_delay_full_verification$", G),
        "reorg_distance": (r"^beacon_fork_choice_reorg_distance$", G),
        "processor_queue_time": (r"^beacon_processor_queue_time_sum$", C),
        "cpu": (r"^process_cpu_seconds_total$", C),
        "mem": (r"^process_resident_memory_bytes$", G),
        "open_fds": (r"^process_open_fds$", G),
        "scrape_s": (r"^scrape_duration_seconds$", G),
        "up": (r"^up$", G),
    },
    "cl_teku": {
        "peers": (r"^beacon_peer_count$", G),
        "subnet_peers": (r"^network_subnet_peer_count$", G),
        "conn_attempts": (r"^network_peer_connection_attempt_count_total$", C),
        "peer_candidates": (r"^network_peer_candidate_count_total$", C),
        "chain_validation_attempts": (r"^network_peer_chain_validation_attempts_total$", C),
        "gossip_msgs": (r"^libp2p_gossip_messages_total$", C),
        "rpc_sent": (r"^libp2p_rpc_requests_sent_total$", C),
        "rpc_failed": (r"^libp2p_rpc_requests_failed_total$", C),
        "head_slot": (r"^beacon_head_slot$", C),
        "finalized_epoch": (r"^beacon_finalized_epoch$", C),
        "block_import_delay": (r"^beacon_block_import_delay_latest$", G),
        "reorgs": (r"^beacon_reorgs_total$", C),
        "cpu": (r"^process_cpu_seconds_total$", C),
        "mem": (r"^process_resident_memory_bytes$", G),
        "jvm_heap": (r"^jvm_memory_(?:used_bytes|bytes_used)$", G),
        "gc_time": (r"^jvm_gc_collection_seconds_sum$", C),
        "threads": (r"^jvm_threads_current$", G),
        "open_fds": (r"^process_open_fds$", G),
        "scrape_s": (r"^scrape_duration_seconds$", G),
        "up": (r"^up$", G),
    },
        "exporter": {
        "head_block_txs": (r"^eth_exe_block_head_transactions_in_block$", G),
        "head_block_gas": (r"^eth_exe_block_head_gas_used$", G),
    },
}


def _rate(df, col):
    d = df.groupby("node_name", observed=True)[col].diff()
    dt = df.groupby("node_name", observed=True)["timestamp"].diff()
    r = d / dt
    return r.where(r >= 0)  # negative = counter reset (restart)


def build_client_features(w, client, verbose=True):
    """wide table (from pivot) -> engineered stage-1 features for that client."""
    spec = FEATURES[client]
    w = w.sort_values(["node_name", "timestamp"]).reset_index(drop=True)
    bases = pd.Series(w.columns[3:], index=w.columns[3:]).map(lambda c: c.split("{")[0])
    out = w[META].copy()
    missing = []
    for feat, (rx, kind) in spec.items():
        cols = bases[bases.str.contains(rx, regex=True)].index.tolist()
        if not cols:
            missing.append(feat)
            out[feat] = 0.0 if kind == C else np.nan   # absent counter = never happened
            continue
        tmp = w[META].copy()
        tmp["v"] = w[cols].sum(axis=1, min_count=1)
        out[feat] = _rate(tmp, "v").fillna(0.0) if kind == C else tmp["v"]
    if verbose:
        print(f"{client}: {len(spec) - len(missing)}/{len(spec)} features found"
              + (f" | missing: {missing}" if missing else ""))
    return out


def build_rpc_features(rpc):
    """rpc.csv (all 8 nodes) -> client-agnostic features incl. cross-node lags."""
    rpc = rpc.sort_values(["node_name", "timestamp"]).reset_index(drop=True)
    out = rpc[META].copy()
    gauges = ["el_up", "cl_up", "el_peers", "el_peers_inbound", "el_peers_outbound",
              "cl_peers_connected", "cl_peers_inbound", "cl_peers_outbound", "cl_peers_disconnected",
              "cl_sync_distance", "el_is_syncing", "cl_is_syncing"]
    for c in gauges:
        if c in rpc:
            out[c] = rpc[c]
    for c in [c for c in rpc.columns if c.endswith("_ms")]:
        out[c] = rpc[c]                                           # response times
    err_cols = [c for c in rpc.columns if c.endswith("_err")]
    out["rpc_error_count"] = rpc[err_cols].notna().sum(axis=1)    # failed calls this cycle
    out["el_block_rate"] = _rate(rpc.assign(v=rpc["el_block_number"]), "v")
    out["cl_slot_rate"] = _rate(rpc.assign(v=rpc["cl_head_slot"]), "v")

    # cross-node: how far is this node from the rest of the network at the same instant
    g = rpc.groupby("timestamp")
    out["el_block_lag"] = g["el_block_number"].transform("max") - rpc["el_block_number"]
    out["cl_slot_lag"] = g["cl_head_slot"].transform("max") - rpc["cl_head_slot"]
    for c in ["el_peers", "cl_peers_connected"]:
        out[f"{c}_vs_median"] = rpc[c] - g[c].transform("median")
    for c in ["el_peers_inbound", "cl_peers_inbound"]:
        tot = "el_peers" if c.startswith("el") else "cl_peers_connected"
        out[f"{c}_ratio"] = rpc[c] / rpc[tot].replace(0, np.nan)
    return out


def build_node_table(el, cl, rpc=None, exp=None):
    """One row per (timestamp, node): el_* + cl_* (+ rpc_* / exp_* if given)."""
    el = el.rename(columns={c: f"el_{c}" for c in el.columns if c not in META})
    cl = cl.rename(columns={c: f"cl_{c}" for c in cl.columns if c not in META})
    t = el.merge(cl, on=META, how="inner")
    if rpc is not None:
        rp = rpc.rename(columns={c: f"rpc_{c}" for c in rpc.columns if c not in META})
        t = t.merge(rp, on=META, how="left")
    if exp is not None:
        ex = exp.rename(columns={c: f"exp_{c}" for c in exp.columns if c not in META})
        t = t.merge(ex, on=META, how="left")
    return t.sort_values(["node_name", "timestamp"]).reset_index(drop=True)
