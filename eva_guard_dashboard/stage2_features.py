"""
stage2_features.py — the Stage-2-only feature logic (peer turnover), factored out of
eva_guard_feature_engineering.ipynb so training and the live pipeline use the exact same code.

This is a straight copy of cells 3 of the feature-engineering notebook (_el_peer_ids,
_cl_peer_ids, _peer_set_features, build_turnover_features, add_turnover). Nothing here changes
behavior versus what you already trained with — it just gives the live pipeline a module to
import instead of re-typing the logic a second time (the same train/serve-skew trap that bit the
exp_* features earlier: two copies of "the same" logic drift apart silently).

If you want a single source of truth going forward, change the feature-engineering notebook's
cell 3 to `from stage2_features import *` instead of defining these functions inline. Not required
to run the pipeline below — it works either way — but it removes the duplication.
"""
import json
import pandas as pd


def _el_peer_ids(raw_json):
    """el_admin_peers_raw -> set of peer ids (geth/nethermind admin_peers both expose 'id')."""
    if not isinstance(raw_json, str) or not raw_json:
        return set()
    try:
        peers = json.loads(raw_json)
    except (ValueError, TypeError):
        return set()
    if not isinstance(peers, list):
        return set()
    return {p.get("id") for p in peers if isinstance(p, dict) and p.get("id")}


def _cl_peer_ids(raw_json):
    """cl_peers_raw -> set of peer ids ('/eth/v1/node/peers' response: {'data': [{'peer_id': ...}]})."""
    if not isinstance(raw_json, str) or not raw_json:
        return set()
    try:
        body = json.loads(raw_json)
    except (ValueError, TypeError):
        return set()
    data = body.get("data") if isinstance(body, dict) else None
    if not isinstance(data, list):
        return set()
    return {p.get("peer_id") for p in data if isinstance(p, dict) and p.get("peer_id")}


def _peer_set_features(prev_ids, curr_ids):
    """One poll's turnover features vs. the previous poll, for one node, one layer."""
    curr_n = len(curr_ids)
    if not prev_ids:
        return dict(turnover=0.0, new_ratio=0.0, drop_ratio=0.0, count=curr_n, count_delta=0)
    prev_n = len(prev_ids)
    kept = prev_ids & curr_ids
    lost = prev_ids - curr_ids
    new = curr_ids - prev_ids
    union = prev_ids | curr_ids
    turnover = 1 - len(kept) / len(union) if union else 0.0
    new_ratio = len(new) / curr_n if curr_n else 0.0          # high -> EL-style replacement
    drop_ratio = len(lost) / prev_n                            # high -> peers leaving (either layer)
    count_delta = curr_n - prev_n                              # strongly negative -> CL-style collapse
    return dict(turnover=turnover, new_ratio=new_ratio, drop_ratio=drop_ratio,
                count=curr_n, count_delta=count_delta)


def build_turnover_features(rpc_raw, state=None):
    """
    rpc.csv (with *_raw columns intact) -> one row per (timestamp, node) of EL/CL turnover features.

    `state`, if given, is a dict with keys "prev_el" / "prev_cl" (node_name -> previous poll's
    peer-id set) carried in from the caller. This lets the live pipeline process one poll at a
    time (batch of 1 row per node) while still comparing against the *actual* previous poll,
    instead of against nothing (which the offline notebook's own first row does, because there is
    no "previous" there). Training/offline use can leave `state=None` and get the original
    notebook behavior back exactly.
    """
    r = rpc_raw.sort_values(["node_name", "timestamp"]).reset_index(drop=True)
    el_sets = r["el_admin_peers_raw"].map(_el_peer_ids) if "el_admin_peers_raw" in r else pd.Series([set()] * len(r))
    cl_sets = r["cl_peers_raw"].map(_cl_peer_ids) if "cl_peers_raw" in r else pd.Series([set()] * len(r))

    prev_el = state["prev_el"] if state is not None else {}
    prev_cl = state["prev_cl"] if state is not None else {}

    rows = []
    for node, el_ids, cl_ids, ts in zip(r["node_name"], el_sets, cl_sets, r["timestamp"]):
        el_f = _peer_set_features(prev_el.get(node, set()), el_ids)
        cl_f = _peer_set_features(prev_cl.get(node, set()), cl_ids)
        prev_el[node], prev_cl[node] = el_ids, cl_ids
        rows.append({"timestamp": ts, "node_name": node,
                     **{f"el_peer_{k}": v for k, v in el_f.items()},
                     **{f"cl_peer_{k}": v for k, v in cl_f.items()}})

    if state is not None:
        state["prev_el"], state["prev_cl"] = prev_el, prev_cl
    return pd.DataFrame(rows)


def add_turnover(X, turnover):
    """Left-merge turnover features into a Stage-1 node table (X_gl or X_nt)."""
    if X is None:
        return None
    return X.merge(turnover, on=["timestamp", "node_name"], how="left")
