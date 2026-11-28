#!/usr/bin/env python3
"""
simulate_network.py -- replay a recorded EVA-Guard run as if the Ethereum devnet were live.

Instead of starting the Kurtosis/Docker enclave and running collect_metrics.py, this reads a
recorded run from data/<scenario>/ and writes it, one poll at a time and in real time, into an
output folder in exactly the format collect_metrics.py produces:

    <out-dir>/metrics_long.csv.gz   (one gzip member appended per poll, like the collector)
    <out-dir>/rpc.csv               (header once, then one row per node per poll)

Point the dashboard (or `eva_guard_pipeline.py watch`) at <out-dir> and it can't tell the
difference from a live collector.

Scenarios (folders under --data-dir):
    ec               -> data/ec               (eclipse run)
    dos              -> data/dos              (DoS run)
    ec/attack_window -> data/ec/attack_window (any sub-folder, e.g. one cut by inspectdata.ipynb)
    C:/some/folder   -> any folder holding metrics_long.csv.gz (+ rpc.csv)

-----------------------------------------------------------------------------------------------
USAGE

  # standalone, in its own terminal:
  python simulate_network.py --scenario dos --data-dir ../data --out-dir ../sim_raw

  # then, in another terminal:
  python dashboard_app.py --raw-dir ../sim_raw --stage1-dir ... --stage2-dir ...

  # or let the dashboard start the simulator itself (one command):
  python dashboard_app.py --simulate dos --stage1-dir ... --stage2-dir ...

Options worth knowing:
  --speed 5        replay 5x faster than real time (a 25-min run in ~5 min)
  --max-gap 30     a recording gap longer than this many seconds is replayed as this long (the
                   rows keep their real relative timestamps, only the wait is shortened)
  --no-rebase      keep the recorded epoch timestamps instead of shifting the run so it starts
                   "now" (rebasing is on by default so the dashboard shows current times)
  --loop           start over when the recording ends (timestamps keep increasing)

-----------------------------------------------------------------------------------------------
MISSING rpc.csv (fallback only; data/ec and data/dos both ship a real one)

If a scenario folder has no rpc.csv, a stand-in is built from the Prometheus metrics in the same
run: up/peer counts/head block/head slot/sync distance/is_syncing. That is enough for the node
cards and the rpc_* Stage-1 features. What it CANNOT
rebuild are the raw peer-ID lists (el_admin_peers_raw / cl_peers_raw) used by the Stage-2 peer-
turnover features, and RPC latencies/errors -- those come out empty, so model output on such a
replay is less reliable than on a real rpc.csv. Drop the real rpc.csv from that run into the
scenario folder and it will be used instead, automatically.
"""
import argparse
import csv
import gzip
import io
import os
import sys
import threading
import time

import numpy as np
import pandas as pd

SCENARIOS = {"ec": "ec", "eclipse": "ec", "dos": "dos"}

# node index -> (el_client, cl_client), same layout as the devnet / PAIRS in dashboard_app.py
NODE_CLIENTS = {**{f"node-{i}": ("geth", "lighthouse") for i in range(1, 6)},
                **{f"node-{i}": ("nethermind", "teku") for i in range(6, 9)}}

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

# Same column order as collect_metrics.py's RPC_HEADER, so the synthesized file looks identical.
RPC_COLUMNS = [
    "timestamp", "label", "node_name", "el_client", "cl_client",
    "el_admin_peers_raw", "el_admin_peers_ms", "el_admin_peers_err",
    "el_block_number_raw", "el_block_number_ms", "el_block_number_err",
    "el_syncing_raw", "el_syncing_ms", "el_syncing_err",
    "el_net_peer_count_raw", "el_net_peer_count_ms", "el_net_peer_count_err",
    "cl_syncing_raw", "cl_syncing_ms", "cl_syncing_err",
    "cl_peers_raw", "cl_peers_ms", "cl_peers_err",
    "cl_peer_count_raw", "cl_peer_count_ms", "cl_peer_count_err",
    "cl_health_raw", "cl_health_ms", "cl_health_err",
    "el_up", "el_peers", "el_peers_inbound", "el_peers_outbound", "el_block_number", "el_is_syncing",
    "cl_up", "cl_peers_connected", "cl_peers_inbound", "cl_peers_outbound", "cl_peers_disconnected",
    "cl_peers_connecting", "cl_head_slot", "cl_sync_distance", "cl_is_syncing", "cl_is_optimistic",
    "cl_el_offline",
]

# rpc column -> list of (layer, metric name or prefix) to try, first match wins.
# A name ending in "{" matches any labelled variant of that metric (nethermind/teku/exporter).
SYNTH_MAP = {
    "el_up":              [("el", "up")],
    "cl_up":              [("cl", "up")],
    "el_peers":           [("el", "p2p_peers"), ("el", "ethereum_peer_count{"),
                           ("exporter", "eth_exe_net_peer_count{")],
    "el_peers_inbound":   [("el", "p2p_peers_inbound")],
    "el_peers_outbound":  [("el", "p2p_peers_outbound")],
    "el_block_number":    [("el", "chain_head_block"), ("el", "ethereum_best_known_block_number{")],
    "cl_peers_connected": [("cl", "libp2p_peers")],
    "cl_peers_inbound":   [("cl", 'beacon_peer_count{direction="inbound"}'),
                           ("exporter", 'eth_con_peers{direction="inbound",module="general",node="consensus",state="connected"}')],
    "cl_peers_outbound":  [("cl", 'beacon_peer_count{direction="outbound"}'),
                           ("exporter", 'eth_con_peers{direction="outbound",module="general",node="consensus",state="connected"}')],
    "cl_head_slot":       [("cl", "beacon_head_slot"), ("exporter", "eth_con_sync_head_slot{")],
    "cl_sync_distance":   [("exporter", "eth_con_sync_distance{")],
    "cl_is_syncing":      [("exporter", "eth_con_sync_is_syncing{")],
    "cl_is_optimistic":   [("exporter", "eth_con_sync_is_optimistic{")],
}


def log(msg):
    print(f"[simulator] {msg}", flush=True)


def scenario_label(scenario):
    """Short name shown in logs / the dashboard: 'ec', 'dos', or the folder path as given."""
    return SCENARIOS.get(scenario.lower(), scenario.replace("\\", "/").strip("/"))


def resolve_scenario_dir(data_dir, scenario):
    """`scenario` is a name (ec / eclipse / dos), a folder inside data_dir (e.g. 'ec/attack_window'),
    or any folder path. The folder must contain metrics_long.csv.gz (rpc.csv is optional)."""
    key = SCENARIOS.get(scenario.lower(), scenario)
    candidates = [os.path.join(data_dir, key), key]          # inside data/, then as a plain path
    for path in candidates:
        if os.path.exists(os.path.join(path, "metrics_long.csv.gz")):
            return os.path.abspath(path)
    tried = ", ".join(os.path.abspath(c) for c in candidates)
    raise SystemExit(f"no metrics_long.csv.gz for scenario {scenario!r} (looked in: {tried}). "
                     f"Use ec, dos, a folder inside --data-dir such as ec/attack_window, or a full path.")


def synthesize_rpc(metrics):
    """Build an rpc.csv stand-in (one row per timestamp x node) from Prometheus metrics."""
    m = metrics[["timestamp", "label", "node_name", "layer", "metric", "value"]].copy()
    m["value"] = pd.to_numeric(m["value"], errors="coerce")
    m = m.dropna(subset=["value"])

    # Resolve each wanted (layer, name-or-prefix) to the concrete metric names in this run. Every
    # candidate is kept with its priority, because different clients expose different names
    # (geth p2p_peers vs nethermind ethereum_peer_count); per node, the best one present wins.
    present = m.groupby("layer")["metric"].unique().to_dict()
    wanted = {}   # (layer, concrete metric) -> [(rpc column, priority), ...]
    for col, candidates in SYNTH_MAP.items():
        for prio, (layer, name) in enumerate(candidates):
            names = present.get(layer, [])
            hits = [n for n in names if n.startswith(name)] if name.endswith("{") else \
                   [n for n in names if n == name]
            for h in hits:
                wanted.setdefault((layer, h), []).append((col, prio))

    parts = []
    for (layer, metric), targets in wanted.items():
        g = m[(m["layer"] == layer) & (m["metric"] == metric)]
        for col, prio in targets:
            parts.append(g.assign(col=col, prio=prio))
    sub = pd.concat(parts, ignore_index=True)
    # max over labelled variants within one (node, poll, column, priority), then keep the
    # highest-priority (lowest number) candidate that this node actually has.
    sub = (sub.groupby(["timestamp", "label", "node_name", "col", "prio"], observed=True)["value"].max()
              .reset_index().sort_values("prio")
              .drop_duplicates(["timestamp", "label", "node_name", "col"]))
    rpc = (sub.pivot_table(index=["timestamp", "label", "node_name"], columns="col",
                           values="value", aggfunc="first", observed=True)
              .reset_index())
    rpc.columns.name = None

    # Every node at every poll, so a node whose metrics vanished still shows up (as down).
    grid = (m[["timestamp", "label"]].drop_duplicates()
              .merge(pd.DataFrame({"node_name": sorted(NODE_CLIENTS, key=lambda n: int(n.split("-")[1]))}),
                     how="cross"))
    rpc = grid.merge(rpc, on=["timestamp", "label", "node_name"], how="left")

    rpc["el_client"] = rpc["node_name"].map(lambda n: NODE_CLIENTS.get(n, ("", ""))[0])
    rpc["cl_client"] = rpc["node_name"].map(lambda n: NODE_CLIENTS.get(n, ("", ""))[1])
    for c in ("el_up", "cl_up"):
        rpc[c] = rpc.get(c, pd.Series(np.nan, index=rpc.index)).fillna(0)
    rpc["el_is_syncing"] = 0
    rpc["cl_peers_disconnected"] = 0
    rpc["cl_peers_connecting"] = 0
    rpc["cl_el_offline"] = (rpc["el_up"] == 0).astype(int)
    for c in RPC_COLUMNS:
        if c not in rpc:
            rpc[c] = np.nan
    return rpc[RPC_COLUMNS].sort_values(["timestamp", "node_name"]).reset_index(drop=True)


def load_scenario(scenario_dir):
    metrics = pd.read_csv(os.path.join(scenario_dir, "metrics_long.csv.gz"), dtype={"value": "string"})
    rpc_path = os.path.join(scenario_dir, "rpc.csv")
    if os.path.exists(rpc_path):
        rpc = pd.read_csv(rpc_path, on_bad_lines="skip", dtype=str, keep_default_na=False)
        rpc["timestamp"] = rpc["timestamp"].astype(float)
        synthesized = False
    else:
        rpc = synthesize_rpc(metrics)
        synthesized = True
    return metrics, rpc, synthesized


def _fmt_ts(x):
    return f"{x:.1f}"


class Replayer:
    def __init__(self, scenario, data_dir=DEFAULT_DATA_DIR, out_dir="sim_raw", speed=1.0,
                 max_gap=30.0, rebase=True, loop=False):
        self.scenario_dir = resolve_scenario_dir(data_dir, scenario)
        self.scenario = scenario_label(scenario)
        self.out_dir = out_dir
        self.speed = max(speed, 1e-6)
        self.max_gap = max_gap
        self.rebase = rebase
        self.loop = loop
        self.stop_event = threading.Event()
        self.status = {"scenario": self.scenario, "poll": 0, "n_polls": 0, "lap": 0,
                       "rpc_synthesized": False, "finished": False}

    def prepare_out_dir(self):
        os.makedirs(self.out_dir, exist_ok=True)
        for name in ("metrics_long.csv.gz", "rpc.csv"):
            p = os.path.join(self.out_dir, name)
            if os.path.exists(p):
                os.remove(p)

    def run(self):
        log(f"loading {self.scenario_dir} ...")
        metrics, rpc, synthesized = load_scenario(self.scenario_dir)
        self.status["rpc_synthesized"] = synthesized
        if synthesized:
            log("no rpc.csv in this scenario -> using a stand-in built from Prometheus metrics "
                "(peer-turnover features and RPC latencies will be empty; see module docstring)")

        m_cols = list(metrics.columns)
        r_cols = list(rpc.columns)
        m_by_ts = {ts: g for ts, g in metrics.groupby("timestamp", sort=True)}
        r_by_ts = {ts: g for ts, g in rpc.groupby("timestamp", sort=True)}
        poll_ts = sorted(set(m_by_ts) | set(r_by_ts))
        if not poll_ts:
            raise SystemExit("scenario has no rows")
        t_first, t_last = poll_ts[0], poll_ts[-1]
        lap_len = (t_last - t_first) + 10.0
        self.status["n_polls"] = len(poll_ts)

        self.prepare_out_dir()
        metrics_path = os.path.join(self.out_dir, "metrics_long.csv.gz")
        rpc_path = os.path.join(self.out_dir, "rpc.csv")
        log(f"replaying {len(poll_ts)} polls ({(t_last - t_first) / 60:.1f} min recorded) at "
            f"{self.speed:g}x into {os.path.abspath(self.out_dir)}")

        base = time.time() if self.rebase else t_first
        lap = 0
        header_written = {"m": False, "r": False}
        while not self.stop_event.is_set():
            self.status["lap"] = lap
            prev_ts = None
            for i, ts in enumerate(poll_ts):
                if self.stop_event.is_set():
                    break
                if prev_ts is not None:
                    wait = min(ts - prev_ts, self.max_gap) / self.speed
                    if self.stop_event.wait(wait):
                        break
                prev_ts = ts
                new_ts = base + (ts - t_first) + lap * lap_len

                if ts in m_by_ts:
                    g = m_by_ts[ts].copy()
                    g["timestamp"] = _fmt_ts(new_ts)
                    buf = io.StringIO()
                    g.to_csv(buf, index=False, header=not header_written["m"], columns=m_cols,
                             quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
                    with gzip.open(metrics_path, "at", newline="") as f:
                        f.write(buf.getvalue())
                    header_written["m"] = True

                if ts in r_by_ts:
                    g = r_by_ts[ts].copy()
                    g["timestamp"] = _fmt_ts(new_ts)
                    buf = io.StringIO()
                    g.to_csv(buf, index=False, header=not header_written["r"], columns=r_cols,
                             lineterminator="\n")
                    with open(rpc_path, "a", newline="", encoding="utf-8") as f:
                        f.write(buf.getvalue())
                    header_written["r"] = True

                self.status["poll"] = i + 1
                if (i + 1) % 6 == 0 or i == 0 or i + 1 == len(poll_ts):
                    log(f"lap {lap + 1} poll {i + 1}/{len(poll_ts)}  "
                        f"(recorded t+{ts - t_first:.0f}s)")
            if not self.loop:
                break
            lap += 1
            log("recording finished -> looping")
        self.status["finished"] = True
        log("replay finished" if not self.stop_event.is_set() else "replay stopped")

    def start_thread(self):
        t = threading.Thread(target=self.run, name="eva-simulator", daemon=True)
        t.start()
        return t

    def stop(self):
        self.stop_event.set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True,
                    help="ec, dos, a folder inside --data-dir (e.g. ec/attack_window), or a folder path")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="folder holding ec/ and dos/ (default: %(default)s)")
    ap.add_argument("--out-dir", default="sim_raw", help="where to write metrics_long.csv.gz + rpc.csv (wiped on start)")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier (1 = real time)")
    ap.add_argument("--max-gap", type=float, default=30.0, help="cap on any single wait between polls, seconds")
    ap.add_argument("--no-rebase", action="store_true", help="keep recorded timestamps instead of starting at now")
    ap.add_argument("--loop", action="store_true", help="restart from the beginning when the recording ends")
    args = ap.parse_args()

    r = Replayer(args.scenario, args.data_dir, args.out_dir, args.speed, args.max_gap,
                 rebase=not args.no_rebase, loop=args.loop)
    try:
        r.run()
    except KeyboardInterrupt:
        r.stop()
        log("stopped")


if __name__ == "__main__":
    sys.exit(main())
