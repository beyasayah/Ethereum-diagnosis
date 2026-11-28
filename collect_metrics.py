#!/usr/bin/env python3
"""
EVA-Guard — collect ALL Prometheus metrics of every node (no hand-written metric list).

Why this design
  * Nodes are discovered from Prometheus /api/v1/targets, so instance labels are always right.
  * Each cycle asks Prometheus for EVERY series of each target ({instance=..., job=...}),
    evaluated at ONE shared timestamp -> perfectly aligned across the 8 nodes.
  * Data is written in LONG format (one row per series per cycle). The schema never changes,
    so metrics that appear later (event counters, attack-only metrics) can't break the CSV.
  * `pivot` turns it into one wide CSV per (layer, client) for ML.
  * RPC: every cycle, each node's EL JSON-RPC and CL REST API are queried at the SAME timestamp.
    Raw JSON + latency (ms) + error per call are kept, plus a few parsed numbers -> raw/rpc.csv.
    Latency/errors can only be measured at collection time, and they are key DoS/RPC-abuse evidence.

Subcommands
  python3 collect_all_metrics.py targets                       # check discovery first
  python3 collect_all_metrics.py collect --label normal --interval 10 --duration 3600
  python3 collect_all_metrics.py collect --label eclipse --interval 10 --duration 1800
  python3 collect_all_metrics.py pivot                         # long -> wide CSVs

Common options: --prom http://127.0.0.1:61270   --nodes 8
RPC endpoints:  --enclave <name>   (auto-discovered with `kurtosis port print`, recommended:
                                    host ports change every time the enclave restarts)
                --rpc-config f.json (manual: {"node-1": {"el_rpc": "http://..", "cl_api": "http://.."}})
                neither -> DEFAULT_RPC below.   --no-rpc to disable.
"""
import argparse
import csv
import gzip
import json
import os
import re
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
def _parse_enclave_inspect(enclave_name):
    """
    Parses `kurtosis enclave inspect <enclave>` output into:
    {service_name: {port_name: "host:port", ...}, ...}
    """
    result = subprocess.run(
        ["kurtosis", "enclave", "inspect", enclave_name, "--full-uuids"],
        capture_output=True, text=True, check=True,
    )
    services = {}
    current_service = None
    for line in result.stdout.splitlines():
        name_match = re.match(r"^\s*Name:\s+(\S+)", line)
        if name_match:
            current_service = name_match.group(1)
            services[current_service] = {}
            continue
        port_match = re.match(r"^\s*(\w+):\s*\d+/tcp\s*->\s*(\S+:\d+)", line)
        if port_match and current_service:
            port_name, host_port = port_match.groups()
            services[current_service][port_name.lower()] = host_port
    return services


def discover_el_rpc_endpoints(enclave_name):
    services = _parse_enclave_inspect(enclave_name)
    rpc_map = {}
    for service_name, ports in services.items():
        node_match = re.search(r"el-(\d+)-", service_name)
        if node_match and "rpc" in ports:
            node_id = f"node-{node_match.group(1)}"
            rpc_map[node_id] = {"el_rpc": f"http://{ports['rpc']}"}
    return rpc_map


def discover_prometheus_endpoint(enclave_name):
    services = _parse_enclave_inspect(enclave_name)
    for service_name, ports in services.items():
        if "prometheus" in service_name.lower():
            host_port = ports.get("http") or next(iter(ports.values()), None)
            if host_port:
                return f"http://{host_port}"
    return None
DEFAULT_PROM = None
DEFAULT_LONG = "./raw/metrics_long.csv.gz"
# Histogram buckets explode the column count and add little for detection; _sum/_count are kept.
DEFAULT_EXCLUDE = r"_bucket$"

# Metrics actually needed (Stage-1 features + Eclipse/DoS evidence + health). Prometheus filters
# server-side with __name__=~"...", so "node-1": {"el_rpc": "http://127.0.0.1:59322"},
DEFAULT_RPC = {}
# RE2 regex, matched against the WHOLE metric name. Use --all-metrics to collect everything.
KEEP_METRICS = [
    # always: target health
    "up", "scrape_duration_seconds", "scrape_samples_scraped",
    # process resources (all clients)
    "process_.*",
    # --- geth (EL) ---
    "p2p_peers", "p2p_peers_inbound", "p2p_peers_outbound",
    "p2p_dials", "p2p_dials_success", "p2p_dials_error_.*",
    "p2p_serves", "p2p_serves_success", "p2p_serves_error_.*",
    "p2p_ingress", "p2p_egress", "discover_ingress", "discover_egress",
    "eth_protocols_eth_(ingress|egress)_handshake_error_.*",
    "chain_head_block", "chain_head_finalized",
    "txpool_pending", "txpool_slots",
    "eth_fetcher_transaction_(announces|broadcasts)_in",
    "system_cpu_.*", "system_memory_(used|held|allocs|frees)",
    "rpc_requests", "rpc_success", "rpc_failure",
    # --- nethermind (EL) ---
    "ethereum_peer_count", "ethereum_best_known_block_number", "nethermind_sync_peers",
    "nethermind_(incoming|outgoing)_connections", "nethermind_(local|remote)_disconnects_total",
    "nethermind_handshakes", "nethermind_handshake_timeouts",
    "nethermind_(incoming|outgoing)_p2p_message(s|_bytes)", "nethermind_discovery_bytes_received",
    "nethermind_pending_transactions_.*", "nethermind_last_block_processing_time_in_ms",
    "nethermind_json_rpc_(requests|errors)", "dotnet_total_memory_bytes",
    # --- lighthouse (CL) ---
    "libp2p_peers", "libp2p_peer_(connect|disconnect)_event_total",
    "gossipsub_mesh_peer_counts", "gossipsub_mesh_peer_churn_events_total",
    "gossipsub_scoring_penalties_total", "gossipsub_topic_msg_.*",
    "libp2p_rpc_requests_total", "discovery_bytes", "discovery_query_peers_found.*",
    "beacon_head_slot", "beacon_finalized_epoch", "beacon_block_delay_.*",
    "beacon_fork_choice_reorg_distance", "beacon_processor_queue_time_sum",
    # --- teku (CL) ---
    "beacon_peer_count", "network_subnet_peer_count", "network_peer_.*",
    "libp2p_gossip_messages_total", "libp2p_rpc_requests_.*",
    "beacon_block_import_delay_latest", "beacon_reorgs_total",
    "jvm_memory_(used_bytes|bytes_used)", "jvm_gc_collection_seconds_sum", "jvm_threads_current",
    # --- impact evidence (confirmation stage) ---
    "beacon_participation_.*",
    # --- exporter (client-agnostic) ---
    "eth_exe_block_head_.*", "eth_exe_net_peer_count", "eth_con_peers", "eth_con_sync_.*",
]
KEEP_REGEX = "|".join(KEEP_METRICS)

# Kurtosis naming: el-1-geth-lighthouse, cl-6-teku-nethermind, vc-3-lighthouse-geth ...
KURTOSIS_RE = re.compile(r"(?:^|[^a-z])(el|cl|vc)-(\d+)-([a-z0-9]+)-([a-z0-9]+)")
# Anything else that carries "<n>-<client>-<client>" (e.g. the metrics exporter)
GENERIC_RE = re.compile(r"(?:^|[^0-9])(\d+)-([a-z0-9]+)-([a-z0-9]+)")

LONG_HEADER = ["timestamp", "label", "node_name", "layer", "client", "job", "instance", "metric", "value"]

DEFAULT_RPC_OUT = "./raw/rpc.csv"
# Fallback = endpoints from your previous collector (valid only for that enclave run).
# Kurtosis ethereum-package port ids
EL_RPC_PORT_ID, CL_HTTP_PORT_ID = "rpc", "http"
RPC_TIMEOUT = 5
# (column prefix, kind, method-or-path)
RPC_CALLS = [
    ("el_admin_peers", "el", "admin_peers"),
    ("el_block_number", "el", "eth_blockNumber"),
    ("el_syncing", "el", "eth_syncing"),
    ("el_net_peer_count", "el", "net_peerCount"),
    ("cl_syncing", "cl", "/eth/v1/node/syncing"),
    ("cl_peers", "cl", "/eth/v1/node/peers?state=connected"),
    ("cl_peer_count", "cl", "/eth/v1/node/peer_count"),
    ("cl_health", "cl", "/eth/v1/node/health"),
]
RPC_PARSED = ["el_up", "el_peers", "el_peers_inbound", "el_peers_outbound", "el_block_number",
              "el_is_syncing", "cl_up", "cl_peers_connected", "cl_peers_inbound", "cl_peers_outbound",
              "cl_peers_disconnected", "cl_peers_connecting", "cl_head_slot", "cl_sync_distance",
              "cl_is_syncing", "cl_is_optimistic", "cl_el_offline"]
RPC_HEADER = (["timestamp", "label", "node_name", "el_client", "cl_client"]
              + [f"{p}_{s}" for p, _, _ in RPC_CALLS for s in ("raw", "ms", "err")]
              + RPC_PARSED)
# ----------------------------------------
def discover_el_rpc_endpoints(enclave_name):
    """
    Query the running Kurtosis enclave and build {"node-N": {"el_rpc": "http://host:port"}}
    automatically, instead of hardcoding host ports that change on every restart.
    """
    result = subprocess.run(
        ["kurtosis", "enclave", "inspect", enclave_name, "--full-uuids"],
        capture_output=True, text=True, check=True,
    )
    output = result.stdout

    rpc_map = {}
    current_service = None
    for line in output.splitlines():
        name_match = re.match(r"^\s*Name:\s+(\S+)", line)
        if name_match:
            current_service = name_match.group(1)
            continue
        # Looks for a line like: "rpc: 8545/tcp -> 127.0.0.1:60222"
        port_match = re.search(r"\brpc\b.*?->\s*(\S+:\d+)", line, re.IGNORECASE)
        if port_match and current_service:
            node_match = re.search(r"el-(\d+)-", current_service)
            if node_match:
                node_id = f"node-{node_match.group(1)}"
                rpc_map[node_id] = {"el_rpc": f"http://{port_match.group(1)}"}
    return rpc_map

# --------------------------------------------------------------------------- HTTP
def prom_get(base, path, timeout=30, **params):
    url = base.rstrip("/") + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = json.load(r)
    if body.get("status") != "success":
        raise RuntimeError(f"Prometheus error on {path}: {body}")
    return body["data"]


# --------------------------------------------------------------------------- discovery
def classify(labels):
    """Return (layer, node_index, client) for a target, or None if it isn't a node target."""
    inst, job = labels.get("instance", ""), labels.get("job", "")
    for s in (inst, job):
        m = KURTOSIS_RE.search(s.lower())
        if m:
            return m.group(1), int(m.group(2)), m.group(3)
    for s in (job, inst):
        m = GENERIC_RE.search(s.lower())
        if m:
            if "exporter" in (job + inst).lower():
                return "exporter", int(m.group(1)), "exporter"
            layer = re.sub(r"[^a-z0-9]+", "_", job.lower()).strip("_") or "other"
            return layer, int(m.group(1)), m.group(2)
    return None


def discover_targets(base, max_nodes):
    targets, skipped = [], []
    for t in prom_get(base, "/api/v1/targets")["activeTargets"]:
        labels = t["labels"]
        c = classify(labels)
        if c is None or (max_nodes and not 1 <= c[1] <= max_nodes):
            skipped.append(labels)
            continue
        layer, idx, client = c
        targets.append({
            "layer": layer, "client": client, "node_name": f"node-{idx}", "idx": idx,
            "job": labels.get("job", ""), "instance": labels.get("instance", ""),
            # labels Prometheus attaches to every series of this target -> drop them from keys
            "target_label_keys": set(labels.keys()),
            "health": t.get("health"), "last_error": t.get("lastError", ""),
        })
    targets.sort(key=lambda t: (t["idx"], t["layer"]))
    return targets, skipped


# --------------------------------------------------------------------------- collection
def series_key(metric_labels, target_label_keys):
    labels = dict(metric_labels)
    name = labels.pop("__name__", "unknown")
    extra = {k: v for k, v in labels.items() if k not in target_label_keys}
    if not extra:
        return name
    return name + "{" + ",".join(f'{k}="{v}"' for k, v in sorted(extra.items())) + "}"


METRIC_FILTER = KEEP_REGEX        # set to None by --all-metrics


def fetch_target(base, target, eval_ts, exclude_re):
    sel = '{instance="%s",job="%s"' % (target["instance"], target["job"])
    if METRIC_FILTER:
        sel += ',__name__=~"%s"' % METRIC_FILTER
    sel += "}"
    try:
        res = prom_get(base, "/api/v1/query", query=sel, time=f"{eval_ts:.3f}")["result"]
    except Exception as e:  # connection reset, timeout, bad JSON... -> skip this target this cycle
        print(f"[warn] {target['job']}@{target['instance']}: {type(e).__name__}: {e}", file=sys.stderr)
        return target, []
    out = []
    for s in res:
        name = s["metric"].get("__name__", "")
        if exclude_re and exclude_re.search(name):
            continue
        out.append((series_key(s["metric"], target["target_label_keys"]), s["value"][1]))
    return target, out


# --------------------------------------------------------------------------- RPC
def kurtosis_port(enclave, service, port_id):
    try:
        r = subprocess.run(["kurtosis", "port", "print", enclave, service, port_id],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        print(f"[warn] kurtosis port print {service} {port_id}: {e}", file=sys.stderr)
        return None
    lines = [l.strip() for l in r.stdout.splitlines() if l.strip()]
    if r.returncode or not lines:
        print(f"[warn] kurtosis port print {service} {port_id}: {r.stderr.strip()}", file=sys.stderr)
        return None
    url = lines[-1]
    return url if url.startswith("http") else "http://" + url


def build_rpc_nodes(args, targets):
    """Returns [{node_name, el_client, cl_client, el_rpc, cl_api}] for nodes 1..N."""
    by_node = {}
    for t in targets:
        if t["layer"] in ("el", "cl"):
            n = by_node.setdefault(t["node_name"], {"node_name": t["node_name"], "idx": t["idx"]})
            n[f"{t['layer']}_client"] = t["client"]
            n[f"{t['layer']}_service"] = t["job"]  # Kurtosis job name == service name
    if args.enclave:
        for n in by_node.values():
            print(f"  resolving ports for {n['node_name']} via kurtosis ...", end="", flush=True)
            n["el_rpc"] = kurtosis_port(args.enclave, n.get("el_service", ""), EL_RPC_PORT_ID)
            n["cl_api"] = kurtosis_port(args.enclave, n.get("cl_service", ""), CL_HTTP_PORT_ID)
            print(f" EL={n['el_rpc']} CL={n['cl_api']}", flush=True)
        os.makedirs("./raw", exist_ok=True)
        with open("./raw/rpc_endpoints.json", "w") as f:
            json.dump({k: {"el_rpc": v.get("el_rpc"), "cl_api": v.get("cl_api")} for k, v in by_node.items()},
                      f, indent=2)
    else:
        cfg = DEFAULT_RPC
        if args.rpc_config:
            with open(args.rpc_config) as f:
                cfg = json.load(f)
        for name, ep in cfg.items():
            n = by_node.setdefault(name, {"node_name": name, "idx": int(re.sub(r"\D", "", name) or 0)})
            n.update({"el_rpc": ep.get("el_rpc"), "cl_api": ep.get("cl_api")})
    return sorted(by_node.values(), key=lambda n: n["idx"])


def timed_el(url, method):
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": []}).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=RPC_TIMEOUT) as r:
            body = json.load(r)
        ms = (time.perf_counter() - t) * 1000
        if "error" in body:
            return None, ms, json.dumps(body["error"])[:300]
        return body.get("result"), ms, None
    except Exception as e:  # timeouts / refused connections are data, not crashes
        return None, (time.perf_counter() - t) * 1000, f"{type(e).__name__}: {str(e)[:200]}"


def timed_cl(base, path):
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(base.rstrip("/") + path, timeout=RPC_TIMEOUT) as r:
            raw = r.read()
            status = r.status
        ms = (time.perf_counter() - t) * 1000
        if path.endswith("/health"):
            return status, ms, None          # 200 ready, 206 syncing
        return json.loads(raw or b"null"), ms, None
    except urllib.error.HTTPError as e:
        ms = (time.perf_counter() - t) * 1000
        if path.endswith("/health"):
            return e.code, ms, None          # 503 = not initialized / unhealthy
        return None, ms, f"HTTP {e.code}"
    except Exception as e:
        return None, (time.perf_counter() - t) * 1000, f"{type(e).__name__}: {str(e)[:200]}"


def _int(x):
    try:
        return int(x, 16) if isinstance(x, str) and x.startswith("0x") else int(x)
    except (TypeError, ValueError):
        return None


def collect_rpc_row(node, eval_ts, label):
    row = {"timestamp": eval_ts, "label": label, "node_name": node["node_name"],
           "el_client": node.get("el_client"), "cl_client": node.get("cl_client")}
    res = {}
    for prefix, kind, target in RPC_CALLS:
        base = node.get("el_rpc" if kind == "el" else "cl_api")
        if not base:
            val, ms, err = None, None, "no endpoint"
        else:
            val, ms, err = (timed_el if kind == "el" else timed_cl)(base, target)
        res[prefix] = val
        row[f"{prefix}_raw"] = json.dumps(val) if val is not None else None
        row[f"{prefix}_ms"] = round(ms, 2) if ms is not None else None
        row[f"{prefix}_err"] = err

    # --- parsed numbers (cheap, handy for ML; raw stays for normalize.py)
    el_ok = [row[f"{p}_err"] is None for p, k, _ in RPC_CALLS if k == "el"]
    cl_ok = [row[f"{p}_err"] is None for p, k, _ in RPC_CALLS if k == "cl"]
    row["el_up"], row["cl_up"] = int(any(el_ok)), int(any(cl_ok))

    peers = res["el_admin_peers"]
    if isinstance(peers, list):
        inbound = sum(1 for p in peers if (p.get("network") or {}).get("inbound"))
        row.update(el_peers=len(peers), el_peers_inbound=inbound, el_peers_outbound=len(peers) - inbound)
    row["el_block_number"] = _int(res["el_block_number"])
    if row["el_syncing_err"] is None:
        row["el_is_syncing"] = int(res["el_syncing"] not in (False, None))

    cl_peers = (res["cl_peers"] or {}).get("data") if isinstance(res["cl_peers"], dict) else None
    if isinstance(cl_peers, list):
        inbound = sum(1 for p in cl_peers if p.get("direction") == "inbound")
        row.update(cl_peers_inbound=inbound, cl_peers_outbound=len(cl_peers) - inbound)
    pc = (res["cl_peer_count"] or {}).get("data") if isinstance(res["cl_peer_count"], dict) else None
    if isinstance(pc, dict):
        row.update(cl_peers_connected=_int(pc.get("connected")), cl_peers_disconnected=_int(pc.get("disconnected")),
                   cl_peers_connecting=_int(pc.get("connecting")))
    elif isinstance(cl_peers, list):
        row["cl_peers_connected"] = len(cl_peers)
    sy = (res["cl_syncing"] or {}).get("data") if isinstance(res["cl_syncing"], dict) else None
    if isinstance(sy, dict):
        row.update(cl_head_slot=_int(sy.get("head_slot")), cl_sync_distance=_int(sy.get("sync_distance")),
                   cl_is_syncing=int(bool(sy.get("is_syncing"))),
                   cl_is_optimistic=int(bool(sy.get("is_optimistic"))) if "is_optimistic" in sy else None,
                   cl_el_offline=int(bool(sy.get("el_offline"))) if "el_offline" in sy else None)
    return row


def safe_rpc_row(node, eval_ts, label):
    """collect_rpc_row that can never raise: a parsing surprise still yields a row."""
    try:
        return collect_rpc_row(node, eval_ts, label)
    except Exception as e:
        print(f"[warn] rpc parse failed for {node['node_name']}: {type(e).__name__}: {e}", file=sys.stderr)
        return {"timestamp": eval_ts, "label": label, "node_name": node["node_name"],
                "el_client": node.get("el_client"), "cl_client": node.get("cl_client")}


def open_rpc_writer(path):
    """Fixed header; if an old file has a different header it is moved aside (never mixed)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, newline="") as f:
            old = next(csv.reader(f), [])
        if old != RPC_HEADER:
            backup = f"{path}.old-{int(time.time())}"
            os.rename(path, backup)
            print(f"[info] {path} had a different header -> moved to {backup}")
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.DictWriter(f, fieldnames=RPC_HEADER)
    if new:
        w.writeheader()
    return f, w


def open_long_writer(path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    f = gzip.open(path, "at", newline="") if path.endswith(".gz") else open(path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(LONG_HEADER)
    return f, w


def cmd_collect(args):
    exclude_re = re.compile(args.exclude) if args.exclude else None
    print(f"Reading targets from Prometheus {args.prom} ...", flush=True)
    try:
        targets, _ = discover_targets(args.prom, args.nodes)
    except Exception as e:
        sys.exit(f"Cannot reach Prometheus at {args.prom}: {type(e).__name__}: {e}\n"
                 f"-> check its port with `kurtosis enclave inspect <enclave>` and pass --prom http://127.0.0.1:<port>")
    if not targets:
        sys.exit("No node targets found — run the `targets` subcommand to debug.")
    print(f"  {len(targets)} node targets found", flush=True)
    rpc_nodes = [] if args.no_rpc else build_rpc_nodes(args, targets)
    print(f"Collecting {len(targets)} targets + RPC for {len(rpc_nodes)} nodes, label='{args.label}', "
          f"every {args.interval}s -> {args.out}" + ("" if args.no_rpc else f" + {args.rpc_out}"))

    f, w = open_long_writer(args.out)
    rf, rw = (None, None) if args.no_rpc else open_rpc_writer(args.rpc_out)
    start, cycles = time.time(), 0
    try:
        with ThreadPoolExecutor(max_workers=min(32, len(targets) + len(rpc_nodes))) as pool:
            while True:
                t0 = time.time()
                eval_ts = round(t0, 0)  # one shared evaluation time for every node
                try:
                    rpc_futs = [pool.submit(safe_rpc_row, n, eval_ts, args.label) for n in rpc_nodes]
                    futures = [pool.submit(fetch_target, args.prom, t, eval_ts, exclude_re) for t in targets]
                    rpc_rows = sorted((fu.result() for fu in rpc_futs), key=lambda r: r["node_name"])
                    if rw:
                        rw.writerows(rpc_rows)
                        rf.flush()
                    per_node, scrape_failed = {}, []
                    for fut in futures:
                        t, series = fut.result()
                        if any(k == "up" and v != "1" for k, v in series):
                            scrape_failed.append(f"{t['node_name']}/{t['layer']}")
                        for key, val in series:
                            w.writerow([eval_ts, args.label, t["node_name"], t["layer"], t["client"],
                                        t["job"], t["instance"], key, val])
                        per_node[f"{t['node_name']}/{t['layer']}"] = len(series)
                    f.flush()
                    cycles += 1
                    empty = [k for k, n in per_node.items() if n == 0]
                    msg = (f"[cycle {cycles}] {time.strftime('%H:%M:%S')} {sum(per_node.values())} series "
                           f"({time.time() - t0:.1f}s)")
                    if empty:
                        msg += f"  | NO DATA: {', '.join(empty)}"
                    if scrape_failed:
                        msg += f"  | SCRAPE FAILED (up=0): {', '.join(scrape_failed)}"
                    rpc_down = [f"{r['node_name']}/{l}" for r in rpc_rows for l in ("el", "cl") if not r.get(f"{l}_up")]
                    if rpc_rows:
                        msg += f"  | rpc {len(rpc_rows)} nodes" + (f", DOWN: {', '.join(rpc_down)}" if rpc_down else "")
                    print(msg, flush=True)
                    for r in rpc_rows:  # individual RPC call failures (node itself still answering)
                        errs = [f"{p}({r.get(p + '_err')})" for p, _, _ in RPC_CALLS
                                if r.get(p + "_err") and r.get(p.split("_")[0] + "_up")]
                        if errs:
                            print(f"    [rpc err] {r['node_name']}: {', '.join(errs)}", flush=True)
                except Exception:
                    # never let one bad cycle kill a long baseline run
                    print(f"[error] cycle at {time.strftime('%H:%M:%S')} failed, continuing:", file=sys.stderr)
                    traceback.print_exc()

                if args.duration and time.time() - start >= args.duration:
                    break
                time.sleep(max(0.0, args.interval - (time.time() - t0)))  # no drift
    except KeyboardInterrupt:
        print(f"\nStopped after {cycles} cycles.")
    finally:
        f.close()
        if rf:
            rf.close()


# --------------------------------------------------------------------------- targets
def cmd_targets(args):
    targets, skipped = discover_targets(args.prom, args.nodes)
    exclude_re = re.compile(args.exclude) if args.exclude else None
    now = time.time()
    print(f"{'node':8} {'layer':9} {'client':11} {'health':7} {'series':>6}  job @ instance")
    for t in targets:
        _, series = fetch_target(args.prom, t, now, exclude_re)
        print(f"{t['node_name']:8} {t['layer']:9} {t['client']:11} {t['health'] or '?':7} {len(series):>6}  "
              f"{t['job']} @ {t['instance']}" + (f"   ERROR: {t['last_error']}" if t["last_error"] else ""))
    nodes = sorted({t["idx"] for t in targets})
    print(f"\nnodes found: {nodes}")
    for layer in sorted({t["layer"] for t in targets}):
        have = {t["idx"] for t in targets if t["layer"] == layer}
        missing = [n for n in range(1, (args.nodes or max(nodes)) + 1) if n not in have]
        if missing:
            print(f"  layer '{layer}' missing for nodes {missing}")
    if skipped:
        print("\nskipped targets (not recognised as a node):")
        for lab in skipped:
            print(f"  job={lab.get('job')} instance={lab.get('instance')}")
    if not args.no_rpc:
        print("\nRPC endpoints (test call: eth_blockNumber / CL syncing):")
        for n in build_rpc_nodes(args, targets):
            r = collect_rpc_row(n, now, "test")
            el = f"block={r['el_block_number']}" if r["el_block_number_err"] is None else f"ERR {r['el_block_number_err']}"
            cl = f"slot={r['cl_head_slot']}" if r["cl_syncing_err"] is None else f"ERR {r['cl_syncing_err']}"
            print(f"  {n['node_name']:8} EL {n.get('el_rpc')!s:26} {el:30} CL {n.get('cl_api')!s:26} {cl}")


# --------------------------------------------------------------------------- pivot
def cmd_pivot(args):
    import pandas as pd

    df = pd.read_csv(args.out, dtype={"metric": "string", "value": "string"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    os.makedirs(args.wide_dir, exist_ok=True)
    for (layer, client), g in df.groupby(["layer", "client"]):
        wide = g.pivot_table(index=["timestamp", "node_name", "label"], columns="metric",
                             values="value", aggfunc="last").reset_index()
        wide.columns.name = None
        path = os.path.join(args.wide_dir, f"{layer}_{client}.csv")
        wide.to_csv(path, index=False)
        feats = wide.columns[3:]
        sparse = [c for c in feats if wide[c].isna().mean() > 0.5]
        print(f"{path}: {len(wide)} rows, {len(feats)} metrics "
              f"({len(sparse)} are >50% missing — often event counters that appear later; fill 0 if counter)")
    if os.path.exists(args.rpc_out):
        import shutil
        dst = os.path.join(args.wide_dir, "rpc.csv")
        shutil.copyfile(args.rpc_out, dst)
        print(f"{dst}: copied (already one row per node per timestamp)")


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prom", default=None, help="Prometheus base URL (default: found via --enclave, else DEFAULT_PROM)")
    p.add_argument("--nodes", type=int, default=8, help="keep node indices 1..N (0 = all)")
    p.add_argument("--all-metrics", action="store_true",
                   help="collect every series (heavy); default = only KEEP_METRICS")
    p.add_argument("--exclude", default=DEFAULT_EXCLUDE, help="regex of metric names to skip ('' = keep all)")
    p.add_argument("--out", default=DEFAULT_LONG, help="long-format output (.csv or .csv.gz)")
    p.add_argument("--rpc-out", default=DEFAULT_RPC_OUT, help="RPC output CSV")
    p.add_argument("--enclave", help="Kurtosis enclave name -> auto-discover RPC host ports")
    p.add_argument("--rpc-config", help="JSON {node-N: {el_rpc, cl_api}} if not using --enclave")
    p.add_argument("--no-rpc", action="store_true", help="Prometheus only")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("targets", help="show discovered node targets and series counts")

    c = sub.add_parser("collect", help="poll Prometheus and append long-format rows")
    c.add_argument("--label", default="normal")
    c.add_argument("--interval", type=int, default=10)
    c.add_argument("--duration", type=int, default=0, help="seconds, 0 = until Ctrl+C")

    pv = sub.add_parser("pivot", help="long -> one wide CSV per (layer, client)")
    pv.add_argument("--wide-dir", default="./wide")

    args = p.parse_args()
    global METRIC_FILTER
    if args.all_metrics:
        METRIC_FILTER = None
    print("Metrics: " + ("ALL series" if METRIC_FILTER is None else f"{len(KEEP_METRICS)} selected patterns (KEEP_METRICS)"), flush=True)
    if args.prom is None:
        found = kurtosis_port(args.enclave, "prometheus", "http") if args.enclave else None
        args.prom = found or DEFAULT_PROM
        print(f"Prometheus: {args.prom}" + (" (found via kurtosis)" if found else " (default)"), flush=True)
    {"targets": cmd_targets, "collect": cmd_collect, "pivot": cmd_pivot}[args.cmd](args)


if __name__ == "__main__":
    main()
