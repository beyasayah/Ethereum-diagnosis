import gzip
import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import dashboard_app


class LiveDataTests(unittest.TestCase):
    def test_reads_flushed_rows_from_open_gzip_member(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "metrics.csv.gz")
            writer = gzip.open(path, "at", newline="")
            try:
                writer.write("timestamp,value\n100,1\n200,")
                writer.flush()

                result = dashboard_app.safe_read_gzip_csv(path)
            finally:
                writer.close()

        self.assertEqual(result.to_dict("records"), [{"timestamp": 100, "value": 1}])

    def test_reads_complete_members_before_an_open_member(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "metrics.csv.gz")
            with gzip.open(path, "wt", newline="") as writer:
                writer.write("timestamp,value\n100,1\n")

            writer = gzip.open(path, "at", newline="")
            try:
                writer.write("200,2\n")
                writer.flush()
                result = dashboard_app.safe_read_gzip_csv(path)
            finally:
                writer.close()

        self.assertEqual(
            result.to_dict("records"),
            [{"timestamp": 100, "value": 1}, {"timestamp": 200, "value": 2}],
        )

    def test_live_feature_builder_uses_previous_poll_for_counter_rates(self):
        metrics = pd.DataFrame([
            {"timestamp": 100, "label": "live", "node_name": "node-1",
             "layer": "el", "client": "geth", "metric": "p2p_ingress", "value": 100},
            {"timestamp": 110, "label": "live", "node_name": "node-1",
             "layer": "el", "client": "geth", "metric": "p2p_ingress", "value": 300},
            {"timestamp": 100, "label": "live", "node_name": "node-1",
             "layer": "cl", "client": "lighthouse", "metric": "libp2p_peers", "value": 4},
            {"timestamp": 110, "label": "live", "node_name": "node-1",
             "layer": "cl", "client": "lighthouse", "metric": "libp2p_peers", "value": 5},
        ])
        rpc = pd.DataFrame([
            {"timestamp": 100, "label": "live", "node_name": "node-1",
             "el_block_number": 10, "cl_head_slot": 20, "el_peers": 2,
             "el_peers_inbound": 1, "cl_peers_connected": 2, "cl_peers_inbound": 1},
            {"timestamp": 110, "label": "live", "node_name": "node-1",
             "el_block_number": 12, "cl_head_slot": 22, "el_peers": 3,
             "el_peers_inbound": 1, "cl_peers_connected": 3, "cl_peers_inbound": 1},
        ])

        tables = dashboard_app.build_pair_tables(dashboard_app.pivot_wide(metrics), rpc)
        latest = tables["geth_lighthouse"].query("timestamp == 110").iloc[0]

        self.assertEqual(latest["el_p2p_in_bytes"], 20)

    def test_interpreter_only_calls_llm_once_per_flag_episode(self):
        import queue
        interp = object.__new__(dashboard_app.Interpreter)   # skip __init__: no agent/API needed
        interp.cooldown_s, interp.queue, interp.last = 300.0, queue.Queue(maxsize=5), {}

        def flag(ts, label):
            event, node = {"node_name": "node-1", "timestamp": ts, "stage2_label": label}, {}
            interp.maybe_submit(event, node)
            return event["interpretation"]["status"]

        self.assertEqual(flag(990, "normal"), "skipped_not_attack")   # Stage 2 says normal -> no LLM
        self.assertEqual(flag(995, None), "skipped_not_attack")       # no Stage-2 label -> no LLM
        self.assertEqual(flag(1000, "eclipse"), "pending")   # new episode -> LLM call
        self.assertEqual(flag(1010, "eclipse"), "reused")    # still flagged, same label
        self.assertEqual(flag(1020, "dos_p2p"), "pending")   # label changed -> new call
        self.assertEqual(flag(1330, "dos_p2p"), "pending")   # cooldown elapsed -> new call
        self.assertEqual(flag(1340, "normal"), "skipped_not_attack")
        self.assertEqual(flag(1350, "dos_p2p"), "pending")   # attack again after a normal flag -> new call
        self.assertEqual(interp.queue.qsize(), 4)

    def test_interpretation_reply_is_parsed_into_grounded_citations(self):
        sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        import interpretation_agent as ia

        passages = [{"source": "notes.md", "section": "Eclipse", "text": "eclipsed nodes keep few peers"},
                    {"source": "paper.pdf", "section": "p. 3", "text": "sync distance rises"}]
        reply = ('```json\n{"hypothesis": "Eclipse", "explanation": "Few peers [1]; lagging [2]; bogus [9].",'
                 ' "evidence": [{"passage": 2, "feature": "cl_sync_distance", "observation": "6 vs 0"}]}\n```')
        r = ia._parse_llm_response(reply, passages)
        self.assertEqual(r["hypothesis"], "eclipse")
        self.assertTrue(r["grounded"])
        self.assertEqual([c["n"] for c in r["citations"]], [1, 2])     # [9] isn't a real passage
        self.assertEqual(r["citations"][1]["source"], "paper.pdf")

        r = ia._parse_llm_response("sorry, I cannot", passages)
        self.assertTrue(r["fallback"])
        self.assertFalse(r["grounded"])
        self.assertEqual(ia._normalize_hypothesis("DoS flooding"), "dos_p2p")

    def test_confirmation_waits_for_its_window_then_gets_a_verdict(self):
        event = {"timestamp": 1000.0, "node_name": "node-1", "pair": "geth_lighthouse",
                 "stage2_label": "eclipse"}
        node_state, pending = {}, []
        dashboard_app.queue_confirmation(event, node_state, pending)
        self.assertEqual(node_state["confirmation"]["verdict"], "PENDING")

        end = 1000 + dashboard_app.CONFIRM_WINDOW_S                         # t + confirm window
        rpc = pd.DataFrame({"timestamp": [700, 800, 900, 1000, 1000 + 10, 1000 + 20, end],
                            "node_name": ["node-1"] * 7,
                            "cl_sync_distance": [0, 0, 0, 0, 0, 0, 0],
                            "cl_is_syncing": [0, 0, 0, 0, 0, 0, 0]})
        dashboard_app.run_due_confirmations(pending, {}, rpc, end - 1, end - 1)  # window not covered yet
        self.assertEqual(len(pending), 1)
        dashboard_app.run_due_confirmations(pending, {}, rpc, end, end)          # window reached
        self.assertEqual(pending, [])
        conf = node_state["confirmation"]                                    # same dict, updated in place
        self.assertEqual(conf["verdict"], "NOT_CONFIRMED")
        self.assertEqual((conf["corroborating"], conf["available"]), (0, 2))
        self.assertIs(event["confirmation"], conf)

    def test_card_keeps_last_finished_verdict_while_newer_flags_are_checked(self):
        rpc = pd.DataFrame({"timestamp": [700, 800, 900, 1000, 1050, 1100, 1120, 1130],
                            "node_name": ["node-9"] * 8, "cl_sync_distance": [0] * 8,
                            "cl_is_syncing": [0] * 8})
        node_state, pending = {}, []
        original = dashboard_app.STATE["nodes"]
        dashboard_app.STATE["nodes"] = {"node-9": node_state}
        try:
            first = {"timestamp": 1000.0, "node_name": "node-9", "pair": "geth_lighthouse", "stage2_label": "eclipse"}
            dashboard_app.queue_confirmation(first, node_state, pending)
            end = 1000 + dashboard_app.CONFIRM_WINDOW_S
            dashboard_app.run_due_confirmations(pending, {}, rpc, end, end)         # first one decided
            second = dict(first, timestamp=1010.0)
            dashboard_app.queue_confirmation(second, node_state, pending)           # newer, still running
        finally:
            dashboard_app.STATE["nodes"] = original
        self.assertEqual(node_state["confirmation"]["verdict"], "NOT_CONFIRMED")    # not "PENDING"
        self.assertEqual(node_state["confirmations_pending"], 1)

    def test_episode_evidence_is_cumulative_until_reset(self):
        from confirmation_agent import confirm_event
        w = dashboard_app.CONFIRM_WINDOW_S
        # sync distance jumps for the first flag's window, then the new baseline already contains it
        h = w // 2                                    # two rows inside every confirm window
        ts = [700, 800, 900, 1000, 1000 + h, 1100, 1200, 1300, 1300 + h]
        rpc = pd.DataFrame({"timestamp": ts, "node_name": ["node-1"] * len(ts),
                            "cl_sync_distance": [1, 1, 1, 9, 9, 9, 9, 9, 9],
                            "cl_is_syncing": [0] * len(ts)})
        ev = lambda t: {"timestamp": t, "node_name": "node-1", "pair": "geth_lighthouse", "stage2_label": "eclipse"}
        episode = {}
        first = confirm_event(ev(1000.0), {}, rpc, ["node-1"], state=episode)
        later = confirm_event(ev(1300.0), {}, rpc, ["node-1"], state=episode)
        fresh = confirm_event(ev(1300.0), {}, rpc, ["node-1"], state={})
        self.assertEqual(first["n_signals_corroborating"], 1)
        self.assertEqual(later["n_signals_corroborating"], 1)    # still counted within the episode
        self.assertEqual(fresh["n_signals_corroborating"], 0)    # new episode starts from zero

    def test_confirmed_as_soon_as_two_signals_then_keeps_collecting(self):
        w = dashboard_app.CONFIRM_WINDOW_S
        ts = [700, 800, 900, 1000, 1010, 1020, 1000 + w]
        rpc = pd.DataFrame({"timestamp": ts, "node_name": ["node-9"] * len(ts),
                            "cl_sync_distance": [1, 1, 1, 9, 9, 9, 9],        # rises -> evidence
                            "cl_is_syncing":    [0, 0, 0, 1, 1, 1, 1]})       # flips -> evidence
        node_state, pending = {}, []
        original = dashboard_app.STATE["nodes"]
        dashboard_app.STATE["nodes"] = {"node-9": node_state}
        try:
            event = {"timestamp": 1000.0, "node_name": "node-9", "pair": "geth_lighthouse", "stage2_label": "eclipse"}
            dashboard_app.queue_confirmation(event, node_state, pending, episode={})
            seen = rpc[rpc.timestamp <= 1020]                                    # only 20 s of the window so far
            dashboard_app.run_due_confirmations(pending, {}, seen, 1020, 1020)
            self.assertEqual(node_state["confirmation"]["verdict"], "CONFIRMED")  # before the window ended
            self.assertEqual(node_state["confirmation"]["corroborating"], 2)
            self.assertEqual(len(pending), 1)                                    # still collecting
            dashboard_app.run_due_confirmations(pending, {}, rpc, 1000 + w, 1000 + w)
            self.assertEqual(pending, [])                                        # window closed
            self.assertEqual(node_state["confirmation"]["verdict"], "CONFIRMED")
        finally:
            dashboard_app.STATE["nodes"] = original

    def test_api_state_serializes_pandas_and_numpy_scalars(self):
        original_nodes = dashboard_app.STATE["nodes"]
        dashboard_app.STATE["nodes"] = {
            "node-1": {
                "node_name": "node-1",
                "el_up": np.int64(1),
                "el_peers": np.int64(0),
                "cpu": np.nan,
            }
        }
        try:
            response = dashboard_app.app.test_client().get("/api/state")
        finally:
            dashboard_app.STATE["nodes"] = original_nodes

        self.assertEqual(response.status_code, 200)
        node = response.get_json()["nodes"][0]
        self.assertEqual(node["el_up"], 1)
        self.assertEqual(node["el_peers"], 0)
        self.assertIsNone(node["cpu"])


if __name__ == "__main__":
    unittest.main()
