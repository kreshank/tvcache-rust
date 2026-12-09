import unittest
from types import SimpleNamespace

from tvcache_eval.evaluator import Decision, EvaluationError, evaluate


def chain_trace():
    """One rollout: a (runtime 100) then b; next call starts 150 ms after a starts."""
    nodes = {
        "a": dict(node_id="a", parent_id=None, depth=1, runtime_ms=100.0, tool_cost_usd=0,
                  value_bytes=8, cache_entry_bytes=16, tool_call=dict(tool="t", mutates_state=True),
                  snapshot_candidate=dict(handle_bytes=4, external_bytes=10, create_ms=80, restore_ms=5)),
        "b": dict(node_id="b", parent_id="a", depth=2, runtime_ms=10.0, tool_cost_usd=0,
                  value_bytes=8, cache_entry_bytes=16, tool_call=dict(tool="t", mutates_state=True),
                  snapshot_candidate=dict(handle_bytes=4, external_bytes=10, create_ms=30, restore_ms=5)),
    }
    events = [dict(event_index=0, node_id="a", time_ms=0.0, phase=0, task_id="x", rollout_id="r", is_last=False),
              dict(event_index=1, node_id="b", time_ms=150.0, phase=0, task_id="x", rollout_id="r", is_last=True)]
    return SimpleNamespace(name="async-test", nodes=nodes, events=events, validation={})


def snapshot_both():
    return [Decision(0, "a", False, admit=True, store_snapshot=True),
            Decision(1, "b", False, admit=True, store_snapshot=True)]


class AsyncSnapshotTests(unittest.TestCase):
    def run_timing(self, timing):
        return evaluate(chain_trace(), memory_budget_bytes=1000, decisions=snapshot_both(),
                        snapshot_timing=timing)["metrics"]

    def test_blocking_charges_full_create_time(self):
        m = self.run_timing("blocking")
        self.assertEqual(m["snapshot_create_ms"], 110)
        self.assertEqual(m["snapshot_create_work_ms"], 110)

    def test_async_charges_only_what_outlasts_the_gap(self):
        m = self.run_timing("async")
        # a: 80 ms create, 50 ms gap before b starts -> 30 ms wait; b: last call -> 0.
        self.assertEqual(m["snapshot_create_ms"], 30)
        self.assertEqual(m["snapshot_create_work_ms"], 110)
        self.assertEqual(m["modeled_request_ms"], 100 + 10 + 30)

    def test_unknown_timing_is_rejected(self):
        with self.assertRaises(EvaluationError):
            self.run_timing("eventually")


def diverging_trace():
    """Rollout r1 runs a (stateful, 100 ms) then b; rollout r2 hits a, then misses on c (child of a).
    r2's generation gap between a and c is 30 ms."""
    def node(i, parent, depth, runtime, snap=True):
        return dict(node_id=i, parent_id=parent, depth=depth, runtime_ms=runtime, tool_cost_usd=0,
                    value_bytes=8, cache_entry_bytes=16, tool_call=dict(tool="t", mutates_state=True),
                    snapshot_candidate=dict(handle_bytes=4, external_bytes=10, create_ms=10, restore_ms=40) if snap else None)
    nodes = {"a": node("a", None, 1, 100.0), "b": node("b", "a", 2, 5.0), "c": node("c", "a", 2, 7.0)}
    def ev(i, n, t, r, last):
        return dict(event_index=i, node_id=n, time_ms=t, phase=0, task_id="x", rollout_id=r, is_last=last)

    events = [ev(0, "a", 0.0, "r1", False), ev(1, "b", 200.0, "r1", True),
              ev(2, "a", 1000.0, "r2", False), ev(3, "c", 1130.0, "r2", True)]
    return SimpleNamespace(name="diverge", nodes=nodes, events=events, validation={})


def diverging_decisions(snapshot):
    return [Decision(0, "a", False, admit=True, store_snapshot=snapshot), Decision(1, "b", False),
            Decision(2, "a", True), Decision(3, "c", False)]


class HitExecutionTests(unittest.TestCase):
    def run_mode(self, snapshot, **kw):
        return evaluate(diverging_trace(), memory_budget_bytes=1000, decisions=diverging_decisions(snapshot),
                        **kw)["metrics"]

    def test_lazy_hit_replays_the_skipped_call(self):
        m = self.run_mode(False)
        self.assertEqual(m["replay_time_ms"], 100)          # r2 rebuilds a before c
        self.assertEqual(m["modeled_request_ms"], 100 + 5 + 0 + 107)

    def test_background_hit_needs_no_replay(self):
        m = self.run_mode(False, hit_execution="background")
        # r2's hit on a runs in the background (100 ms); 30 ms of generation covers part of it
        self.assertEqual(m["replay_time_ms"], 0)
        self.assertEqual(m["catchup_wait_ms"], 70)
        self.assertEqual(m["background_tool_ms"], 100)
        self.assertEqual(m["modeled_request_ms"], 100 + 5 + 0 + 70 + 7)

    def test_prefork_hides_a_restore_once_the_fork_is_warm(self):
        cold = self.run_mode(True)
        warm = self.run_mode(True, prefork=True)
        self.assertEqual(cold["snapshot_restore_ms"], 40)   # restores a's snapshot for c
        self.assertEqual(warm["snapshot_restore_ms"], 0)    # fork ready at 0+100+10+40 < 1130


if __name__ == "__main__":
    unittest.main()
