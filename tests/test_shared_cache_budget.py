import unittest
from types import SimpleNamespace

from tvcache_eval.evaluator import Decision, EvaluationError, evaluate
from tvcache_eval.policies import ReferencePolicy


def trace_with_snapshots():
    nodes = {
        node_id: dict(node_id=node_id, parent_id=None, depth=1, runtime_ms=1.0,
                      tool_cost_usd=0, value_bytes=8, cache_entry_bytes=16,
                      tool_call=dict(tool="terminal", mutates_state=True),
                      snapshot_candidate=dict(handle_bytes=4, external_bytes=60,
                                              create_ms=1, restore_ms=1))
        for node_id in ("a", "b")
    }
    events = [dict(event_index=i, node_id=node_id, time_ms=i, phase=0,
                   task_id="task", rollout_id=node_id, is_last=True)
              for i, node_id in enumerate(nodes)]
    return SimpleNamespace(name="shared-cache-test", nodes=nodes, events=events, validation={})


class SharedCacheBudgetTests(unittest.TestCase):
    def test_shared_budget_counts_result_and_snapshot_together(self):
        report = evaluate(trace_with_snapshots(), memory_budget_bytes=100,
                          external_budget_bytes=150, total_cache_budget_bytes=130,
                          policy=ReferencePolicy("lru"))
        metrics = report["metrics"]
        self.assertEqual(metrics["snapshot_creations"], 2)
        self.assertEqual(metrics["evictions"], 1)
        self.assertEqual(metrics["peak_combined_cache_bytes"], 76)

    def test_snapshot_that_cannot_fit_leaves_room_for_its_result(self):
        report = evaluate(trace_with_snapshots(), memory_budget_bytes=100,
                          total_cache_budget_bytes=64, policy=ReferencePolicy("lfu"))
        self.assertEqual(report["metrics"]["snapshot_creations"], 0)
        self.assertEqual(report["metrics"]["admissions"], 2)
        self.assertEqual(report["metrics"]["peak_combined_cache_bytes"], 24)

    def test_supplied_decisions_cannot_exceed_shared_budget(self):
        decisions = [Decision(i, node_id, False, admit=True, store_snapshot=True)
                     for i, node_id in enumerate(("a", "b"))]
        with self.assertRaisesRegex(EvaluationError, "combined result and snapshot"):
            evaluate(trace_with_snapshots(), memory_budget_bytes=100,
                     total_cache_budget_bytes=130, decisions=decisions)


if __name__ == "__main__":
    unittest.main()
