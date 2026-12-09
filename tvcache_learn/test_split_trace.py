"""Task split: valid sub-traces, disjoint and complete tasks, bad fractions rejected."""
import tempfile
import unittest
from pathlib import Path

from tvcache_eval.trace import load_trace

from .split_trace import NAMES, main, split_tasks

REPO = Path(__file__).resolve().parent.parent


class SplitTraceTest(unittest.TestCase):
    def test_balanced_split_is_valid_disjoint_and_complete(self):
        src = REPO / "data/synthetic/balanced"
        source = load_trace(src)
        with tempfile.TemporaryDirectory() as tmp:
            main([str(src), tmp, "--seed", "3"])
            parts = [load_trace(Path(tmp) / name) for name in NAMES]
        self.assertEqual(sum(len(p.events) for p in parts), len(source.events))
        tasks = [{e["task_id"] for e in p.events} for p in parts]
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(tasks[i] & tasks[j])
        self.assertEqual(set().union(*tasks), {e["task_id"] for e in source.events})
        self.assertTrue(all(p.validation["valid"] for p in parts))

    def test_fractions_must_be_three_positive_and_sum_to_one(self):
        for bad in ([0.5, 0.5, 0.5], [0.5, 0.5], [1.0, 0.0, 0.0]):
            with self.assertRaises(ValueError):
                split_tasks({"a", "b", "c", "d"}, bad, 0)

    def test_too_few_tasks_for_every_split_raises(self):
        with self.assertRaises(ValueError):
            split_tasks({"a", "b"}, [0.6, 0.1, 0.3], 0)

    def test_same_seed_same_split(self):
        tasks = {f"t{i}" for i in range(50)}
        self.assertEqual(split_tasks(tasks, [0.6, 0.1, 0.3], 1), split_tasks(tasks, [0.6, 0.1, 0.3], 1))


if __name__ == "__main__":
    unittest.main()


def test_folds_cover_every_task_once():
    from tvcache_learn.split_trace import fold_tasks
    tasks = {f"t{i}" for i in range(10)}
    folds = fold_tasks(tasks, 3, seed=0)
    assert set().union(*folds) == tasks
    assert sum(len(f) for f in folds) == len(tasks)
    assert sorted(len(f) for f in folds) == [3, 3, 4]
    assert fold_tasks(tasks, 3, seed=0) == folds

