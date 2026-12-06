"""Admission labels and budgets on hand-made data."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from .admission import budgets_kib, labels, load_rows, nearest_tuned


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


class AdmissionDataTest(unittest.TestCase):
    def test_labels_use_next_request_and_censor_never_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / "trace"
            trace.mkdir()
            order = ["a", "b", "a", "c", "b"]
            write(trace / "events.jsonl", [{"event_index": i, "node_id": n} for i, n in enumerate(order)])
            write(trace / "nodes.jsonl", [{"node_id": n, "runtime_ms": 1.0} for n in "abc"])
            dump = Path(tmp) / "rows.jsonl"
            header = {"format": "tvcache-admissions-v1", "feature_names": ["f0", "f1"], "trace_dir": str(trace)}
            rows = [{"event_index": i, "node_id": n, "x": [float(i), 1.0]} for i, n in [(0, "a"), (1, "b"), (3, "c"), (2, "a")]]
            write(dump, [header, *rows])
            x, distance, names = load_rows([dump])
        self.assertEqual(names, ["f0", "f1"])
        self.assertEqual(x.shape, (4, 2))
        self.assertEqual(distance[:2].tolist(), [2.0, 3.0])
        self.assertTrue(math.isinf(distance[2]) and math.isinf(distance[3]))
        np.testing.assert_array_equal(labels(distance, 2), [1, 0, 0, 0])
        np.testing.assert_array_equal(labels(distance, 3), [1, 1, 0, 0])

    def test_rejects_other_dump_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "rows.jsonl"
            write(dump, [{"format": "tvcache-candidates-v1"}])
            with self.assertRaises(ValueError):
                load_rows([dump])

    def test_budgets_are_kib_fractions_of_unique_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary.json").write_text(json.dumps({"unique_cache_entry_bytes": 10 * 2**20}))
            self.assertEqual(budgets_kib(tmp, [0.02, 0.25]), {0.02: 205, 0.25: 2560})

    def test_full_trace_budget_uses_nearest_tuned_fraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            for f in ("0.02", "0.1", "0.25"):
                (Path(tmp) / f"f{f}.json").write_text("{}")
            pick = lambda fraction: nearest_tuned(Path(tmp), fraction).name
            self.assertEqual(pick(0.123), "f0.1.json")
            self.assertEqual(pick(0.49), "f0.25.json")
            self.assertEqual(pick(0.03), "f0.02.json")
            with self.assertRaises(SystemExit):
                nearest_tuned(Path(tmp) / "missing", 0.1)


if __name__ == "__main__":
    unittest.main()
