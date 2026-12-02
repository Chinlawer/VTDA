"""Regression checks for published metrics and saved count validation."""
import csv
import unittest
from pathlib import Path

from vtda.data import protocol
from vtda.metrics import from_counts, sequence_metrics, session_metrics


class MetricTests(unittest.TestCase):
    def test_archived_s2s_counts(self):
        config, _ = protocol("S2S")
        path = Path(__file__).resolve().parents[1] / "results/s2s_counts.csv"
        with path.open(newline="") as stream:
            result = from_counts(config, csv.DictReader(stream))
        self.assertAlmostEqual(result["mAcc"], 0.8464203085433536)
        self.assertAlmostEqual(result["BAcc"], 0.673765953700806)
        self.assertAlmostEqual(result["A_inc"], 0.46889226100151745)
        self.assertAlmostEqual(result["F"], 0.08846244718063033)

    def test_forgetting_uses_group_best_and_allows_improvement(self):
        history = [dict(Acc=.8, groups=[.8]),
                   dict(Acc=.7, groups=[.7, .5]),
                   dict(Acc=.8, BAcc=.7, A_base=.9, A_inc=.6, groups=[.9, .4, .8])]
        result = sequence_metrics(history)
        self.assertAlmostEqual(result["F"], 0)
        self.assertAlmostEqual(sequence_metrics([
            dict(Acc=.8, groups=[.8]),
            dict(Acc=.9, groups=[.9, .8])])["F"], -.1)

    def test_counts_reject_missing_and_duplicate_rows(self):
        config = dict(sessions=[[0], [1]])
        rows = [dict(session=0, class_id=0, correct=8, total=10)]
        with self.assertRaises(ValueError):
            from_counts(config, rows)
        with self.assertRaises(ValueError):
            from_counts(config, rows + rows)
        with self.assertRaises(ValueError):
            session_metrics([1, 2], [0, 2], [[0], [1]])


if __name__ == "__main__":
    unittest.main()
