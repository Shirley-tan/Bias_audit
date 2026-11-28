"""Focused checks for rates, missing weeks, group coverage, and time leakage."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import bias_audit as a


class AuditTests(unittest.TestCase):
    def test_metrics_and_tied_average_precision(self):
        df = pd.DataFrame({"planning_area": ["A"] * 4, "target_week": pd.date_range("2018-01-01", periods=4, freq="W-MON"),
                           "y_true": [1, 0, 1, 0], "y_pred": [1, 1, 0, 0], "y_score": [.8, .8, .4, .1]})
        m = a.compute_metrics(df, min_n=1, min_pos=1, min_neg=1)
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (1, 1, 1, 1))
        self.assertEqual(m["recall"], .5)
        self.assertEqual(m["false_negative_rate"], .5)
        self.assertEqual(m["false_positive_rate"], .5)
        self.assertEqual(m["precision"], .5)
        self.assertAlmostEqual(m["average_precision"], 7 / 12)
        self.assertTrue(np.isnan(a.average_precision([0, 0], [.1, .9])))

    def test_undefined_rates_are_not_misreported_as_zero(self):
        df = pd.DataFrame({"planning_area": ["A", "A"], "target_week": pd.to_datetime(["2018-01-01", "2018-01-08"]),
                           "y_true": [0, 0], "y_pred": [0, 0]})
        m = a.compute_metrics(df, 1, 1, 1)
        self.assertTrue(np.isnan(m["recall"]))
        self.assertTrue(np.isnan(m["false_negative_rate"]))
        self.assertTrue(np.isnan(m["precision"]))
        self.assertEqual(m["false_positive_rate"], 0)
        self.assertTrue(m["small_or_undefined"])

    def test_missing_week_stays_missing_in_baseline(self):
        h = pd.DataFrame({"planning_area": ["A", "A", "A"],
                          "week_start": pd.to_datetime(["2020-01-06", "2020-01-20", "2020-01-27"]),
                          "n_localities": [2, 5, 5]})
        p = a.make_baseline(h, 3).set_index("target_week")
        self.assertTrue(np.isnan(p.loc[pd.Timestamp("2020-01-13"), "y_true"]))
        self.assertTrue(np.isnan(p.loc[pd.Timestamp("2020-01-20"), "y_score"]))
        self.assertEqual(p.loc[pd.Timestamp("2020-01-27"), "y_true"], 1)
        self.assertEqual(p.loc[pd.Timestamp("2020-01-27"), "y_score"], 1)
        self.assertTrue(np.isnan(p.loc[pd.Timestamp("2020-01-27"), "new_eligible"]))

    def test_tied_history_values_are_not_split(self):
        h = pd.DataFrame({"planning_area": ["A", "B", "C", "D"],
                          "week_start": pd.to_datetime(["2017-12-25"] * 4), "n_localities": [0, 0, 0, 4]})
        b, q1, q2 = a.calculate_burden(h, pd.Timestamp("2017-12-25"), pd.Timestamp("2017-12-25"), 3, 1)
        self.assertEqual(q1, 0)
        self.assertEqual(q2, 0)
        self.assertEqual(b.set_index("planning_area").loc["A", "burden_group"], "Low")
        self.assertEqual(b.set_index("planning_area").loc["C", "burden_group"], "Low")
        self.assertEqual(b.set_index("planning_area").loc["D", "burden_group"], "High")

    def test_end_to_end_with_estates_and_cutoff_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            history = pd.DataFrame([
                (area, week, count)
                for area, counts in {"A": [0, 0, 0, 0], "B": [0, 4, 0, 4], "C": [4, 4, 4, 4]}.items()
                for week, count in zip(["2017-12-04", "2017-12-11", "2017-12-18", "2017-12-25"], counts)
            ], columns=["planning_area", "week_start", "n_localities"])
            groups = pd.DataFrame({"planning_area": ["A", "B", "C"], "ura_region": ["Central", "East", "West"],
                                   "hdb_estate_type": ["Mature", "Non-mature", ""]})
            predictions = pd.DataFrame({"planning_area": ["A", "B", "C"], "target_week": ["2018-01-15"] * 3,
                                        "y_true": [1, 0, 1], "y_score": [.8, .6, .1],
                                        "ura_region": ["West"] * 3,
                                        "burden_group": ["Low"] * 3,
                                        "hdb_estate_type": ["Mature"] * 3})
            for name, frame in [("history.csv", history), ("groups.csv", groups), ("model.csv", predictions)]:
                frame.to_csv(path / name, index=False)
            common = ["model", "--area-week", str(path / "history.csv"), "--groups", str(path / "groups.csv"),
                      "--predictions", str(path / "model.csv"), "--history-start", "2017-12-04",
                      "--eval-start", "2018-01-15", "--eval-end", "2018-01-15", "--threshold", ".5",
                      "--min-history-weeks", "1", "--bootstrap", "0", "--out", str(path / "out")]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(a.main(common + ["--history-end", "2017-12-25"]), 0)
                # Cutoff after the first forecast issue date is rejected.
                self.assertEqual(a.main(common + ["--history-end", "2018-01-09"]), 2)
                # The provided outcome for A conflicts with the observed target-week count.
                extra = pd.DataFrame([["A", "2018-01-15", 0]], columns=history.columns)
                pd.concat([history, extra], ignore_index=True).to_csv(path / "history.csv", index=False)
                self.assertEqual(a.main(common + ["--history-end", "2017-12-25"]), 2)
            result = pd.read_csv(path / "out" / "group_metrics.csv")
            estates = result[result.stratum == "HDB estate classification"].set_index("group")
            self.assertEqual(set(estates.index), {"Mature", "Non-mature", "Unknown"})
            self.assertEqual(estates.loc["Mature", "tp"], 1)
            self.assertEqual(estates.loc["Non-mature", "fp"], 1)
            self.assertEqual(estates.loc["Unknown", "fn"], 1)
            regions = result[result.stratum == "URA region"]
            self.assertEqual(set(regions.group), {"Central", "East", "West"})


if __name__ == "__main__":
    unittest.main()
