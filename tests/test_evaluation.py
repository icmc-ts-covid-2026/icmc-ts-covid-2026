import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate_models import (
    EvaluationResults, _paired_predictions, add_probabilistic_scores,
    calculate_metrics, load_evaluation, make_origins, save_evaluation,
    sird_incidence,
)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2020-01-01", periods=60, name="date")

    def test_origins_have_complete_future_paths(self):
        origins = make_origins(self.index, horizon=14, count=3, stride=7)
        self.assertEqual(origins[-1], self.index[-1] - pd.Timedelta(days=14))
        self.assertEqual(origins[1] - origins[0], pd.Timedelta(days=7))
        self.assertEqual(len(origins), 3)
        matured = make_origins(self.index, horizon=14, count=1,
                               outcome_maturity_days=14)
        self.assertEqual(matured[0], self.index[-1] - pd.Timedelta(days=28))

    def test_sird_susceptible_decline_is_incidence(self):
        index = pd.date_range("2020-01-01", periods=3, name="date")
        observed = pd.DataFrame({"susceptible": [100.0]}, index=index[:1])
        forecast = pd.DataFrame({"susceptible": [90.0, 75.0]}, index=index[1:])
        np.testing.assert_allclose(sird_incidence(observed, forecast),
                                   [10.0, 15.0])

    def test_probabilistic_scores_and_point_metrics(self):
        origin = self.index[10]
        rows = []
        for model in ("seasonal_naive", "chronos2"):
            row = {"origin": origin, "model": model, "date": self.index[11],
                   "horizon": 1, "actual": 10.0, "prediction": 9.0}
            if model == "chronos2":
                row.update({f"q{level:g}": 10.0 for level in
                            (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95,
                             0.975)})
            rows.append(row)
        predictions = add_probabilistic_scores(pd.DataFrame(rows))
        chronos = predictions[predictions["model"] == "chronos2"].iloc[0]
        self.assertEqual(chronos["wis"], 0.0)
        self.assertEqual(chronos["coverage_95"], 1.0)
        self.assertTrue(np.isnan(
            predictions.loc[predictions["model"] == "seasonal_naive",
                            "wis"].iloc[0]
        ))
        runs = self._runs(origin)
        overall, by_horizon, by_origin = calculate_metrics(predictions, runs)
        self.assertEqual(overall.loc[overall["model"] == "seasonal_naive",
                                     "relative_mae"].iloc[0], 1.0)
        self.assertEqual(by_horizon["origins"].unique().tolist(), [1])
        self.assertEqual(by_origin["origins"].unique().tolist(), [1])

    def test_scores_use_only_common_origin_lead_pairs(self):
        first = self.index[10]
        second = self.index[11]
        predictions = pd.DataFrame([
            {"origin": first, "model": "a", "horizon": 1},
            {"origin": second, "model": "a", "horizon": 1},
            {"origin": second, "model": "b", "horizon": 1},
        ])
        paired = _paired_predictions(predictions)
        self.assertEqual(paired["origin"].unique().tolist(), [second])
        self.assertEqual(len(paired), 2)

    def test_save_and_load_roundtrip(self):
        origin = self.index[10]
        predictions = add_probabilistic_scores(pd.DataFrame([{
            "origin": origin, "model": "seasonal_naive",
            "date": self.index[11], "horizon": 1, "actual": 10.0,
            "prediction": 9.0,
        }]))
        runs = self._runs(origin).iloc[:1]
        metrics, by_horizon, by_origin = calculate_metrics(predictions, runs)
        actuals = pd.DataFrame({"new_cases": np.arange(60)}, index=self.index)
        history = pd.DataFrame(columns=["origin", "model", "epoch", "loss"])
        histories = pd.DataFrame({
            "origin": [origin], "date": [self.index[10]], "new_cases": [1.0],
        })
        with tempfile.TemporaryDirectory(dir="output") as output:
            expected = EvaluationResults(
                output_dir=Path(output), config={"test": True},
                actuals=actuals, histories=histories,
                predictions=predictions, metrics=metrics,
                by_horizon=by_horizon, by_origin=by_origin, runs=runs,
                history=history,
            )
            save_evaluation(expected)
            loaded = load_evaluation(output)
        self.assertEqual(loaded.config, {"test": True})
        pd.testing.assert_frame_equal(loaded.predictions, predictions)
        pd.testing.assert_frame_equal(loaded.actuals, actuals,
                                      check_freq=False)

    @staticmethod
    def _runs(origin):
        rows = []
        for model in ("seasonal_naive", "chronos2"):
            rows.append({
                "origin": origin, "model": model, "status": "success",
                "runtime_seconds": 1.0, "training_seconds": 0.2,
                "inference_seconds": 0.7, "adapter_seconds": 0.1,
            })
        return pd.DataFrame(rows)


if __name__ == "__main__":
    unittest.main()
