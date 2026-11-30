import unittest

import numpy as np
import optuna
import pandas as pd

from scripts.tune_models import (
    OriginDataset, TuningDataset, evaluate_configuration, make_inner_origins,
    run_study, suggest_parameters,
)


class TuningTests(unittest.TestCase):
    def test_inner_targets_end_before_embargo(self):
        first_outer = pd.Timestamp("2023-10-24")
        origins = make_inner_origins(first_outer, count=2, horizon=14,
                                     stride=7, gap_days=7)
        self.assertEqual(origins[-1], pd.Timestamp("2023-10-03"))
        self.assertEqual(origins[-1] + pd.Timedelta(days=14),
                         first_outer - pd.Timedelta(days=7))

    def test_conditional_neural_parameters(self):
        study = optuna.create_study()
        trial = study.ask()
        params = suggest_parameters(trial, "cyclenet", max_epochs=50)
        self.assertIn("use_revin", params)
        self.assertEqual("hidden_size" in params,
                         params["model_type"] == "mlp")
        self.assertLessEqual(params["epochs"], 50)

    def test_multi_seed_aggregation(self):
        index = pd.date_range("2020-01-01", periods=80, name="date")
        history = pd.DataFrame({"new_cases": 10 + np.arange(80) % 7},
                               index=index)
        origin = index[-15]
        outcomes = history.loc[index[-14:], "new_cases"]
        dataset = OriginDataset(origin, history.loc[:origin], outcomes)
        config = {
            "context_days": 28, "model_type": "linear",
            "log_transform": True, "use_revin": True,
            "learning_rate": 0.01, "batch_size": 16, "epochs": 10,
        }
        predictions, summary = evaluate_configuration(
            "cyclenet", config, (dataset,), device="cpu", seeds=(1, 2),
        )
        self.assertEqual(summary["calls"], 2)
        self.assertEqual(len(predictions), 28)
        self.assertEqual(set(predictions["seed"]), {1, 2})

    def test_city_sird_requires_population(self):
        dataset = TuningDataset(
            actuals=pd.DataFrame(), inner=(), outer=(), cases_sha256="x",
            config={"city": "4106902", "horizon": 14},
        )
        with self.assertRaisesRegex(ValueError, "explicit population"):
            run_study("sird", dataset)

    def test_sparsetsf_horizon_validated_before_study(self):
        dataset = TuningDataset(
            actuals=pd.DataFrame(), inner=(), outer=(), cases_sha256="x",
            config={"city": None, "horizon": 15},
        )
        with self.assertRaisesRegex(ValueError, "divisible by seven"):
            run_study("sparsetsf", dataset)


if __name__ == "__main__":
    unittest.main()
