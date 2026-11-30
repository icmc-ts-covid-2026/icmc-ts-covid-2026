import json
import unittest

import numpy as np
import pandas as pd
import torch

from src.forecast.models.cyclenet import CycleNet, forecast_cyclenet
from src.forecast.models.sparsetsf import SparseTSF, forecast_sparsetsf
from src.forecast.models.torch_common import forecast_frame


class NeuralModelTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2020-01-01", periods=70, name="date")
        values = 20 + np.arange(70) % 7 + 0.1 * np.arange(70)
        self.series = pd.Series(values, index=index, name="new_cases")

    def test_architecture_output_shapes(self):
        context = torch.randn(3, 14, 1)
        cycle_index = torch.tensor([0, 1, 2])
        cycle = CycleNet(14, 7, period=7)
        sparse = SparseTSF(14, 7, period=7)
        self.assertEqual(cycle(context, cycle_index).shape, (3, 7, 1))
        self.assertEqual(sparse(context).shape, (3, 7, 1))

    def test_forecast_adapters(self):
        for forecast in (forecast_cyclenet, forecast_sparsetsf):
            with self.subTest(model=forecast.__name__):
                observed, result, metadata = forecast(
                    self.series, fit_days=14, horizon=7, epochs=2,
                    batch_size=8, device="cpu", seed=42,
                )
                self.assertEqual(observed.shape, (14, 1))
                self.assertEqual(result.shape, (7, 1))
                self.assertEqual(result.index[0],
                                 self.series.index[-1] + pd.Timedelta(days=1))
                self.assertTrue(np.isfinite(result.to_numpy()).all())
                self.assertTrue((result.to_numpy() >= 0).all())
                self.assertEqual(len(metadata["train_loss"]), 2)
                self.assertEqual(metadata["training_windows"], 50)
                json.dumps(metadata)

    def test_reproducible_cyclenet(self):
        options = dict(fit_days=14, horizon=7, epochs=1, batch_size=8,
                       device="cpu", seed=42)
        first = forecast_cyclenet(self.series, **options)[1]
        second = forecast_cyclenet(self.series, **options)[1]
        pd.testing.assert_frame_equal(first, second)

    def test_sparsetsf_requires_complete_periods(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            SparseTSF(15, 7, period=7)
        with self.assertRaisesRegex(ValueError, "divisible"):
            forecast_sparsetsf(self.series, fit_days=14, horizon=8,
                               device="cpu")

    def test_daily_series_validation(self):
        gapped = self.series.drop(self.series.index[5])
        with self.assertRaisesRegex(ValueError, "consecutive daily"):
            forecast_cyclenet(gapped, fit_days=14, horizon=7, device="cpu")
        with self.assertRaisesRegex(ValueError, "empty"):
            forecast_cyclenet(self.series.iloc[:0], device="cpu")
        with self.assertRaisesRegex(ValueError, "at least 21"):
            forecast_sparsetsf(self.series.iloc[:20], fit_days=14,
                               horizon=7, device="cpu")

    def test_invalid_mlp_width(self):
        for model in (CycleNet, SparseTSF):
            with self.subTest(model=model.__name__):
                with self.assertRaisesRegex(ValueError, "hidden_size"):
                    model(14, 7, model_type="mlp", hidden_size=0)

    def test_inverse_transform_must_be_finite(self):
        with self.assertRaisesRegex(RuntimeError, "not finite"):
            forecast_frame(self.series, np.array([np.inf]), "new_cases")


if __name__ == "__main__":
    unittest.main()
