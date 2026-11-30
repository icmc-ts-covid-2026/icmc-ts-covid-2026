import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from src.forecast.models.chronos2 import forecast_chronos2


class FakeChronos2Pipeline:
    model = SimpleNamespace(
        device="cpu",
        config=SimpleNamespace(
            _name_or_path="test/chronos-2", _commit_hash="abc123",
        ),
    )

    def predict_quantiles(self, inputs, *, prediction_length,
                          quantile_levels, context_length):
        context = inputs[0]
        assert context.shape == (context_length,)
        base = np.arange(1, prediction_length + 1) + context[-1]
        mean = torch.tensor(base + 100, dtype=torch.float32)[None, :]
        offsets = np.asarray(quantile_levels) - 0.5
        quantiles = base[:, None] + offsets[None, :]
        quantiles = torch.tensor(quantiles, dtype=torch.float32)[None, :, :]
        return [quantiles], [mean]


class Chronos2Tests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2020-01-01", periods=42, name="date")
        self.series = pd.Series(np.arange(42), index=index,
                                name="new_cases")

    def test_zero_shot_adapter_and_quantiles(self):
        pipeline = FakeChronos2Pipeline()
        observed, forecast, metadata = forecast_chronos2(
            self.series, fit_days=28, horizon=7, pipeline=pipeline,
            quantile_levels=(0.1, 0.5, 0.9), model_id="test/chronos-2",
        )
        self.assertEqual(observed.shape, (28, 1))
        self.assertEqual(list(forecast.columns),
                         ["new_cases", "q0.1", "q0.5", "q0.9"])
        self.assertEqual(forecast.shape, (7, 4))
        np.testing.assert_allclose(forecast["new_cases"],
                                   np.arange(42, 49))
        self.assertEqual(forecast.index[0],
                         self.series.index[-1] + pd.Timedelta(days=1))
        self.assertTrue(metadata["zero_shot"])
        self.assertTrue(metadata["pipeline_reused"])
        self.assertEqual(metadata["model_id"], "test/chronos-2")
        self.assertEqual(metadata["revision"], "abc123")
        self.assertIsNotNone(metadata["chronos_forecasting_version"])

    def test_quantiles_must_include_median(self):
        with self.assertRaisesRegex(ValueError, "include 0.5"):
            forecast_chronos2(
                self.series, fit_days=28, horizon=7,
                pipeline=FakeChronos2Pipeline(), quantile_levels=(0.1, 0.9),
            )


if __name__ == "__main__":
    unittest.main()
