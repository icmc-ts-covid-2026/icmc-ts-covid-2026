import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.forecast.models.mantis2 import disaggregate_weekly, forecast_mantis2
from src.forecast.models.timesfm3 import forecast_timesfm3
from src.forecast.models.tirex2 import forecast_tirex2


class FakeTiRex:
    _covid_parana_provenance = {"device": "cpu", "model_id": "fake/tirex"}

    def forecast(self, timeseries, *, prediction_length, output_type):
        assert len(timeseries) == 1
        values = np.arange(1, 10, dtype=float)[:, None]
        values = np.repeat(values, prediction_length, axis=1)
        return [values[None, :, :]]


class FakeTimesFM:
    _covid_parana_provenance = {
        "device": "cpu", "model_id": "fake/timesfm",
        "quantiles": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    }

    def predict_batch(self, contexts, **kwargs):
        horizon = kwargs["horizon"]
        values = np.arange(1, 10, dtype=float)[None, :]
        yield SimpleNamespace(quantiles=np.repeat(values, horizon, axis=0))


class FakeMantis:
    quantiles = (0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35,
                 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95,
                 0.975, 0.99)
    _covid_parana_provenance = {"device": "cpu"}

    def predict(self, weekly):
        assert weekly.ndim == 1 and len(weekly) >= 8
        return np.full((1, len(self.quantiles), 16), 70.0)


class FoundationModelTests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2020-01-01", periods=128, name="date")
        self.series = pd.Series(np.ones(128), index=index, name="new_cases")

    def test_tirex_adapter(self):
        _, forecast, metadata = forecast_tirex2(
            self.series, fit_days=28, horizon=14, model=FakeTiRex(),
        )
        self.assertEqual(forecast.shape, (14, 10))
        self.assertTrue((forecast["new_cases"] == 5).all())
        self.assertTrue(metadata["zero_shot"])

    def test_timesfm_adapter_uses_median(self):
        _, forecast, _ = forecast_timesfm3(
            self.series, fit_days=28, horizon=14, model=FakeTimesFM(),
        )
        self.assertEqual(forecast.shape, (14, 10))
        self.assertTrue((forecast["new_cases"] == 5).all())

    def test_mantis_daily_adaptation_conserves_weekly_totals(self):
        _, forecast, metadata = forecast_mantis2(
            self.series, fit_days=56, horizon=14, model=FakeMantis(),
        )
        self.assertEqual(forecast.shape, (14, 22))
        self.assertTrue((forecast["new_cases"] == 10).all())
        np.testing.assert_allclose(forecast["new_cases"].to_numpy().reshape(2, 7).sum(1),
                                   [70, 70])
        self.assertIn("approximate marginals", metadata["daily_adaptation"])

    def test_disaggregation_example(self):
        dates = pd.date_range("2024-01-01", periods=14)
        daily = disaggregate_weekly(np.array([[70.0], [140.0]]), dates,
                                    np.repeat(1 / 7, 7))
        np.testing.assert_allclose(daily[:, 0], [10] * 7 + [20] * 7)


if __name__ == "__main__":
    unittest.main()
