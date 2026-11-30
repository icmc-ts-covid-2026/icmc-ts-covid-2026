import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src.controls import app


class ModelCLITests(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2020-01-01", periods=70, name="date")
        self.daily = pd.DataFrame({
            "new_cases": np.arange(70),
            "active_cases": np.arange(70),
        }, index=index)
        Path("output").mkdir(exist_ok=True)

    def _run(self, args, model, forecast):
        observed = self.daily[["new_cases"]].tail(14)
        model.return_value = (observed, forecast, {"test": True})
        with tempfile.TemporaryDirectory(dir="output") as output:
            with (patch.object(app, "process_cases",
                               return_value=self.daily),
                  patch.dict(app.MODELS, {args.model: model}),
                  patch.object(app, "make_output_dir",
                               return_value=Path(output)),
                  patch.object(app, "save_series_plot") as plot):
                app.run(args)
        return model, plot

    def test_cyclenet_defaults_and_options(self):
        args = app.build_parser().parse_args([
            "forecast", "--model", "cyclenet", "--city", "4106902",
            "--epochs", "2", "--learning-rate", "0.005",
            "--device", "mps",
        ])
        dates = pd.date_range(self.daily.index[-1] + pd.Timedelta(days=1),
                              periods=14, name="date")
        forecast = pd.DataFrame({"new_cases": np.zeros(14)}, index=dates)
        model, _ = self._run(args, Mock(), forecast)
        options = model.call_args.kwargs
        self.assertEqual(options["fit_days"], 56)
        self.assertEqual(options["period"], 7)
        self.assertEqual(options["epochs"], 2)
        self.assertEqual(options["learning_rate"], 0.005)
        self.assertEqual(options["device"], "mps")
        self.assertTrue(options["log_transform"])

    def test_chronos_options_and_point_plot(self):
        args = app.build_parser().parse_args([
            "forecast", "--model", "chronos2", "--city", "4106902",
            "--local-files-only", "--device", "cpu",
        ])
        dates = pd.date_range(self.daily.index[-1] + pd.Timedelta(days=1),
                              periods=14, name="date")
        forecast = pd.DataFrame({
            "new_cases": np.zeros(14), "q0.1": np.zeros(14),
            "q0.9": np.ones(14),
        }, index=dates)
        model, plot = self._run(args, Mock(), forecast)
        options = model.call_args.kwargs
        self.assertEqual(options["fit_days"], 512)
        self.assertEqual(options["model_id"], "amazon/chronos-2")
        self.assertTrue(options["local_files_only"])
        self.assertNotIn("epochs", options)
        plotted = plot.call_args_list[-1].kwargs["forecast"]
        self.assertEqual(list(plotted.columns), ["new_cases"])


if __name__ == "__main__":
    unittest.main()
