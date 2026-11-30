import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from scripts import compare_notebook as comparison
from src.forecast.models.notebook_training import (
    ForecastMLP,
    ReconstructionForecastLoss,
    train_model,
)


def fixture():
    dates = pd.date_range("2020-03-05", periods=1357, name="date")
    values = 100 + np.arange(1357) % 17
    daily = pd.DataFrame(
        dict(
            active_cases=values,
            new_cases=10,
            total_cases=10000 + np.arange(1357) * 10,
            total_recovered=9900 + np.arange(1357) * 10 - values + 100,
            total_deaths=0,
        ),
        index=dates,
    )
    with patch(
        "src.data.processing.notebook_protocol.process_cases",
        return_value=daily,
    ):
        return comparison.build_data(Path("fixture.zip"))


class NotebookComparisonTests(unittest.TestCase):
    def test_sklearn_heads_with_installed_constructor_api(self):
        data = fixture()
        configs = {}
        for name in ("sklearn_mlp", "sklearn_mlp_reconstruction"):
            config = dict(
                context_days=30,
                hidden_sizes=[4],
                reconstruct_input=name.endswith("reconstruction"),
            )
            configs[name] = {"baseline": config, "optimized": config.copy()}
        predictions = comparison.sklearn_configurations(data, configs)
        for name in configs:
            self.assertEqual(predictions[name, "baseline"].shape, (80, 30))
            np.testing.assert_array_equal(
                predictions[name, "baseline"], predictions[name, "optimized"]
            )

    def test_exact_notebook_fold_and_input_scaling(self):
        data = fixture()
        w = data["janelas"]
        self.assertEqual(
            [len(w[f"X_{p}"]) for p in ("treino", "validacao", "teste")],
            [287, 58, 80],
        )
        self.assertEqual(data["test_dates"][0], pd.Timestamp("2021-05-12"))
        self.assertEqual(
            data["test_dates"][-1] + pd.Timedelta(days=29),
            pd.Timestamp("2021-08-28"),
        )
        np.testing.assert_allclose(w["X_teste"].mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(w["X_teste"].std(axis=1), 1, atol=1e-12)
        np.testing.assert_allclose(
            data["raw"]["teste"][1][0],
            data["dados"].active_cases.loc["2021-05-12":"2021-06-10"],
        )

    def test_padding_preserves_only_available_past(self):
        s = pd.Series(
            np.arange(433) + 1, index=pd.date_range("2020-03-05", periods=433)
        )
        padded, info = comparison.padded_series(s, 1024)
        self.assertEqual(len(padded), 1024)
        self.assertEqual(info["left_padding"], 591)
        self.assertEqual(padded.index[-1], s.index[-1])
        np.testing.assert_array_equal(padded.iloc[-433:], s)
        self.assertTrue(padded.iloc[:591].eq(s.iloc[0]).all())
        padded, info = comparison.padded_series(s.tail(30), 30, 56)
        self.assertEqual(info["left_padding"], 26)
        self.assertEqual(len(padded), 56)

    def test_overrides_and_reconstruction_head(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name, config in [
                ("sird", {"fit_days": 112}),
                ("chronos2", {"context_days": 512}),
                ("timesfm3", {"context_days": 1024}),
                (
                    "sklearn_mlp",
                    {"context_days": 30, "hidden_sizes": [64] * 3},
                ),
            ]:
                (root / name).mkdir()
                (root / name / "optimized_parameters.json").write_text(
                    json.dumps(config)
                )
            original, effective = comparison.settings(
                "sird", "optimized", root
            )
            self.assertEqual(original["fit_days"], 112)
            self.assertEqual(effective["fit_days"], 30)
            for name, length in [("chronos2", 512), ("timesfm3", 1024)]:
                self.assertEqual(
                    comparison.settings(name, "optimized", root)[1][
                        "context_days"
                    ],
                    length,
                )
            baseline = comparison.settings(
                "sklearn_mlp_reconstruction", "baseline", root
            )[1]
            optimized = comparison.settings(
                "sklearn_mlp_reconstruction", "optimized", root
            )[1]
            self.assertEqual(baseline, optimized)
            self.assertTrue(baseline["reconstruct_input"])

    def test_torch_matches_direct_notebook_training(self):
        data = fixture()
        comparison.seed42()
        _, training, validation = comparison.make_loaders(data)
        state = torch.get_rng_state().clone()
        config = dict(
            hidden_sizes=[8],
            dropout=0.1,
            learning_rate=0.001,
            weight_decay=0.0001,
            reconstruction_weight=10,
            max_epochs=1,
            patience=2,
        )
        pred, _, _ = comparison.fit_torch(
            data, config, training, validation, state
        )
        torch.set_rng_state(state)
        model = ForecastMLP(30, 60, (8,), 0.1)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.001, weight_decay=0.0001
        )
        model, _, _ = train_model(
            model,
            training,
            validation,
            optimizer,
            ReconstructionForecastLoss(30, 10, 1),
            torch.device("cpu"),
            max_epochs=1,
            patience=2,
            max_grad_norm=1,
            log_every=100,
        )
        model.eval()
        with torch.no_grad():
            reference = model(
                torch.tensor(data["janelas"]["X_teste"], dtype=torch.float32)
            ).numpy()[:, -30:]
        reference = comparison.undo_scaling(
            reference, data["janelas"]["normalizadores_teste"]
        )
        np.testing.assert_allclose(pred, reference, rtol=1e-6, atol=1e-6)

    def test_foundation_never_sees_future_and_keeps_512_inputs(self):
        data = fixture()
        calls = []

        def forecast(series, **kwargs):
            start = data["test_dates"][len(calls)]
            self.assertEqual(series.index[-1], start - pd.Timedelta(days=1))
            self.assertEqual(len(series), 512)
            calls.append(series)
            dates = pd.date_range(start, periods=30)
            return series, pd.DataFrame({"active_cases": 100}, index=dates), {}

        with (
            patch(
                "src.forecast.models.chronos2.load_chronos2_pipeline",
                return_value=object(),
            ),
            patch(
                "src.forecast.models.chronos2.forecast_chronos2",
                side_effect=forecast,
            ),
        ):
            pred, meta = comparison.point_predictions(
                "chronos2", data, {"context_days": 512}
            )
        self.assertEqual(pred.shape, (80, 30))
        self.assertEqual(meta[0]["real_observations"], 433)
        self.assertEqual(meta[0]["left_padding"], 79)

    def test_no_optuna_calls_and_all_twelve_rows(self):
        import optuna

        data = fixture()
        truth = data["raw"]["teste"][1]
        predictions = {
            (m, k): truth.copy()
            for m in (
                "sklearn_mlp",
                "sklearn_mlp_reconstruction",
                "pytorch_mlp",
                "pytorch_mlp_sim",
            )
            for k in ("baseline", "optimized")
        }

        def config(model, kind, source):
            return {}, {"context_days": 30}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = root / "fixture.zip"
            cases.write_bytes(b"fixture")
            output = root / "result"
            with (
                patch.object(comparison, "build_data", return_value=data),
                patch.object(comparison, "settings", side_effect=config),
                patch.object(
                    comparison,
                    "sklearn_configurations",
                    return_value=predictions.copy(),
                ),
                patch.object(
                    comparison,
                    "torch_configurations",
                    return_value=predictions.copy(),
                ),
                patch.object(
                    comparison,
                    "point_predictions",
                    return_value=(truth.copy(), []),
                ) as points,
                patch.object(
                    comparison,
                    "fit_cycle_sparse",
                    return_value=(truth.copy(), torch.nn.Linear(1, 1), {}),
                ),
                patch.object(comparison, "plots"),
                patch.object(torch, "set_num_threads"),
                patch.object(torch, "set_num_interop_threads"),
                patch.object(
                    optuna,
                    "create_study",
                    side_effect=AssertionError("No search allowed"),
                ),
                patch.object(
                    optuna.study.Study,
                    "optimize",
                    side_effect=AssertionError("No search allowed"),
                ),
            ):
                self.assertEqual(
                    comparison.main(
                        ["--cases", str(cases), "--output", str(output)]
                    ),
                    0,
                )
            frame = pd.read_csv(output / "comparison.csv")
            self.assertEqual(frame.shape, (12, 6))
            self.assertTrue(frame["AVG Change (pp)"].eq(0).all())
            self.assertEqual(points.call_count, 6)  # one per identical pair
            text = (output / "comparison.tex").read_text()
            self.assertEqual(text.count("multicolumn{2}"), 2)


if __name__ == "__main__":
    unittest.main()
