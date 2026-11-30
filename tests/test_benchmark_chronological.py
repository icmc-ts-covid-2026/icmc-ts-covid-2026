"""Small fixtures verify temporal boundaries without launching a benchmark."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import torch

from scripts import benchmark_chronological as runner
from src.forecast.benchmark_engine import Engine, fit_arima, weekly_context
from src.forecast.benchmark_protocol import (
    BenchmarkData,
    MODELS,
    baseline,
    digest,
    metrics,
    prediction_frame,
    write_json,
)
from src.forecast.benchmark_report import ranked_latex, report


def fixture(count=1357):
    index = pd.date_range("2020-03-05", periods=count)
    active = 100 + np.arange(count) % 17
    return BenchmarkData(
        pd.DataFrame(
            dict(
                active_cases=active,
                total_cases=10000 + np.arange(count) * 10,
                total_recovered=10000 + np.arange(count) * 10 - active,
                total_deaths=0,
            ),
            index=index,
        )
    )


class FakeEngine:
    """Deterministic cheap model used only to exercise workflow gates."""

    def __init__(self, data):
        self.data = data
        self.parts = []

    def run(self, name, config, part, seed=42, epochs=None):
        self.parts.append(part)
        values = self.data.daily.active_cases.to_numpy()
        actual = np.stack(
            [values[i : i + 30] for i in self.data.positions(part)]
        )
        return (
            actual * (1 + config["context_days"] / 1000),
            dict(best_epoch=1),
            None,
        )


class ChronologicalTests(unittest.TestCase):
    def test_largest_fold_and_common_origins(self):
        data = fixture()
        self.assertEqual(data.train_end, 868)
        self.assertEqual(data.development_end, 1085)
        self.assertEqual(len(data.positions("train")), 779)
        self.assertEqual(len(data.positions("validation")), 188)
        self.assertEqual(len(data.positions("test")), 243)
        for context in (14, 30, 60):
            windows = data.windows("validation", context)
            self.assertEqual(windows["x"].shape, (188, context))
            self.assertEqual(windows["y"].shape, (188, 30))
            self.assertLess(data.positions("train")[-1] + 29, data.train_end)
        self.assertEqual(data.description()["test"]["start"], "2023-02-23")

    def test_future_does_not_change_first_input_or_scaler(self):
        before = fixture()
        after = fixture()
        after.daily.loc[after.daily.index[868] :, "active_cases"] *= 10
        for context in (14, 30, 60):
            a, b = (d.windows("validation", context) for d in (before, after))
            for key in ("x", "mean", "scale"):
                np.testing.assert_array_equal(a[key][0], b[key][0])
            self.assertFalse(np.array_equal(a["y"][0], b["y"][0]))

    def test_weekly_levels_and_missing_mask(self):
        weeks, metadata = weekly_context(np.repeat(100.0, 30), 30)
        self.assertEqual(len(weeks), 8)
        self.assertEqual(metadata["oldest_week_days"], 2)
        self.assertEqual(metadata["masked_weeks"], 3)
        self.assertTrue(np.isnan(weeks[:3]).all())
        np.testing.assert_array_equal(weeks[3:], 100)
        weeks, info = weekly_context(np.ones(868), 1024)
        self.assertEqual(info["missing_days"], 156)
        self.assertEqual(info["real_days"], 868)

    def test_learned_models_accept_variable_context(self):
        torch.set_num_threads(1)
        data = fixture(200)
        engine = Engine(data)
        for name in ("pytorch_mlp", "cyclenet", "sparsetsf"):
            for context in (14, 30, 60):
                config = baseline(name)
                config.update(
                    context_days=context,
                    max_epochs=1,
                    epochs=1,
                    hidden_sizes=[4],
                    batch_size=128,
                )
                pred, meta, model = engine.run(name, config, "validation")
                self.assertEqual(
                    pred.shape, (len(data.positions("validation")), 30)
                )
                self.assertTrue(np.isfinite(pred).all())
                self.assertEqual(meta["best_epoch"], 1)
                if name == "pytorch_mlp":
                    self.assertEqual(
                        model(torch.ones(1, context)).shape[1], context + 30
                    )
                if name == "sparsetsf":
                    self.assertEqual(meta["native_horizon"], 35)
                    self.assertEqual(meta["native_input"] % 7, 0)
        with self.assertRaisesRegex(ValueError, "epoch"):
            engine.run("pytorch_mlp", baseline("pytorch_mlp"), "test")

    def test_arima_retries_same_likelihood_only_after_nonconvergence(self):
        failed = MagicMock(mle_retvals={"converged": False})
        converged = MagicMock(mle_retvals={"converged": True})
        with patch("src.forecast.benchmark_engine.ARIMA") as model:
            model.return_value.fit.side_effect = [failed, converged]
            result, attempts = fit_arima(np.arange(14.0), [1, 1, 0])
        self.assertIs(result, converged)
        self.assertEqual([a["optimizer"] for a in attempts],
                         ["lbfgs", "bfgs"])
        model.assert_called_once()
        self.assertEqual(model.call_args.kwargs["order"], (1, 1, 0))
        self.assertEqual(model.return_value.fit.call_count, 2)
        for call in model.return_value.fit.call_args_list:
            self.assertEqual(call.kwargs["method_kwargs"]["maxiter"], 500)
        with patch("src.forecast.benchmark_engine.ARIMA") as model:
            model.return_value.fit.return_value = converged
            _, attempts = fit_arima(np.arange(14.0), [1, 1, 0])
        self.assertEqual(len(attempts), 1)

    def test_arima_rejects_all_nonconverged_attempts(self):
        with patch("src.forecast.benchmark_engine.ARIMA") as model:
            model.return_value.fit.return_value.mle_retvals = {
                "converged": False
            }
            with self.assertRaisesRegex(ValueError, "did not converge"):
                fit_arima(np.arange(14.0), [1, 1, 0])
        self.assertEqual(model.return_value.fit.call_count, 3)

    def test_local_sird_uses_selected_context(self):
        engine = Engine(fixture(200))
        for context in (14, 30, 60):

            def fake(past, **kwargs):
                self.assertEqual(kwargs["fit_days"], context)
                self.assertEqual(kwargs["horizon"], 30)
                return None, pd.DataFrame({"infected": np.ones(30)}), {}

            with patch(
                "src.forecast.models.sird.forecast_sird", side_effect=fake
            ):
                pred, _, _ = engine.run(
                    "sird", {"context_days": context}, "validation"
                )
            self.assertEqual(pred.shape[1], 30)

    def test_pretrained_context_never_fetches_extra_real_days(self):
        engine = Engine(fixture())
        sentinel = object()

        def fake(series, **kwargs):
            self.assertLessEqual(len(series), 1024)
            self.assertEqual(kwargs["fit_days"], len(series))
            return None, pd.DataFrame({"active_cases": np.ones(30)}), {}

        with patch.object(engine, "load_foundation", return_value=sentinel):
            with patch(
                "src.forecast.models.chronos2.forecast_chronos2",
                side_effect=fake,
            ):
                _, info, _ = engine.run(
                    "chronos2", {"context_days": 1024}, "validation"
                )
        self.assertEqual(info["calls"][0]["real_days"], 868)
        self.assertEqual(info["calls"][0]["missing_days"], 156)

    def test_search_guarantees_contexts_without_touching_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = FakeEngine(fixture(200))
            runner.tune_model(engine, root, "sklearn_mlp", 8)
            selection = json.loads(
                (root / "sklearn_mlp/selection.json").read_text()
            )
            self.assertEqual(selection["successful_trials"], 8)
            self.assertEqual(set(engine.parts), {"validation"})
            trials = pd.read_csv(root / "sklearn_mlp/trials.csv")
            complete = trials.loc[trials.state.eq("COMPLETE")]
            self.assertEqual(set(complete.params_context_days), {14, 30, 60})
            self.assertEqual(selection["selected"], "optimized")

    def test_test_requires_sealed_choices_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = FakeEngine(fixture(200))
            with self.assertRaisesRegex(ValueError, "freeze"):
                runner.evaluate(engine, root)
            self.assertEqual(engine.parts, [])
            protocol = {"fixture": True}
            write_json(root / "protocol.json", protocol)
            selections = {}
            for name in MODELS:
                (root / name).mkdir()
                selections[name] = {"selected": "baseline"}
                write_json(root / name / "selection.json", selections[name])
            write_json(
                root / "frozen.json",
                {
                    "sha256": digest(
                        dict(
                            protocol=protocol,
                            selections=selections,
                        )
                    )
                },
            )
            runner.validate_frozen(root)
            write_json(
                root / MODELS[0] / "selection.json", {"selected": "optimized"}
            )
            with self.assertRaisesRegex(ValueError, "hash"):
                runner.validate_frozen(root)

    def test_resume_rejects_protocol_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runner.ensure_manifest(root, {"trials": 20})
            runner.ensure_manifest(root, {"trials": 20})
            with self.assertRaisesRegex(ValueError, "differs"):
                runner.ensure_manifest(root, {"trials": 8})

    def test_finite_spaces_and_resumption_do_not_repeat_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = FakeEngine(fixture(200))
            for name, expected in [("sird", 3), ("chronos2", 5)]:
                runner.tune_model(engine, root, name, 20)
                path = root / name / "selection.json"
                selection = json.loads(path.read_text())
                self.assertEqual(selection["successful_trials"], expected)
                calls = len(engine.parts)
                runner.tune_model(engine, root, name, 20)
                self.assertEqual(len(engine.parts), calls)

    def test_simulated_data_are_appended_only_to_training(self):
        data = fixture(200)
        engine = Engine(data)
        for context in (14, 30, 60):
            config = baseline("pytorch_mlp_sim")
            config.update(
                context_days=context,
                max_epochs=1,
                hidden_sizes=[4],
                batch_size=128,
            )

            def fake_augmentation(x, y, **kwargs):
                self.assertEqual(len(x), len(data.positions("train")))
                self.assertEqual(x.shape[1], context)
                self.assertEqual(y.shape[1], 30)
                sx, sy = x[:2].copy(), y[:2].copy()
                augmented_x = np.concatenate([x, sx])
                augmented_y = np.concatenate([y, sy])
                targets = np.concatenate([augmented_x, augmented_y], axis=1)
                dataset = torch.utils.data.TensorDataset(
                    torch.tensor(augmented_x),
                    torch.tensor(targets),
                )
                return torch.utils.data.DataLoader(dataset), sx, sy

            with patch(
                "src.forecast.benchmark_engine.augment_notebook_windows",
                side_effect=fake_augmentation,
            ):
                predictions, meta, _ = engine.run(
                    "pytorch_mlp_sim",
                    config,
                    "validation",
                )
            self.assertEqual(meta["synthetic_windows"], 2)
            self.assertEqual(predictions.shape[1], 30)

    def test_test_refits_use_frozen_epochs_and_all_development_windows(self):
        engine = Engine(fixture(200))
        config = baseline("pytorch_mlp")
        config.update(hidden_sizes=[4], max_epochs=50)
        _, metadata, _ = engine.run(
            "pytorch_mlp",
            config,
            "test",
            epochs=2,
        )
        self.assertEqual(len(metadata["history"]), 2)
        self.assertEqual(metadata["best_epoch"], 2)
        self.assertEqual(
            metadata["training_windows"],
            len(engine.data.positions("development")),
        )
        self.assertNotIn("validation_mape", metadata["history"][0])

    def test_metrics_and_rankings_are_independent(self):
        score = metrics(np.array([0, 100]), np.array([1, 90]))
        self.assertAlmostEqual(score["mape_percent"], 55)
        rows = [
            dict(model=name, mae=mae, mape_percent=mape)
            for name, mae, mape in (
                ("sird", 1, 3),
                ("arima", 2, 1),
                ("chronos2", 3, 2),
            )
        ]
        latex = ranked_latex(rows)
        self.assertIn(
            r"SIRD & \textbf{\underline{1.00}} & \underline{3.00}", latex
        )
        self.assertNotIn("Method", latex)
        self.assertIn(
            r"ARIMA & \textbf{2.00} & \textbf{\underline{1.00}}", latex
        )

    def test_complete_report_with_fake_predictions(self):
        data = fixture(200)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for number, name in enumerate(MODELS):
                selection = dict(selected="baseline", candidates={})
                for label in ("baseline", "optimized"):
                    folder = root / name / "test" / label
                    folder.mkdir(parents=True)
                    selection["candidates"][label] = {"config": baseline(name)}
                    for seed in (
                        (42, 43, 44) if name in runner.STOCHASTIC else (42,)
                    ):
                        values = data.daily.active_cases.to_numpy()
                        pred = np.stack(
                            [
                                values[i : i + 30] * (1.01 + number / 100)
                                for i in data.positions("test")
                            ]
                        )
                        prediction_frame(data, "test", pred, seed).to_csv(
                            folder / f"{seed}_predictions.csv",
                            index=False,
                        )
                write_json(root / name / "selection.json", selection)
            # Plot rendering is tested with this fixture; no real model is run.
            report(data, root)
            self.assertEqual(len(pd.read_csv(root / "comparison.csv")), 12)
            self.assertTrue((root / "selected_forecasts_21x9.pdf").is_file())
            self.assertEqual(
                len(pd.read_csv(root / "paired_intervals.csv")), 24
            )


if __name__ == "__main__":
    unittest.main()
