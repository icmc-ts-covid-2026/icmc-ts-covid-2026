import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts.compare_30day import (
    MODELS, baseline_config, candidate_configs, read_winners, run_model,
    save_report, score, validate_pairs,
)
from scripts.tune_models import (
    OriginDataset, TuningDataset, evaluate_configuration, forecast_with_config,
    make_inner_origins,
)
from src.forecast.models.notebook_models import (
    forecast_notebook, normalized_windows, split_windows,
)


class ComparisonTests(unittest.TestCase):
    def test_mape_zero_policy_and_percentage_points(self):
        frame = pd.DataFrame(dict(actual=[0, 10, 20], prediction=[3, 8, 30]))
        metrics = score(frame)
        self.assertAlmostEqual(metrics['mae'], 5)
        self.assertAlmostEqual(metrics['mape'], 35)
        self.assertEqual(metrics['mape_excluded_zeros'], 1)
        with self.assertRaises(ValueError):
            score(frame.iloc[:1])

    def test_all_contexts_and_warm_starts(self):
        winners = read_winners(Path('reports/optuna/summary.csv'))
        for model in MODELS:
            pool = candidate_configs(model, winners.get(model))
            self.assertGreaterEqual(len(pool), 5)
            self.assertIn(baseline_config(model), pool)
            self.assertEqual(len(pool), len({json.dumps(c, sort_keys=True)
                                             for c in pool}))
            for config in pool:
                self.assertGreaterEqual(config.get('context_days',
                                                   config.get('fit_days')), 30)
            if model in winners:
                for key, value in winners[model].items():
                    self.assertEqual(pool[0][key], value)

    def test_scaling_uses_only_input_and_split_separates_targets(self):
        values = np.arange(300, dtype=float)
        x, _ = normalized_windows(values, 30, 30)
        changed = values.copy()
        changed[30:60] += 10000
        cx, _ = normalized_windows(changed, 30, 30)
        np.testing.assert_array_equal(x[0], cx[0])
        (tx, ty), (vx, vy) = split_windows(values, 30, 30)
        boundary = 240
        self.assertEqual(len(tx), boundary - 60 + 1)
        self.assertEqual(len(vx), 300 - boundary - 30 + 1)
        # Training's final target ends at 239; validation's first starts at 240.
        self.assertEqual(ty.shape[1], 30)
        self.assertEqual(vy.shape[1], 30)
        constant, targets = normalized_windows(np.ones(80), 30, 30)
        self.assertTrue(np.isfinite(constant).all())
        self.assertTrue(np.isfinite(targets).all())

    def test_active_sird_scores_infected_not_incidence(self):
        dates = pd.date_range('2023-01-01', periods=100, name='date')
        history = pd.DataFrame({'active_cases': 20}, index=dates)
        future = pd.date_range(dates[-1] + pd.Timedelta(days=1),
                               periods=30, name='date')
        compartments = pd.DataFrame(dict(infected=np.arange(30) + 10,
                                         susceptible=100), index=future)
        with patch('scripts.tune_models.forecast_sird', return_value=(
            history, compartments, {},
        )):
            forecast, _ = forecast_with_config(
                'sird', {'fit_days': 30}, history, horizon=30,
                population=1000, device='cpu', seed=1, target='active_cases',
            )
        np.testing.assert_array_equal(forecast.active_cases, np.arange(30) + 10)

    def test_weekly_models_trim_to_exactly_30(self):
        dates = pd.date_range('2023-01-01', periods=120, name='date')
        history = pd.DataFrame({'active_cases': 10}, index=dates)

        def fake(data, **options):
            self.assertEqual(options['horizon'], 35)
            future = pd.date_range(dates[-1] + pd.Timedelta(days=1),
                                   periods=35, name='date')
            return data, pd.DataFrame({'active_cases': 10}, index=future), {}

        for model in ('sparsetsf', 'mantis2'):
            with patch(f'scripts.tune_models.forecast_{model}', side_effect=fake):
                forecast, metadata = forecast_with_config(
                    model, baseline_config(model), history, horizon=30,
                    population=1000, device='cpu', seed=1,
                    target='active_cases', round_weekly=True,
                )
            self.assertEqual(len(forecast), 30)
            self.assertEqual(metadata['internal_horizon'], 35)

    def test_30day_embargo(self):
        first = pd.Timestamp('2023-09-03')
        inner = make_inner_origins(first, horizon=30, gap_days=7)
        self.assertEqual(inner[-1] + pd.Timedelta(days=30),
                         first - pd.Timedelta(days=7))

    def test_evaluator_target_selection_preserves_old_default(self):
        from scripts.evaluate_models import _run_one
        dates = pd.date_range('2023-01-01', periods=100, name='date')
        history = pd.DataFrame({'active_cases': 20, 'new_cases': 3}, index=dates)
        options = dict(horizon=30, context_days=56, chronos_context=512,
                       period=7, epochs=30, batch_size=64, learning_rates={},
                       seed=1, device='cpu', population=1000, pipeline={})
        old, _ = _run_one('persistence', history, **options)
        active, _ = _run_one('persistence', history, target='active_cases',
                             **options)
        self.assertTrue(old['new_cases'].eq(3).all())
        self.assertTrue(active['active_cases'].eq(20).all())

    def test_new_adapters_smoke_and_synthetic_training_only(self):
        dates = pd.date_range('2020-01-01', periods=180, name='date')
        history = pd.DataFrame({'active_cases': 20 + np.arange(180) % 7},
                               index=dates)
        for model in ('arima', 'sklearn_mlp', 'pytorch_mlp', 'pytorch_mlp_sim'):
            config = dict(baseline_config(model), max_epochs=1,
                          simulation_curves=10, hidden_sizes=[8])
            _, forecast, metadata = forecast_notebook(model, history, config)
            self.assertEqual(len(forecast), 30)
            self.assertTrue(np.isfinite(forecast.to_numpy()).all())
            if model == 'pytorch_mlp_sim':
                self.assertGreater(metadata['synthetic_windows'], 0)
                self.assertEqual(metadata['real_windows'], 144 - 60 + 1)

    def test_arima_can_fit_exactly_one_30day_input_window(self):
        dates = pd.date_range('2023-01-01', periods=30, name='date')
        history = pd.DataFrame({'active_cases': 20 + np.arange(30) % 7},
                               index=dates)
        _, forecast, _ = forecast_notebook('arima', history,
                                          baseline_config('arima'))
        self.assertEqual(len(forecast), 30)
        self.assertEqual(forecast.index[0], dates[-1] + pd.Timedelta(days=1))

    def test_five_successes_and_resume_without_reusing_old_scores(self):
        dates = pd.date_range('2023-01-01', periods=120, name='date')
        history = pd.DataFrame({'active_cases': 10}, index=dates)
        origin = dates[-31]
        one = OriginDataset(origin, history.loc[:origin],
                            history.loc[dates[-30:], 'active_cases'])
        dataset = TuningDataset(history, (one,), (one,), 'abc',
                                {'target': 'active_cases', 'horizon': 30})
        args = SimpleNamespace(seeds=[2024, 2025], threads=1, device='cpu',
                               local_files_only=True, total_trials=5,
                               target='active_cases')
        calls = []

        def fake(model, config, origins, **options):
            calls.append(config['fit_days'])
            frame = pd.DataFrame(dict(
                origin=[str(origin)] * 30, date=dates[-30:].astype(str),
                horizon=np.arange(1, 31), seed=2024, actual=10.0,
                prediction=float(config['fit_days']),
            ))
            return frame, score(frame)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch('scripts.compare_30day.evaluate_configuration', fake), \
                    patch('scripts.compare_30day.save_plot'):
                run_model('sird', dataset, args, output,
                          {'sird': {'fit_days': 42}})
                first_calls = len(calls)
                run_model('sird', dataset, args, output,
                          {'sird': {'fit_days': 42}})
            best = json.loads((output / 'sird/best_trial.json').read_text())
            self.assertEqual(best['successful_trials'], 5)
            self.assertEqual(len(calls) - first_calls, 2)  # preflight + outer
            self.assertEqual(calls[:3], [30, 30, 42])
            frame = save_report(output)
            self.assertEqual(frame.iloc[0]['AVG Change (pp)'], 0)

    def test_pairs_reject_misaligned_evaluation(self):
        frame = pd.DataFrame(dict(origin=['a'] * 30, date=np.arange(30),
                                   horizon=np.arange(1, 31), seed=2024,
                                   actual=10.0))
        validate_pairs(frame, frame)
        with self.assertRaises(AssertionError):
            validate_pairs(frame, frame.iloc[:-1])

    def test_chronos_resolves_pinned_snapshot_before_adapter_probe(self):
        import sys
        from src.forecast.models.chronos2 import load_chronos2_pipeline
        fake = SimpleNamespace()
        pipeline_type = SimpleNamespace(from_pretrained=lambda *a, **kw: fake)
        with patch.dict(sys.modules, {'chronos': SimpleNamespace(
            Chronos2Pipeline=pipeline_type,
        )}), patch('huggingface_hub.snapshot_download',
                  return_value='local/snapshot') as download:
            actual = load_chronos2_pipeline(
                device='cpu', revision='a' * 40, local_files_only=True,
            )
        self.assertIs(actual, fake)
        self.assertEqual(download.call_args.kwargs['revision'], 'a' * 40)
        self.assertTrue(download.call_args.kwargs['local_files_only'])


if __name__ == '__main__':
    unittest.main()
