"""Independently recompute metrics and audit saved benchmark predictions."""
import json
import sys
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from src.forecast.benchmark_protocol import (
    CONTEXTS, FOUNDATION, LONG_CONTEXTS, MODELS, SEEDS, STOCHASTIC,
)
from scripts.benchmark_chronological import validate_frozen

output = Path(sys.argv[1])
selections = validate_frozen(output)
protocol = json.loads((output / 'protocol.json').read_text())
assert protocol['trial_budget'] == 20
assert protocol['forecast_days'] == 30
assert protocol['seeds'] == list(SEEDS)
assert protocol['models'] == list(MODELS)
summary = pd.read_csv(output / 'comparison.csv').set_index('model')
all_scores = pd.read_csv(output / 'baseline_vs_optimized.csv')
reference = None
records = []
trials = {}
for name in MODELS:
    selection = selections[name]
    candidates = selection['candidates']
    expected = ('optimized' if candidates['optimized']['validation_mape']
                < candidates['baseline']['validation_mape'] else 'baseline')
    assert selection['selected'] == expected
    study = optuna.load_study(
        study_name='chronological-active-v1-' + name,
        storage='sqlite:///' + (output / name / 'optuna.db').resolve().as_posix(),
    )
    successful = {
        json.dumps(t.user_attrs['config'], sort_keys=True): t.user_attrs['config']
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    }
    required = LONG_CONTEXTS if name in FOUNDATION else CONTEXTS
    budget = len(required) if name in FOUNDATION or name == 'sird' else 20
    assert len(successful) == budget, (name, len(successful))
    assert set(required) <= {c['context_days'] for c in successful.values()}
    trials[name] = dict(successful=len(successful), failed=sum(
        t.state == optuna.trial.TrialState.FAIL for t in study.trials))
    for label in ('baseline', 'optimized'):
        scores = []
        for seed in (SEEDS if name in STOCHASTIC else (42,)):
            folder = output / name / 'test' / label
            done = json.loads((folder / f'{seed}_done.json').read_text())
            assert done['seal'] == json.loads((output / 'frozen.json').read_text())['sha256']
            frame = pd.read_csv(folder / f'{seed}_predictions.csv')
            frame = frame.sort_values(['origin', 'lead']).reset_index(drop=True)
            assert len(frame) == 243 * 30
            assert frame.origin.nunique() == 243
            assert frame.groupby('origin').lead.apply(list).apply(
                lambda leads: leads == list(range(1, 31))).all()
            assert (pd.to_datetime(frame.date) - pd.to_datetime(frame.origin)).dt.days.eq(frame.lead).all()
            keys = frame[['origin', 'date', 'lead', 'actual']]
            if reference is None:
                reference = keys
            pd.testing.assert_frame_equal(reference, keys)
            assert np.isfinite(frame[['actual','prediction']].to_numpy()).all()
            assert frame.prediction.ge(0).all()
            actual, predicted = frame.actual.to_numpy(), frame.prediction.to_numpy()
            error = np.abs(actual - predicted)
            score = dict(mae=float(error.mean()),
                         mape_percent=float((error / np.maximum(np.abs(actual), 1)).mean() * 100),
                         wape_percent=float(error.sum()/np.abs(actual).sum()*100))
            scores.append(score)
            records.append(dict(model=name, configuration=label, seed=seed, **score))
        row = all_scores.loc[(all_scores.model == name) & (all_scores.configuration == label)].iloc[0]
        for metric in scores[0]:
            value = float(np.mean([s[metric] for s in scores]))
            np.testing.assert_allclose(value, row[metric], rtol=1e-10, atol=1e-8)
            if label == selection['selected']:
                np.testing.assert_allclose(value, summary.loc[name, metric], rtol=1e-10, atol=1e-8)
pd.DataFrame(records).to_csv(output / 'independently_recomputed_metrics.csv', index=False)
result = dict(passed=True, models=len(MODELS), origins=243, leads=30,
              rows_per_fit=7290, test_fits=len(records), trial_counts=trials,
              identical_targets=True, metrics_recomputed=True)
(output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
