"""Independently audit ensemble and development-refit saved artifacts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scripts.tune_pytorch_sim_homogeneous import Experiment
from src.forecast.models.homogeneous_mlp_sim import HomogeneousMLP
from src.forecast.benchmark_protocol import digest

root = Path('output/mlp_sim_homogeneous_optuna_20261130_112800')
result = json.loads((root / 'latest_result.json').read_text())
release = Path(result['release'])
frozen = json.loads((release / 'frozen.json').read_text())
keys = ['origin', 'date', 'lead', 'actual']
frames = [pd.read_csv(release / f'{s}_predictions.csv').sort_values(['origin', 'lead']).reset_index(drop=True) for s in (42, 43, 44)]
ensemble = pd.read_csv(release / 'seed_ensemble/predictions.csv')
pd.testing.assert_frame_equal(frames[0][keys], ensemble[keys])
np.testing.assert_allclose(ensemble.prediction, np.mean([f.prediction for f in frames], axis=0), rtol=1e-12)
decision = json.loads((release / 'seed_ensemble/frozen_aggregation.json').read_text())
assert decision['sha256'] == digest(decision['decision'])
fold_scores = []
for fold in ('early', 'middle', 'late'):
    fs = [pd.read_csv(root / 'finalists' / frozen['winner']['key'] / str(s) / fold / 'validation_predictions.csv').sort_values(['origin', 'lead']).reset_index(drop=True) for s in (42, 43, 44)]
    for frame in fs[1:]:
        pd.testing.assert_frame_equal(fs[0][keys], frame[keys])
    predictions = np.mean([f.prediction.to_numpy() for f in fs], axis=0)
    fold_scores.append(float((np.abs(fs[0].actual-predictions)/np.maximum(np.abs(fs[0].actual), 1)).mean()*100))
objective = float(np.mean(fold_scores)+.25*np.std(fold_scores))
np.testing.assert_allclose(objective, decision['decision']['validation_objective'])
assert objective < frozen['winner']['validation_mape']
assert decision['decision']['selected_by_validation']

def scores(frame):
    error = np.abs(frame.actual-frame.prediction)
    return dict(mae=float(error.mean()), mape_percent=float((error/np.maximum(np.abs(frame.actual), 1)).mean()*100), wape_percent=float(error.sum()/np.abs(frame.actual).sum()*100))

ensemble_scores = scores(ensemble)
for key, value in ensemble_scores.items():
    np.testing.assert_allclose(value, json.loads((release/'seed_ensemble/result.json').read_text())['test'][key])
calibration = json.loads((release/'calibrated_ensemble/result.json').read_text())
assert calibration['damping'] == 1
for key, value in ensemble_scores.items():
    np.testing.assert_allclose(value, calibration['test'][key])
experiment = Experiment(root)
experiment.data.train_end = experiment.data.development_end
torch.set_num_threads(1)
refit = release/'development_refit'
refit_result = json.loads((refit/'result.json').read_text())
refit_seal = json.loads((refit/'frozen.json').read_text())
assert refit_seal['sha256'] == digest(refit_seal['protocol'])
assert refit_seal['protocol']['parent_seal'] == frozen['sha256']
all_scores = []
for seed in (42, 43, 44):
    frame = pd.read_csv(refit/f'{seed}_predictions.csv').sort_values(['origin', 'lead']).reset_index(drop=True)
    pd.testing.assert_frame_equal(frames[0][keys], frame[keys])
    assert len(frame)==7290 and frame.origin.nunique()==243
    assert frame.groupby('origin').lead.apply(list).apply(lambda x:x==list(range(1,31))).all()
    training = json.loads((refit/f'{seed}_training.json').read_text())
    expected_epoch = next(r['best_epoch'] for r in frozen['winner']['runs'] if r['seed']==seed)
    assert training['epochs']==expected_epoch
    assert training['training_windows']==996 and training['synthetic_windows']>0
    model = HomogeneousMLP(result['config'])
    model.load_state_dict(torch.load(refit/f'{seed}_model.pt', map_location='cpu', weights_only=True))
    model.eval()
    prediction = experiment.prediction(model, experiment.arrays('test', result['config']), result['config'])
    np.testing.assert_allclose(prediction.ravel(), frame.prediction, rtol=1e-10, atol=1e-8)
    all_scores.append(scores(frame))
for key in all_scores[0]:
    np.testing.assert_allclose(np.mean([s[key] for s in all_scores]), refit_result['test'][key])
audit = dict(passed=True, ensemble_validation_selection_verified=True, ensemble_predictions_and_metrics_verified=True, calibration_lambda=1.0, development_refit_weights_reproduce_predictions=True, development_refit_frozen_epochs_verified=True, identical_test_targets=True, origins=243, leads=30, seed_ensemble=ensemble_scores, development_refit=refit_result['test'])
(release/'variants_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
print(json.dumps(audit, indent=2))
