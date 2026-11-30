"""Increase SIR augmentation while preserving notebook model settings."""
import argparse
import fcntl
import hashlib
import json
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_percentage_error
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from scripts.benchmark_chronological import environment, source_hash
from src.forecast.benchmark_protocol import (
    BenchmarkData, digest, metrics, prediction_frame, write_json,
)
from src.forecast.models.notebook_training import (
    ForecastMLP, ReconstructionForecastLoss,
    augment_notebook_windows, train_model,
)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
out = args.output
out.mkdir(parents=True, exist_ok=True)
lock = (out / '.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
parent = Path('output/chronological_20261129_213014')
daily = pd.read_csv(parent / 'actuals.csv', index_col=0, parse_dates=True)
data = BenchmarkData(daily)
assert data.train_end == 868 and data.development_end == 1085
assert len(data.positions('test')) == 243
windows = {part: data.windows(part, 30)
           for part in ('train', 'validation', 'test')}
assert [len(windows[p]['x']) for p in windows] == [779, 188, 243]
config = dict(context_days=30, forecast_days=30, hidden_sizes=[256]*5,
              activation='sigmoid', dropout=0.1, learning_rate=0.001,
              weight_decay=0.0001, batch_size=24, max_epochs=500,
              patience=40, max_grad_norm=1.0, simulation_curves=10000,
              simulation_seed=42, seed=42, device='cpu',
              plain_reconstruction_weight=10.0,
              simulation_reconstruction_weight=100.0,
              forecast_weight=1.0,
              selection='minimum validation combined reconstruction/forecast loss',
              final_training='restore best train-only checkpoint; no development refit',
              rng='restore exact augmented-model initialization from the 3000-curve notebook replay',
              prediction_policy='retain raw notebook output; also save nonnegative output for benchmark comparison')
manifest = dict(config=config, split=data.description(), environment=environment(),
                parent_experiment=str(parent), source_sha256=source_hash(),
                actuals_sha256=hashlib.sha256((parent/'actuals.csv').read_bytes()).hexdigest(),
                notebook_sha256=hashlib.sha256(Path('notebooks/3_MLP_pytorch.ipynb').read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
if (out/'protocol.json').exists():
    assert json.loads((out/'protocol.json').read_text()) == manifest
    raise RuntimeError('Existing run found; reuse saved artifacts rather than retraining.')
write_json(out/'protocol.json', manifest)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)
xtrain, ytrain = windows['train']['x'], windows['train']['y']
xval, yval = windows['validation']['x'], windows['validation']['y']
train_loader = DataLoader(
    TensorDataset(torch.from_numpy(xtrain),
                  torch.from_numpy(np.concatenate([xtrain, ytrain], axis=1))),
    batch_size=24, shuffle=True, num_workers=0)
val_loader = DataLoader(
    TensorDataset(torch.from_numpy(xval),
                  torch.from_numpy(np.concatenate([xval, yval], axis=1))),
    batch_size=24, shuffle=False, num_workers=0)
models, selections, caught_warnings = {}, {}, {}
with threadpool_limits(limits=1):
    for name, weight in (('pytorch_mlp_sim', 100.0),):
        folder = out/name
        folder.mkdir(exist_ok=True)
        synthetic_count = 0
        if name.endswith('_sim'):
            print('Generating notebook SIR training augmentation', flush=True)
            train_loader, synthetic_x, synthetic_y = augment_notebook_windows(
                xtrain, ytrain, reconstruct_input=True,
                batch_size=24, curves=10000)
            synthetic_count = len(synthetic_x)
            np.savez_compressed(folder/'synthetic_training.npz',
                                x=synthetic_x, y=synthetic_y)
        reference_run = Path('output/notebook_settings_chronological_20261130_092937')
        previous_data = np.load(reference_run/name/'synthetic_training.npz')
        np.testing.assert_array_equal(synthetic_x[:len(previous_data['x'])], previous_data['x'])
        np.testing.assert_array_equal(synthetic_y[:len(previous_data['y'])], previous_data['y'])
        torch.set_rng_state(torch.load(reference_run/name/'initial_rng.pt',
                                      map_location='cpu', weights_only=True))
        rng = torch.get_rng_state().clone()
        torch.save(rng, folder/'initial_rng.pt')
        model = ForecastMLP(30, 60, (256,)*5, dropout=0.1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001,
                                       weight_decay=0.0001)
        criterion = ReconstructionForecastLoss(
            forecast_size=30, reconstruction_weight=weight,
            forecast_weight=1.0)
        print('Training', name, 'with notebook validation-loss selection', flush=True)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model, history, best_loss = train_model(
                model, train_loader, val_loader, optimizer, criterion,
                torch.device('cpu'), max_epochs=500, patience=40,
                max_grad_norm=1.0, log_every=25)
        caught_warnings[name] = [str(w.message) for w in caught]
        best_epoch = int(np.argmin(history['val_loss'])+1)
        assert np.isclose(history['val_loss'][best_epoch-1], best_loss)
        torch.save(model.state_dict(), folder/'42_model.pt')
        pd.DataFrame(history).rename_axis('epoch_zero_based').to_csv(
            folder/'training_history.csv')
        selection = dict(seed=42, best_epoch=best_epoch,
                         epochs_run=len(history['val_loss']),
                         best_validation_loss=float(best_loss),
                         training_windows=779, validation_windows=188,
                         synthetic_windows=synthetic_count,
                         reconstruction_weight=weight,
                         selection_rule=config['selection'])
        write_json(folder/'selection.json', selection)
        models[name] = model
        selections[name] = selection
    # All checkpoints are selected and saved before test inference starts.
    old_selection = json.loads((reference_run/'pytorch_mlp_sim'/'selection.json').read_text())
    new_selection = selections['pytorch_mlp_sim']
    budget_selected = (10000 if new_selection['best_validation_loss']
                       < old_selection['best_validation_loss'] else 3000)
    write_json(out/'augmentation_selection.json', dict(
        selected_curve_budget=budget_selected,
        selection_rule='lower validation combined loss; 3000 wins ties',
        reference_run=str(reference_run),
        reference_validation_loss=old_selection['best_validation_loss'],
        candidate_validation_loss=new_selection['best_validation_loss'],
        test_predictions_not_yet_generated=True))
    seal = digest(dict(protocol=manifest, selections=selections))
    write_json(out/'frozen.json', dict(sha256=seal, selections=selections))
    summaries = []
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            result = model(torch.from_numpy(windows['test']['x'])).numpy()[:, -30:]
        raw = result * windows['test']['scale'] + windows['test']['mean']
        predictions = np.maximum(raw, 0)
        frame = prediction_frame(data, 'test', predictions, 42)
        frame['raw_prediction'] = raw.ravel()
        reference = pd.read_csv(parent/name/'test/baseline/42_predictions.csv')
        pd.testing.assert_frame_equal(
            frame[['origin','date','lead','actual']].assign(
                origin=frame.origin.astype(str), date=frame.date.astype(str)
            ).reset_index(drop=True),
            reference[['origin','date','lead','actual']],
            check_dtype=False)
        frame.to_csv(out/name/'42_predictions.csv', index=False)
        # Verify stored weights reproduce the chosen checkpoint.
        reloaded = ForecastMLP(30,60,(256,)*5,dropout=0.1)
        reloaded.load_state_dict(torch.load(out/name/'42_model.pt',
                                             map_location='cpu', weights_only=True))
        reloaded.eval()
        with torch.no_grad():
            check = reloaded(torch.from_numpy(windows['test']['x'])).numpy()[:, -30:]
        np.testing.assert_array_equal(check,result)
        actual = windows['test']['raw_y']
        raw_metrics = metrics(actual,raw)
        np.testing.assert_allclose(raw_metrics['mape_percent'],
            mean_absolute_percentage_error(actual,raw)*100,rtol=1e-12)
        summary = dict(model=name, seed=42, **metrics(actual,predictions),
                       raw_mae=raw_metrics['mae'],
                       raw_mape_percent=raw_metrics['mape_percent'],
                       negative_raw_predictions=int((raw<0).sum()),
                       **{k:v for k,v in selections[name].items() if k!='seed'})
        summaries.append(summary)
        write_json(out/name/'warnings.json', caught_warnings[name])
    pd.DataFrame(summaries).to_csv(out/'comparison.csv', index=False)
    daily.to_csv(out/'actuals.csv')
    write_json(out/'audit.json',dict(passed=True, identical_test_targets=True,
        origins=243, leads=30, saved_weights_reproduced=True,
        validation_loss_selected=True, no_development_refit=True,
        test_predictions_after_freeze=True))
    print(json.dumps(summaries,indent=2),flush=True)
