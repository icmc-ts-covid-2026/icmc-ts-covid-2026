"""Run small, warm-started Optuna comparisons with fresh matched baselines."""

import argparse
import gc
import hashlib
import json
import os
import pickle
import platform
import time
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import optuna
import pandas as pd
import torch
from matplotlib import dates as mdates
from matplotlib import pyplot as plt
from threadpoolctl import threadpool_limits

from scripts.tune_models import (
    DEFAULT_PARAMETERS, FOUNDATION_MODELS, ROOT, evaluate_configuration,
    load_chronos2_pipeline, load_mantis2_model, load_timesfm3_model,
    load_tirex2_model, prepare_tuning_dataset,
)
from src.controls.app import DEFAULT_CASES, PARANA_POPULATION
from src.forecast.models.torch_common import resolve_device


VERSION = 'active-30day-v1'
MODELS = ('sird', 'mantis2', 'sparsetsf', 'cyclenet', 'timesfm3',
          'chronos2', 'tirex2', 'sklearn_mlp', 'pytorch_mlp', 'arima',
          'pytorch_mlp_sim')
LABELS = dict(zip(MODELS, (
    'SIRD', 'Mantis 2', 'SparseTSF', 'CycleNet', 'TimesFM-3', 'Chronos-2',
    'TiRex-2', 'sklearn MLP', 'PyTorch MLP', 'ARIMA', 'Pytorch MLP + Sim',
)))


def write_json(path, value):
    """Atomically write experiment state so interrupted runs can resume."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def write_predictions(path, frame):
    """Commit complete prediction files atomically for reliable resumption."""
    temporary = path.with_suffix('.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def baseline_config(model):
    """Return original defaults with the minimum context enforced."""
    if model in DEFAULT_PARAMETERS:
        config = dict(DEFAULT_PARAMETERS[model])
        if model == 'sird':
            config['fit_days'] = 30
        return config
    config = {'context_days': 30}
    if model == 'arima':
        config['order'] = [1, 1, 0]
    elif model == 'sklearn_mlp':
        config['hidden_sizes'] = [32, 32, 32]
    else:
        config.update(
            hidden_sizes=[256] * 5, dropout=0.1, learning_rate=0.001,
            weight_decay=0.0001, batch_size=24, max_epochs=500, patience=40,
            reconstruction_weight=100 if model.endswith('_sim') else 10,
        )
        if model.endswith('_sim'):
            config['simulation_curves'] = 3000
    return config


def read_winners(path):
    """Read only hyperparameters, never old scores, from the saved summary."""
    frame = pd.read_csv(path)
    winners = {}
    for row in frame.to_dict('records'):
        values = {}
        for key, value in row.items():
            if key.startswith('param_') and pd.notna(value):
                name = key[6:]
                if name in {'context_days', 'fit_days', 'batch_size', 'epochs',
                            'hidden_size'}:
                    value = int(value)
                elif name in {'log_transform', 'use_revin'}:
                    value = str(value).lower() == 'true'
                values[name] = value
        winners[row['model']] = values
    return winners


def candidate_configs(model, warm=None):
    """Build a deterministic local pool, starting with warm and baseline."""
    baseline = baseline_config(model)
    warm = dict(baseline, **(warm or {}))
    for key in ('fit_days', 'context_days'):
        if key in warm:
            warm[key] = max(30, int(warm[key]))
    pool = []

    def add(config):
        if config not in pool:
            pool.append(config)

    add(warm)
    add(baseline)
    if model == 'sird':
        for days in (30, 42, 56, 84, 112):
            add(dict(baseline, fit_days=days))
    elif model in FOUNDATION_MODELS:
        contexts = ((56, 84, 112, 224, 512) if model == 'mantis2'
                    else (56, 128, 256, 512, 1024))
        for days in contexts:
            add(dict(baseline, context_days=days))
    else:
        rng = np.random.default_rng(2024)
        for _ in range(80):
            config = dict(warm)
            contexts = (56, 112, 224) if model in {
                'cyclenet', 'sparsetsf'
            } else (30, 60, 90)
            config['context_days'] = int(rng.choice(contexts))
            if model == 'arima':
                config['order'] = [int(rng.integers(3)), int(rng.integers(2)),
                                   int(rng.integers(3))]
            elif model == 'sklearn_mlp':
                config['hidden_sizes'] = [int(rng.choice([32, 64]))] * 3
            elif model.startswith('pytorch_mlp'):
                config['hidden_sizes'] = ([256] * 5 if rng.integers(2)
                                          else [96, 96, 64, 32, 16])
                config['learning_rate'] = float(np.exp(rng.uniform(
                    np.log(0.0003), np.log(0.003),
                )))
                config['dropout'] = float(rng.choice([0, 0.1]))
            else:
                config['model_type'] = str(rng.choice(['linear', 'mlp']))
                config['log_transform'] = bool(rng.integers(2))
                config['batch_size'] = int(rng.choice([16, 32, 64, 128]))
                config['epochs'] = int(rng.choice([10, 20, 30, 40, 50]))
                rate = warm['learning_rate']
                config['learning_rate'] = float(np.exp(rng.uniform(
                    np.log(rate / 3), np.log(rate * 3),
                )))
                if model == 'cyclenet':
                    config['use_revin'] = bool(rng.integers(2))
                config.pop('hidden_size', None)
                if config['model_type'] == 'mlp':
                    config['hidden_size'] = int(rng.choice([32, 64, 128]))
            add(config)
    return pool


def load_pipeline(model, device, offline):
    """Load one foundation model with a tested CPU fallback."""
    loaders = dict(chronos2=load_chronos2_pipeline,
                   mantis2=load_mantis2_model, timesfm3=load_timesfm3_model,
                   tirex2=load_tirex2_model)
    return loaders[model](device=device, local_files_only=offline)


def dataset_for_run(args, output):
    """Cache processed reporting-date histories, keyed by snapshot/protocol."""
    from scripts.evaluate_models import _file_sha256
    settings = dict(cases=str(args.cases.resolve()), target=args.target,
                    horizon=30, inner_origins=args.inner_origins,
                    outer_origins=args.outer_origins, stride=7, gap_days=7,
                    outcome_maturity_days=14)
    signature = dict(settings, cases_sha256=_file_sha256(args.cases),
                     version=VERSION)
    cache = output / 'dataset.pkl'
    manifest = output / 'dataset.json'
    if cache.exists() and manifest.exists():
        if json.loads(manifest.read_text()) != signature:
            raise ValueError('Output directory belongs to another dataset.')
        with cache.open('rb') as source:
            return pickle.load(source)
    print('Preparing reporting-date histories (cached for resume).', flush=True)
    dataset = prepare_tuning_dataset(**settings)
    temporary = cache.with_suffix('.tmp')
    with temporary.open('wb') as destination:
        pickle.dump(dataset, destination)
    temporary.replace(cache)
    write_json(manifest, signature)
    dataset.actuals.to_csv(output / 'actuals.csv')
    return dataset


def score(frame):
    """Recalculate count-scale MAE and percentage MAPE from predictions."""
    error = (frame['actual'] - frame['prediction']).abs()
    valid = frame['actual'].ne(0)
    if not valid.any():
        raise ValueError('MAPE is undefined for all-zero outcomes.')
    return dict(mae=float(error.mean()),
                mape=float((100 * error[valid] /
                            frame.loc[valid, 'actual'].abs()).mean()),
                mape_excluded_zeros=int((~valid).sum()))


def validate_pairs(baseline, optimized):
    """Require identical evaluation rows and outcomes before comparison."""
    keys = ['origin', 'date', 'horizon', 'seed']
    a = baseline.sort_values(keys).reset_index(drop=True)
    b = optimized.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[keys + ['actual']], b[keys + ['actual']])
    if a.duplicated(keys).any() or not a.groupby(['origin', 'seed']).size().eq(
        30
    ).all():
        raise ValueError('Expected exactly 30 distinct forecasts per call.')


def save_report(output):
    """Build matched tables from saved forecasts, leaving failures blank."""
    rows, parameters = [], []
    for model in MODELS:
        folder = output / model
        row = {'Models': LABELS[model]}
        baseline = folder / 'baseline_predictions.csv'
        optimized = folder / 'optimized_predictions.csv'
        if baseline.exists():
            b = pd.read_csv(baseline)
            bm = score(b)
            row.update({'Baseline MAE': bm['mae'],
                        'Baseline MAPE (%)': bm['mape']})
        if baseline.exists() and optimized.exists():
            o = pd.read_csv(optimized)
            validate_pairs(b, o)
            om = score(o)
            row.update({'Optuna Optimized MAE': om['mae'],
                        'Optuna Optimized MAPE (%)': om['mape'],
                        'AVG Change (pp)': bm['mape'] - om['mape']})
        rows.append(row)
        for name in ('baseline', 'optimized'):
            path = folder / f'{name}_parameters.json'
            if path.exists():
                parameters.append(dict(model=model, kind=name,
                                       **json.loads(path.read_text())))
    columns = ['Models', 'Baseline MAE', 'Baseline MAPE (%)',
               'Optuna Optimized MAE', 'Optuna Optimized MAPE (%)',
               'AVG Change (pp)']
    frame = pd.DataFrame(rows).reindex(columns=columns)
    frame.to_csv(output / 'comparison.csv', index=False)
    pd.DataFrame(parameters).to_csv(output / 'parameters.csv', index=False)
    def display_number(value):
        return f'{value if abs(value) >= 0.005 else 0:.2f}'

    view = frame.map(lambda v: display_number(v) if isinstance(v, float)
                     and np.isfinite(v) else ('pending' if pd.isna(v) else v))
    markdown = ['| ' + ' | '.join(columns) + ' |',
                '| ' + ' | '.join(['---'] * len(columns)) + ' |']
    markdown += ['| ' + ' | '.join(row) + ' |'
                 for row in view.itertuples(index=False, name=None)]
    note = ('Active cases; 30-day scored horizon. Change is baseline MAPE '
            'minus optimized MAPE, in percentage points. Zero actuals are '
            'excluded from MAPE. Retrospective confirmation block; not an '
            'untouched final test. Pending cells have no completed result.\n')
    (output / 'comparison.md').write_text(
        '\n'.join(markdown) + '\n\n' + note, encoding='utf-8',
    )
    latex_frame = frame.copy()
    latex_frame.columns = pd.MultiIndex.from_tuples([
        ('Models', ''), ('Baseline', 'MAE'), ('Baseline', 'MAPE (%)'),
        ('Optuna Optimized', 'MAE'), ('Optuna Optimized', 'MAPE (%)'),
        ('AVG Change', 'pp'),
    ])
    (output / 'comparison.tex').write_text(
        '% Requires \\usepackage{booktabs}. Change = baseline MAPE - '
        'optimized MAPE (percentage points).\n' +
        latex_frame.to_latex(index=False, float_format=display_number,
                            na_rep='pending',
                       caption='Active-case forecasting before and after '
                               'Optuna tuning (30-day horizon).',
                       label='tab:active-optuna', escape=True),
        encoding='utf-8',
    )
    return frame


def save_plot(folder):
    """Plot matched outer forecasts for each origin without mixing seeds."""
    b = pd.read_csv(folder / 'baseline_predictions.csv')
    o = pd.read_csv(folder / 'optimized_predictions.csv')
    origins = sorted(b['origin'].unique())
    figure, axes = plt.subplots(len(origins), 1,
                                figsize=(11, 3 * len(origins)), squeeze=False)
    for origin, ax in zip(origins, axes.flat):
        for frame, label in ((b, 'Baseline'), (o, 'Optimized')):
            group = frame.loc[frame['origin'].eq(origin)].groupby('date')
            daily = group[['actual', 'prediction']].mean()
            dates = pd.to_datetime(daily.index)
            ax.plot(dates, daily['prediction'], label=label)
        ax.plot(dates, daily['actual'], color='black', label='Actual')
        ax.set_title(f'Origin {origin}; active cases; seed-mean forecasts')
        locator = mdates.AutoDateLocator(minticks=3, maxticks=6)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.legend()
    figure.tight_layout()
    figure.savefig(folder / 'outer_forecasts.png', dpi=120)
    plt.close(figure)


def run_model(model, dataset, args, output, winners):
    """Preflight, rerun baseline, and complete five unique configurations."""
    folder = output / model
    folder.mkdir(exist_ok=True)
    pool = candidate_configs(model, winners.get(model))
    baseline = baseline_config(model)
    protocol = dict(
        version=VERSION, dataset=dataset.config, sha256=dataset.cases_sha256,
        seeds=args.seeds, pool=pool, baseline=baseline,
        objective='mape', threads=args.threads, requested_device=args.device,
        torch=torch.__version__, optuna=optuna.__version__,
    )
    signature = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode())
    study_name = f'{model}-{signature.hexdigest()[:16]}'
    manifest = folder / 'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError('Model protocol changed; use a new output directory.')
    write_json(manifest, protocol)
    pipeline = None
    storage = None
    device = str(resolve_device(None if args.device == 'auto' else args.device))
    if model in {'sird', 'arima', 'sklearn_mlp'}:
        device = 'cpu'

    def evaluate(config, origins, label):
        return evaluate_configuration(
            model, config, origins, horizon=30, target=args.target,
            population=PARANA_POPULATION, device=device,
            seeds=tuple(args.seeds), pipeline=pipeline, round_weekly=True,
            metadata_path=folder / f'{label}_calls.jsonl',
        )

    try:
        if model in FOUNDATION_MODELS:
            try:
                pipeline = load_pipeline(model, device, args.local_files_only)
            except RuntimeError as error:
                if device == 'cpu':
                    raise
                write_json(folder / 'gpu_fallback.json', {'error': str(error)})
                gc.collect()
                torch.cuda.empty_cache()
                device = 'cpu'
                pipeline = load_pipeline(model, device, args.local_files_only)
        try:
            evaluate(baseline, dataset.inner[:1], 'preflight')
        except (RuntimeError, ValueError) as error:
            if device == 'cpu':
                raise
            write_json(folder / 'gpu_fallback.json', {'error': str(error)})
            pipeline = None
            gc.collect()
            torch.cuda.empty_cache()
            device = 'cpu'
            if model in FOUNDATION_MODELS:
                pipeline = load_pipeline(model, device, args.local_files_only)
            evaluate(baseline, dataset.inner[:1], 'preflight')
        provenance = getattr(pipeline, '_covid_parana_provenance', {})
        write_json(folder / 'environment.json', dict(
            device=device, python=platform.python_version(),
            torch=torch.__version__, optuna=optuna.__version__,
            provenance=provenance,
        ))
        write_json(folder / 'baseline_parameters.json', baseline)
        if not (folder / 'baseline_predictions.csv').exists():
            predictions, metrics = evaluate(baseline, dataset.outer, 'baseline')
            write_predictions(folder / 'baseline_predictions.csv', predictions)
            write_json(folder / 'baseline_metrics.json', metrics)
            save_report(output)
        storage = optuna.storages.RDBStorage(
            url=f'sqlite:///{folder / "optuna.db"}',
        )
        study = optuna.create_study(
            study_name=study_name, storage=storage,
            direction='minimize', load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=2024, n_startup_trials=2),
        )
        for trial in study.trials:
            if trial.state == optuna.trial.TrialState.RUNNING:
                study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        done = {t.params['candidate'] for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE}
        failed = {t.params['candidate'] for t in study.trials
                  if t.state == optuna.trial.TrialState.FAIL and t.params}
        initial = [0, pool.index(baseline)]
        attempts = 0
        while len(done) < args.total_trials:
            available = set(range(len(pool))) - done - failed
            if not available or attempts >= len(pool):
                raise RuntimeError('Not enough successful distinct candidates.')
            preferred = next((i for i in initial if i in available), None)
            if preferred is not None:
                study.enqueue_trial({'candidate': preferred}, skip_if_exists=True)
            trial = study.ask()
            candidate = trial.suggest_categorical('candidate', list(range(len(pool))))
            if candidate not in available:
                # Avoid rerunning a duplicate while retaining a fixed search space.
                study.tell(trial, state=optuna.trial.TrialState.PRUNED)
                study.enqueue_trial({'candidate': min(available)})
                continue
            config = pool[candidate]
            attempts += 1
            trial.set_user_attr('configuration', config)
            print(f'{model}: trial {len(done) + 1}/{args.total_trials}: '
                  f'{config}', flush=True)
            try:
                predictions, metrics = evaluate(
                    config, dataset.inner, f'trial_{trial.number}',
                )
                if not np.isfinite(metrics['mape']):
                    raise ValueError('Undefined inner MAPE.')
                write_predictions(folder / f'trial_{trial.number}_inner.csv',
                                  predictions)
                trial.set_user_attr('metrics', metrics)
                study.tell(trial, metrics['mape'])
                done.add(candidate)
            except Exception as error:
                trial.set_user_attr('error', repr(error))
                study.tell(trial, state=optuna.trial.TrialState.FAIL)
                failed.add(candidate)
            study.trials_dataframe().to_csv(folder / 'trials.csv', index=False)
        best = study.best_trial.user_attrs['configuration']
        predictions, metrics = evaluate(best, dataset.outer, 'optimized')
        write_predictions(folder / 'optimized_predictions.csv', predictions)
        write_json(folder / 'optimized_parameters.json', best)
        write_json(folder / 'optimized_metrics.json', metrics)
        write_json(folder / 'best_trial.json', dict(
            best_params=best, inner_mape=study.best_value,
            trial=study.best_trial.number, successful_trials=len(done),
            study_name=study_name,
        ))
        save_plot(folder)
        write_json(folder / 'status.json', {'status': 'complete'})
    finally:
        if storage is not None:
            storage.remove_session()
            storage.engine.dispose()
        del pipeline
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_parser():
    """Expose a separately versioned experiment and resumable output root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, default=DEFAULT_CASES)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--summary', type=Path,
                        default=ROOT / 'reports/optuna/summary.csv')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--target', choices=('new_cases', 'active_cases'),
                        default='active_cases')
    parser.add_argument('--total-trials', type=int, default=5)
    parser.add_argument('--inner-origins', type=int, default=12)
    parser.add_argument('--outer-origins', type=int, default=6)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2024, 2025])
    parser.add_argument('--device', default='auto')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--local-files-only', action='store_true')
    return parser


def main(argv=None):
    """Run all models sequentially and preserve successes on any failure."""
    args = build_parser().parse_args(argv)
    if not 1 <= args.total_trials <= 5 or args.threads < 1:
        raise ValueError('Use 1..5 trials and positive threads.')
    stamp = datetime.now(ZoneInfo('America/Sao_Paulo')).strftime('%Y%m%d_%H%M%S')
    output = (args.output or ROOT / 'output' / f'active_30day_{stamp}').resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    winners = read_winners(args.summary)
    dataset = dataset_for_run(args, output)
    write_json(output / 'run.json', dict(
        version=VERSION, dataset=dataset.config, seeds=args.seeds,
        total_trials=args.total_trials, warm_start_source=str(args.summary),
        warning='Retrospective confirmation, not an untouched final test.',
    ))
    failures = []
    with threadpool_limits(limits=args.threads):
        for model in args.models:
            print(f'\nStarting {LABELS[model]}', flush=True)
            started = time.perf_counter()
            try:
                run_model(model, dataset, args, output, winners)
            except Exception as error:
                failures.append(model)
                (output / model).mkdir(exist_ok=True)
                write_json(output / model / 'status.json', dict(
                    status='failed', error=repr(error),
                    traceback=traceback.format_exc(),
                ))
                print(f'{model}: FAILED: {error}', flush=True)
            finally:
                save_report(output)
                print(f'{model}: elapsed {time.perf_counter() - started:.1f}s',
                      flush=True)
    print(save_report(output).to_string(index=False), flush=True)
    print(f'Results: {output}', flush=True)
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
