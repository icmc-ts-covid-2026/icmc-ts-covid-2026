"""Compare frozen models across the test period at 30-day intervals."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from scripts.benchmark_chronological import validate_frozen
from src.forecast.benchmark_engine import Engine
from src.forecast.benchmark_protocol import BenchmarkData
from src.forecast.models.cyclenet import CycleNet
from src.forecast.models.notebook_training import ForecastMLP

ROOT = Path('output/chronological_20261129_213014')
RETRAIN = Path('output/notebook_settings_chronological_20261130_092937')
DEST = RETRAIN / 'cyclenet_vs_notebook_sim_test_blocks'
DEST.mkdir(exist_ok=True)
SEED = 42
NAMES = ('cyclenet', 'pytorch_mlp_sim')
LABELS = ('CycleNet', 'PyTorch MLP + Sim (notebook settings)')
selections = validate_frozen(ROOT)
daily = pd.read_csv(ROOT / 'actuals.csv', index_col=0, parse_dates=True)
data = BenchmarkData(daily)
engine = Engine(data)
test = daily.iloc[data.development_end:]
starts = list(range(data.development_end, len(daily), 30))
torch.set_num_threads(1)


def predict(model, name, config, start):
    context = config['context_days']
    past = daily.active_cases.iloc[start-context:start].to_numpy()
    scaler = StandardScaler().fit(past[:, None])
    windows = dict(
        raw_x=past[None, :], raw_y=np.zeros((1, 30)),
        mean=scaler.mean_.reshape(1, 1),
        scale=scaler.scale_.reshape(1, 1), positions=np.array([start]),
    )
    if name == 'cyclenet':
        x, _, indices = engine.cycle_arrays(windows, context, config)
        forward = lambda bx, bi: model(bx, bi)[:, :30]
    else:
        x = scaler.transform(past[:, None]).reshape(1, -1).astype('float32')
        indices = np.zeros(1, dtype='int64')
        forward = lambda bx, bi: model(bx)
    return engine.torch_predict(
        model, forward, torch.tensor(x), torch.tensor(indices),
        windows, config, name != 'cyclenet',
    )[0]


fig, axes = plt.subplots(1, 2, figsize=(21, 9), sharex=True,
                         sharey=True, layout='constrained')
all_rows, summaries = [], []
colors = plt.get_cmap('tab10')
with threadpool_limits(limits=1):
    for axis, name, label in zip(axes, NAMES, LABELS):
        choice = selections[name]
        config = choice['candidates'][choice['selected']]['config']
        folder = ROOT / name / 'test' / choice['selected']
        if name == 'pytorch_mlp_sim':
            config = json.loads((RETRAIN / 'protocol.json').read_text())['config']
            folder = RETRAIN / name
        saved = pd.read_csv(folder / f'{SEED}_predictions.csv',
                            parse_dates=['origin', 'date'])
        if name == 'cyclenet':
            model = CycleNet(
                config['context_days'], 30, period=7,
                model_type=config['model_type'],
                hidden_size=config.get('hidden_size', 64),
                use_revin=config['use_revin'],
            )
        else:
            model = ForecastMLP(
                config['context_days'], config['context_days'] + 30,
                config['hidden_sizes'], config['dropout'],
            )
        model.load_state_dict(torch.load(folder / f'{SEED}_model.pt',
                                         map_location='cpu', weights_only=True))
        model.eval()
        # Verify loaded weights and adapters against an existing full window.
        check_origin = saved.origin.max()
        check_start = daily.index.get_loc(check_origin) + 1
        expected = saved.loc[saved.origin.eq(check_origin)].sort_values('lead')
        np.testing.assert_allclose(
            predict(model, name, config, check_start),
            expected.prediction.to_numpy(), rtol=1e-5, atol=0.05,
        )
        axis.plot(test.index, test.active_cases, color='#222222',
                  linewidth=2.2, label='Observed', zorder=4)
        model_rows = []
        for block, start in enumerate(starts):
            origin = daily.index[start-1]
            dates = daily.index[start:min(start+30, len(daily))]
            rows = saved.loc[saved.origin.eq(origin)].sort_values('lead')
            if len(rows) == 30:
                prediction = rows.prediction.to_numpy()[:len(dates)]
                source = 'saved benchmark predictions'
            else:
                assert len(dates) == 2
                prediction = predict(model, name, config, start)[:len(dates)]
                source = 'frozen checkpoint inference; clipped to test end'
            actual = daily.loc[dates, 'active_cases'].to_numpy()
            axis.axvline(dates[0], color='#cccccc', linewidth=0.7,
                         linestyle=':', zorder=0)
            axis.plot(dates, prediction, color=colors(block % 10),
                      linewidth=2, zorder=3)
            axis.scatter(dates[0], prediction[0], color=colors(block % 10),
                         s=20, zorder=5)
            for lead, (date, observed, value) in enumerate(
                    zip(dates, actual, prediction), 1):
                model_rows.append(dict(
                    model=name, seed=SEED, block=block+1,
                    origin=str(origin.date()), date=str(date.date()),
                    lead=lead, actual=float(observed),
                    prediction=float(value), source=source,
                ))
        frame = pd.DataFrame(model_rows)
        assert len(frame) == len(test) == 272
        assert frame.date.nunique() == 272
        assert frame.date.tolist() == test.index.strftime('%Y-%m-%d').tolist()
        error = np.abs(frame.actual.to_numpy()-frame.prediction.to_numpy())
        mape = float((error/np.maximum(np.abs(frame.actual.to_numpy()), 1)).mean()*100)
        mae = float(error.mean())
        axis.set_title(label, fontsize=23, pad=14)
        axis.text(0.03, 0.96, f'MAPE: {mape:.2f}%\nMAE: {mae:.2f}',
                  transform=axis.transAxes, va='top', fontsize=17,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=0.85))
        locator = mdates.MonthLocator(interval=2)
        axis.xaxis.set_major_locator(locator)
        axis.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        axis.set_xlabel('Date', fontsize=19)
        axis.tick_params(labelsize=15)
        axis.spines[['top', 'right']].set_visible(False)
        axis.set_xlim(test.index[0], test.index[-1])
        axis.set_ylim(bottom=0)
        all_rows.extend(model_rows)
        summaries.append(dict(model=name, seed=SEED, mae=mae,
                              mape_percent=mape, days=len(frame)))
upper = max(max(row['prediction'] for row in all_rows),
            float(test.active_cases.max()))
axes[0].set_ylim(0, upper * 1.08)
axes[0].set_ylabel('Active cases', fontsize=19)
from matplotlib.lines import Line2D
fig.legend(handles=[
    Line2D([0], [0], color='#222222', linewidth=2.2, label='Observed'),
    Line2D([0], [0], color=colors(0), linewidth=2,
           label='30-day forecasts (color changes at each origin)'),
], loc='lower center', bbox_to_anchor=(0.5, 0.045),
   ncol=2, frameon=False, fontsize=16)
fig.get_layout_engine().set(rect=(0, 0.13, 1, 0.85))
fig.text(0.5, 0.012,
         'Seed 42; fixed trained weights. Starts every 30 days; final window '
         'shows 2 days. Metrics describe these displayed blocks.',
         ha='center', fontsize=14)
with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
    for suffix in ('pdf', 'svg', 'png'):
        fig.savefig(DEST / f'cyclenet_vs_notebook_sim_test_blocks.{suffix}', dpi=150)
plt.close(fig)
pd.DataFrame(all_rows).to_csv(DEST / 'displayed_predictions.csv', index=False)
metadata = dict(
    start=str(test.index[0].date()), end=str(test.index[-1].date()),
    seed=SEED, forecast_horizon=30, origin_spacing_days=30,
    windows=len(starts), full_windows=9, final_window_displayed_days=2,
    metrics_scope='displayed disjoint blocks, seed 42; not full-origin benchmark metrics',
    checkpoints_verified_against_saved_predictions=True, no_retraining_in_plot=True,
    simulation_training_run=str(RETRAIN),
    summaries=summaries,
)
(DEST / 'plot_metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
print(json.dumps(metadata, indent=2))
