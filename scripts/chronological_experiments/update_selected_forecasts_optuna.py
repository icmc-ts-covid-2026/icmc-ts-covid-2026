"""Render a derived comparison with the validation-selected MLP ensemble."""
import inspect
import json
import shutil
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from scripts.benchmark_chronological import validate_frozen
from src.forecast import benchmark_report as plots

original = Path('output/chronological_20261129_213014')
study = Path('output/mlp_sim_homogeneous_optuna_20261130_112800')
result = json.loads((study/'latest_result.json').read_text())
release = Path(result['release'])
assert json.loads((release/'audit.json').read_text())['passed']
assert json.loads((release/'variants_audit.json').read_text())['passed']
dest = study/'updated_comparison'
dest.mkdir(exist_ok=True)
selections = validate_frozen(original)
models = tuple(n for n in plots.MODELS if n != 'sklearn_mlp')
selected = {n: plots.load_frames(original, n, selections[n]['selected']) for n in models}
ensemble = pd.read_csv(release/'seed_ensemble/predictions.csv', parse_dates=['origin','date'])
assert len(ensemble)==7290 and ensemble.origin.nunique()==243
pd.testing.assert_frame_equal(selected['pytorch_mlp_sim'][0][['origin','date','lead','actual']],ensemble[['origin','date','lead','actual']])
selected['pytorch_mlp_sim'] = [ensemble]
error = np.abs(ensemble.actual-ensemble.prediction)
mae = float(error.mean())
mape = float((error/np.maximum(np.abs(ensemble.actual),1)).mean()*100)
table = pd.read_csv(original/'comparison.csv')
table = table.loc[table.model.isin(models)].copy()
index = table.model.eq('pytorch_mlp_sim')
table.loc[index,'mae'] = mae
table.loc[index,'mape_percent'] = mape
table.loc[index,'context_days'] = 45
table.loc[index,'configuration'] = 'validation_selected_three_seed_optuna_ensemble'
table.loc[index,'seed_mape_std'] = np.nan
table.to_csv(dest/'comparison.csv',index=False)
labels = dict(plots.LABELS)
labels['sklearn_mlp_reconstruction'] = 'sklearn MLP'
source = inspect.getsource(plots.overlay)
source = source.replace('origin = origins[len(origins) // 2]', "origin = pd.Timestamp('2023-05-31')")
source = source.replace('bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=18','bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=18, frameon=False')
source = source.replace('Curves: seed 42. Boxes: full-test MAPE averaged over seeds.', 'MLP + Sim: three-seed ensemble; others: seed 42. Boxes: full-test MAPE.')
# Retain only the requested model's endpoint annotation and omit footer.
start = source.index('    axis.text(')
end = source.index('    axis.legend(', start)
source = source[:start] + source[end:]
source = source.replace(
    '    for (value, name, color), y in zip(endpoints, positions):\n',
    '    for (value, name, color), y in zip(endpoints, positions):\n'
    '        if name != "pytorch_mlp_sim":\n'
    '            continue\n'
)
annotation_start = source.index('        axis.annotate(')
text_end = source.index('            xy=(end, value),', annotation_start)
source = (source[:annotation_start] +
          '        axis.annotate(\n'
          '            f"PyTorch MLP + SIM\\nMAPE {scores[name]:.2f}% — Best",\n' +
          source[text_end:])
source = source.replace(
    '            xytext=(end + pd.Timedelta(days=1.4), y),',
    '            xytext=(0.992, 0.19), textcoords="axes fraction", ha="right",'
)
namespace = dict(vars(plots), MODELS=models, LABELS=labels)
exec(compile(source,__file__,'exec'),namespace)
daily = pd.read_csv(original/'actuals.csv',index_col=0,parse_dates=True)
namespace['overlay'](SimpleNamespace(daily=daily),dest,selected,table.to_dict('records'))
# Use the original table format and recompute rankings separately per metric.
rankings = {k: sorted(set(round(float(v),2) for v in table[k]))[:3] for k in ('mae','mape_percent')}
def cell(row,key):
    value=round(float(row[key]),2)
    text=f'{value:.2f}'
    rank=rankings[key].index(value)+1 if value in rankings[key] else 4
    if rank in (1,3): text=r'\underline{'+text+'}'
    if rank in (1,2): text=r'\textbf{'+text+'}'
    return text
lines=[r'\begin{table}[h]',r'\centering',r'\caption{Formatting indicates \textbf{\underline{best}}, \textbf{second}, and \underline{third} scores. PyTorch MLP + Sim uses the validation-selected three-seed Optuna ensemble; results are exploratory.}',r'\label{tab:notebook-comparison}',r'\begin{tabular}{lcc}',r'\toprule',r'Model & MAE & MAPE (\%) \\',r'\midrule']
for row in table.to_dict('records'):
    lines.append(labels[row['model']]+' & '+cell(row,'mae')+' & '+cell(row,'mape_percent')+r' \\')
lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
(dest/'comparison.tex').write_text('\n'.join(lines)+'\n')
metadata=dict(origin='2023-05-31',history_start='2023-05-02',forecast_start='2023-06-01',forecast_end='2023-06-30',horizon=30,mlp_sim_source=str(release/'seed_ensemble'),mlp_sim_aggregation='equal-weight predictions across seeds 42,43,44',other_curves='seed 42',scores='full 243-origin test; other stochastic scores average independent fits',test_interpretation='previously examined; exploratory',original_benchmark_metrics_unchanged=True)
(dest/'figure.json').write_text(json.dumps(metadata,indent=2)+'\n')
backup=original/'plot_versions'/('before_optuna_update_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
backup.mkdir(parents=True)
for name in ('selected_forecasts_21x9.pdf','selected_forecasts_21x9.svg','selected_forecasts_21x9.png','figure.json'):
    shutil.copy2(original/name,backup/name)
    shutil.copy2(dest/name,original/name)
print(dest)
print((dest/'comparison.tex').read_text())
