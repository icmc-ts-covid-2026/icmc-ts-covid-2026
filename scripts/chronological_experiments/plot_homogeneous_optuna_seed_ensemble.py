"""Plot frozen search winner beside CycleNet using disjoint test windows."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from threadpoolctl import threadpool_limits

from src.forecast.benchmark_protocol import BenchmarkData
from scripts.tune_pytorch_sim_homogeneous import Experiment
from src.forecast.models.mlp_sim_search import inverse_forecasts, normalize_windows
from src.forecast.models.homogeneous_mlp_sim import HomogeneousMLP as FlexibleMLP

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
result=json.loads((args.output/'latest_result.json').read_text())
release=Path(result['release'])
ensemble_out=release/'seed_ensemble'
ensemble_result=json.loads((ensemble_out/'result.json').read_text())
assert ensemble_result['selected_by_validation']
parent=Path('output/chronological_20261129_213014')
daily=pd.read_csv(parent/'actuals.csv',index_col=0,parse_dates=True)
data=BenchmarkData(daily)
test=daily.iloc[data.development_end:]
starts=list(range(data.development_end,len(daily),30))
config=result['config']
experiment=Experiment(args.output)
models=[]
for seed in (42,43,44):
    model=FlexibleMLP(config)
    model.load_state_dict(torch.load(release/f'{seed}_model.pt',map_location='cpu',weights_only=True))
    model.eval();models.append(model)
torch.set_num_threads(1)


def future(start):
    history=daily.active_cases.iloc[start-config['context']:start].to_numpy()[None,:]
    x,_,mean,scale=experiment.normalize(history,np.zeros((1,30)),config)
    with torch.no_grad():
        decoded=[inverse_forecasts(model(torch.from_numpy(x))[1].numpy(),mean,scale,config['transform'])[0] for model in models]
    return np.mean(decoded,axis=0)


frames=[pd.read_csv(parent/'cyclenet/test/optimized/42_predictions.csv',parse_dates=['origin','date']),
        pd.read_csv(ensemble_out/'predictions.csv',parse_dates=['origin','date'])]
# The final two-day extension must use the exact frozen checkpoint.
last=frames[1].origin.max();start=daily.index.get_loc(last)+1
with threadpool_limits(limits=1):
    np.testing.assert_allclose(future(start),frames[1].loc[frames[1].origin.eq(last)].sort_values('lead').prediction,rtol=1e-5,atol=.05)
    # Retain the original plot's frozen CycleNet extension, already verified.
    old=pd.read_csv(parent/'cyclenet_vs_pytorch_sim_test_blocks/displayed_predictions.csv',parse_dates=['origin','date'])
    fig,axes=plt.subplots(1,2,figsize=(21,9),sharex=True,sharey=True,layout='constrained')
    rows=[];colors=plt.get_cmap('tab10')
    for axis,name,label,frame in zip(axes,['cyclenet','pytorch_mlp_sim'],['CycleNet','PyTorch MLP + Sim'],frames):
        axis.plot(test.index,test.active_cases,color='#222222',linewidth=2.2,zorder=4)
        for number,start in enumerate(starts):
            origin=daily.index[start-1];dates=daily.index[start:min(start+30,len(daily))]
            saved=frame.loc[frame.origin.eq(origin)].sort_values('lead')
            if len(saved)==30:
                prediction=saved.prediction.to_numpy()[:len(dates)]
            elif name=='cyclenet':
                prediction=old.loc[old.model.eq('cyclenet') & old.origin.eq(origin)].sort_values('date').prediction.to_numpy()
            else:
                prediction=future(start)[:len(dates)]
            assert len(prediction)==len(dates)
            axis.axvline(dates[0],color='#cccccc',linestyle=':',linewidth=.7,zorder=0)
            axis.plot(dates,prediction,color=colors(number%10),linewidth=2,zorder=3)
            axis.scatter(dates[0],prediction[0],color=colors(number%10),s=20,zorder=5)
            for lead,(date,value) in enumerate(zip(dates,prediction),1):
                rows.append(dict(model=name,seed=42 if name=='cyclenet' else None,seeds='42' if name=='cyclenet' else '42,43,44',origin=str(origin.date()),date=str(date.date()),lead=lead,actual=float(daily.loc[date,'active_cases']),prediction=float(value)))
        axis.set_title(label,fontsize=23,pad=14)
        axis.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        axis.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        axis.set_xlabel('Date',fontsize=19);axis.tick_params(labelsize=15)
        axis.spines[['top','right']].set_visible(False)
        axis.set_xlim(test.index[0],test.index[-1])
    upper=max(max(r['prediction'] for r in rows),test.active_cases.max())
    axes[0].set_ylim(0,upper*1.08);axes[0].set_ylabel('Active cases',fontsize=19)
    fig.legend(handles=[Line2D([0],[0],color='#222222',linewidth=2.2,label='Observed'),Line2D([0],[0],color=colors(0),linewidth=2,label='30-day forecasts (color changes at each origin)')],loc='lower center',bbox_to_anchor=(.5,.025),ncol=2,frameon=False,fontsize=16)
    fig.get_layout_engine().set(rect=(0,.10,1,.88))
    with plt.rc_context({'pdf.fonttype':42,'ps.fonttype':42}):
        for extension in ('pdf','svg','png'):
            fig.savefig(ensemble_out/f'cyclenet_vs_optuna_seed_ensemble_test_blocks.{extension}',dpi=150)
    plt.close(fig)
    frame=pd.DataFrame(rows)
    assert frame.groupby('model').size().eq(272).all()
    assert frame.groupby('model').date.nunique().eq(272).all()
    frame.to_csv(ensemble_out/'displayed_predictions.csv',index=False)
    print(ensemble_out/'cyclenet_vs_optuna_seed_ensemble_test_blocks.pdf')
