"""Select equal-weight seed aggregation on validation, then score test."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.forecast.benchmark_protocol import digest, write_json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
root=args.output
policy=json.loads((root/'ensemble_policy.json').read_text())
# Locate the released configuration; ignore all stored test scores here.
location=json.loads((root/'latest_result.json').read_text())['release']
release=Path(location)
frozen=json.loads((release/'frozen.json').read_text())
key=frozen['winner']['key']
values=[]
for fold in ('early','middle','late'):
    frames=[pd.read_csv(root/'finalists'/key/str(seed)/fold/'validation_predictions.csv').sort_values(['origin','lead']).reset_index(drop=True) for seed in (42,43,44)]
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frames[0][['origin','date','lead','actual']],frame[['origin','date','lead','actual']])
    prediction=np.mean([f.prediction.to_numpy() for f in frames],axis=0)
    actual=frames[0].actual.to_numpy()
    values.append(float((np.abs(actual-prediction)/np.maximum(np.abs(actual),1)).mean()*100))
objective=float(np.mean(values)+.25*np.std(values))
selected=objective<frozen['winner']['validation_mape']
out=release/'seed_ensemble'
out.mkdir(exist_ok=True)
decision=dict(parent_seal=frozen['sha256'],policy=policy,
              weights={'42':1/3,'43':1/3,'44':1/3},fold_mapes=values,
              validation_objective=objective,
              individual_fit_validation_objective=frozen['winner']['validation_mape'],
              selected_by_validation=selected)
write_json(out/'frozen_aggregation.json',dict(sha256=digest(decision),decision=decision))
# Only after freezing the validation decision, load the test predictions.
frames=[pd.read_csv(release/f'{seed}_predictions.csv').sort_values(['origin','lead']).reset_index(drop=True) for seed in (42,43,44)]
for frame in frames[1:]:
    pd.testing.assert_frame_equal(frames[0][['origin','date','lead','actual']],frame[['origin','date','lead','actual']])
frame=frames[0][['origin','date','lead','actual']].copy()
frame['prediction']=np.mean([f.prediction.to_numpy() for f in frames],axis=0)
frame['model']='equal_weight_three_seed_MLP_sim_ensemble'
assert len(frame)==7290 and frame.origin.nunique()==243
frame.to_csv(out/'predictions.csv',index=False)
saved=pd.read_csv(out/'predictions.csv')
errors=np.abs(saved.actual-saved.prediction)
metrics=dict(mae=float(errors.mean()),mape_percent=float((errors/np.maximum(np.abs(saved.actual),1)).mean()*100),wape_percent=float(errors.sum()/max(np.abs(saved.actual).sum(),1)*100))
result=dict(model='PyTorch MLP + Sim, three-seed prediction ensemble',
            selected_by_validation=selected,validation_objective=objective,
            test=metrics,target_achieved=bool(selected and metrics['mape_percent']<=30),
            output=str(out),test_interpretation='previously examined; exploratory',
            aggregation='average predictions, not average individual-fit scores')
write_json(out/'result.json',result)
print(json.dumps(result,indent=2))
