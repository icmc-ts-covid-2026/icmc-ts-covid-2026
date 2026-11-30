"""Fit one forecast damping parameter on causal validation predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.forecast.benchmark_protocol import digest, write_json

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();root=args.output
policy=json.loads((root/'calibration_policy.json').read_text())
release=Path(json.loads((root/'latest_result.json').read_text())['release'])
frozen=json.loads((release/'frozen.json').read_text())
key=frozen['winner']['key']
daily=pd.read_csv('output/chronological_20261129_213014/actuals.csv',index_col=0,parse_dates=True)
fold_data=[]
for fold in ('early','middle','late'):
    frames=[pd.read_csv(root/'finalists'/key/str(seed)/fold/'validation_predictions.csv').sort_values(['origin','lead']).reset_index(drop=True) for seed in (42,43,44)]
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frames[0][['origin','date','lead','actual']],frame[['origin','date','lead','actual']])
    prediction=np.mean([f.prediction.to_numpy() for f in frames],axis=0)
    actual=frames[0].actual.to_numpy()
    baseline=daily.active_cases.reindex(pd.to_datetime(frames[0].origin)).to_numpy()
    assert np.isfinite(baseline).all()
    fold_data.append((actual,prediction,baseline))
candidates=[]
for damping in policy['lambda_grid']:
    scores=[]
    for actual,prediction,baseline in fold_data:
        values=baseline+damping*(prediction-baseline)
        scores.append(float((np.abs(actual-values)/np.maximum(np.abs(actual),1)).mean()*100))
    candidates.append(dict(damping=damping,fold_mapes=scores,objective=float(np.mean(scores)+.25*np.std(scores))))
best=min(candidates,key=lambda v:(v['objective'],-v['damping']))
out=release/'calibrated_ensemble';out.mkdir(exist_ok=True)
decision=dict(parent_seal=frozen['sha256'],policy=policy,selected=best,candidates=candidates)
write_json(out/'frozen_calibration.json',dict(sha256=digest(decision),decision=decision))
# Test predictions are read only after the complete calibration decision is saved.
frames=[pd.read_csv(release/f'{seed}_predictions.csv').sort_values(['origin','lead']).reset_index(drop=True) for seed in (42,43,44)]
for frame in frames[1:]:
    pd.testing.assert_frame_equal(frames[0][['origin','date','lead','actual']],frame[['origin','date','lead','actual']])
frame=frames[0][['origin','date','lead','actual']].copy()
baseline=daily.active_cases.reindex(pd.to_datetime(frame.origin)).to_numpy()
prediction=np.mean([f.prediction.to_numpy() for f in frames],axis=0)
frame['prediction']=baseline+best['damping']*(prediction-baseline)
assert len(frame)==7290 and frame.origin.nunique()==243
assert frame.prediction.ge(0).all()
frame.to_csv(out/'predictions.csv',index=False)
saved=pd.read_csv(out/'predictions.csv');error=np.abs(saved.actual-saved.prediction)
score=dict(mae=float(error.mean()),mape_percent=float((error/np.maximum(np.abs(saved.actual),1)).mean()*100),wape_percent=float(error.sum()/max(np.abs(saved.actual).sum(),1)*100))
result=dict(model='PyTorch MLP + Sim, validation-calibrated three-seed ensemble',
            damping=best['damping'],validation_objective=best['objective'],
            test=score,target_achieved=bool(best['damping']>0 and score['mape_percent']<=30),
            output=str(out),selection='three-fold validation only',
            test_interpretation='previously examined; exploratory')
write_json(out/'result.json',result);print(json.dumps(result,indent=2))
