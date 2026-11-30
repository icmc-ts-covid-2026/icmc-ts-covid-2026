"""Independently verify the frozen Optuna winner and saved test metrics."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from scripts.tune_pytorch_sim_homogeneous import Experiment, source_digest
from src.forecast.benchmark_protocol import digest
from src.forecast.models.homogeneous_mlp_sim import HomogeneousMLP as FlexibleMLP

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
out=args.output
result=json.loads((out/'latest_result.json').read_text())
release=Path(result['release'])
manifest=json.loads((out/'protocol.json').read_text())
assert source_digest()==manifest['source_sha256']
assert hashlib.sha256(Path('output/chronological_20261129_213014/actuals.csv').read_bytes()).hexdigest()==manifest['actuals_sha256']
frozen=json.loads((release/'frozen.json').read_text())
assert frozen['sha256']==digest(dict(protocol=manifest,winner=frozen['winner']))
assert frozen['winner']['validation_mape']==min(f['validation_mape'] for f in frozen['finalists'])
assert manifest['objective']=='three causal folds: mean validation MAPE plus 0.25 population SD'
assert manifest['horizon']==30
study=optuna.load_study(study_name='mlp-sim-homogeneous-v3',storage='sqlite:///'+(out/'optuna.db').resolve().as_posix())
counts={state.name:sum(t.state==state for t in study.trials) for state in optuna.trial.TrialState}
assert counts['COMPLETE']+counts['PRUNED']>=100
reference=pd.read_csv('output/chronological_20261129_213014/cyclenet/test/optimized/42_predictions.csv')
reference=reference.sort_values(['origin','lead']).reset_index(drop=True)
keys=['origin','date','lead','actual']
experiment=Experiment(out)
torch.set_num_threads(1)
rows=[];losses=[]
with threadpool_limits(limits=1):
    for seed in (42,43,44):
        frame=pd.read_csv(release/f'{seed}_predictions.csv').sort_values(['origin','lead']).reset_index(drop=True)
        assert len(frame)==7290 and frame.origin.nunique()==243
        assert frame.seed.eq(seed).all()
        assert frame.groupby('origin').lead.apply(list).apply(lambda v:v==list(range(1,31))).all()
        pd.testing.assert_frame_equal(reference[keys],frame[keys])
        assert np.isfinite(frame.prediction).all() and frame.prediction.ge(0).all()
        actual,pred=frame.actual.to_numpy(),frame.prediction.to_numpy()
        error=np.abs(actual-pred)
        scores=dict(mae=float(error.mean()),mape_percent=float((error/np.maximum(np.abs(actual),1)).mean()*100),wape_percent=float(error.sum()/max(np.abs(actual).sum(),1)*100))
        stored=next(r for r in result['per_seed'] if r['seed']==seed)
        for name,value in scores.items():
            np.testing.assert_allclose(value,stored[name],rtol=1e-12,atol=1e-9)
        model=FlexibleMLP(result['config'])
        model.load_state_dict(torch.load(release/f'{seed}_model.pt',map_location='cpu',weights_only=True))
        assert result['config']['activation']=='relu'
        assert result['config']['normalizer']=='fixed'
        assert result['config']['transform']=='standard'
        for name,parameter in model.named_parameters():
            if name.endswith('bias'):
                assert torch.count_nonzero(parameter).item()==0,name
        model.eval()
        probe=torch.linspace(100,200,result['config']['context']).repeat(2,1)
        with torch.no_grad():
            original=model(probe)[1]
            scaled=model(probe*.1)[1]
        torch.testing.assert_close(scaled,original*.1,rtol=1e-5,atol=.001)
        reloaded=experiment.prediction(model,experiment.arrays('test',result['config']),result['config'])
        np.testing.assert_allclose(reloaded.ravel(),pred,rtol=1e-10,atol=1e-8)
        validation_folder=out/'finalists'/frozen['winner']['key']/str(seed)/'late'
        validation=pd.read_csv(validation_folder/'validation_predictions.csv')
        validation_mape=float((np.abs(validation.actual-validation.prediction)/np.maximum(np.abs(validation.actual),1)).mean()*100)
        training=json.loads((validation_folder/'result.json').read_text())
        assert training['synthetic_windows']>0
        assert training['config']['synthetic_weight']>0
        np.testing.assert_allclose(validation_mape,training['validation']['mape_percent'],rtol=1e-12)
        rows.append(dict(seed=seed,validation_mape=validation_mape,**scores))
        losses.append((error/np.maximum(np.abs(actual),1)*100).reshape(243,30).mean(axis=1))
    risk_scores=[]
    for seed in (42,43,44):
        fold_mapes=[]
        for fold in ('early','middle','late'):
            path=out/'finalists'/frozen['winner']['key']/str(seed)/fold
            frame=pd.read_csv(path/'validation_predictions.csv')
            fold_mape=float((np.abs(frame.actual-frame.prediction)/np.maximum(np.abs(frame.actual),1)).mean()*100)
            stored=json.loads((path/'result.json').read_text())
            np.testing.assert_allclose(fold_mape,stored['validation']['mape_percent'],rtol=1e-12)
            assert stored['synthetic_windows']>0
            fold_mapes.append(fold_mape)
        risk_scores.append(float(np.mean(fold_mapes)+.25*np.std(fold_mapes)))
    np.testing.assert_allclose(np.mean(risk_scores),result['validation_mape'],rtol=1e-12)
    for name in ('mae','mape_percent','wape_percent'):
        np.testing.assert_allclose(np.mean([r[name] for r in rows]),result['test'][name],rtol=1e-12)
    assert result['target_achieved']==(result['test']['mape_percent']<=30)
    pd.DataFrame(rows).to_csv(release/'independently_recomputed_metrics.csv',index=False)
    reference_losses=[]
    for seed in (42,43,44):
        f=pd.read_csv(f'output/chronological_20261129_213014/cyclenet/test/optimized/{seed}_predictions.csv').sort_values(['origin','lead'])
        reference_losses.append((np.abs(f.actual-f.prediction)/np.maximum(np.abs(f.actual),1)*100).to_numpy().reshape(243,30).mean(axis=1))
    delta=np.mean(losses,axis=0)-np.mean(reference_losses,axis=0)
    rng=np.random.default_rng(42)
    starts=rng.integers(243,size=(2000,9))
    indices=((starts[:,:,None]+np.arange(30))%243).reshape(2000,-1)[:,:243]
    interval=np.quantile(delta[indices].mean(axis=1),[.025,.975])
    audit=dict(passed=True,origins=243,leads=30,seeds=[42,43,44],trial_counts=counts,
        winner_selected_by_three_fold_validation_risk=True,metrics_independently_recomputed=True,
        saved_weights_reproduce_predictions=True,synthetic_training_verified=True,positive_scale_equivariance_verified=True,
        mean_test_mape=result['test']['mape_percent'],target_achieved=result['target_achieved'],
        test_mape_seed_sd=float(np.std([r['mape_percent'] for r in rows],ddof=1)),
        mape_difference_vs_cyclenet=float(delta.mean()),paired_95pct_interval=interval.tolist(),
        interval_note='2000 circular 30-origin blocks; conditional on fitted seeds; previously examined test period')
    (release/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
