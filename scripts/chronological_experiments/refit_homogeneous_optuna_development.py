"""Refit the validation-frozen Optuna winner on development windows."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from scripts.tune_pytorch_sim_homogeneous import Experiment
from src.forecast.models.homogeneous_mlp_sim import HomogeneousMLP as FlexibleMLP, relative_losses
from src.forecast.benchmark_protocol import digest, metrics, prediction_frame, write_json
from src.forecast.models.mlp_sim_search import normalize_windows

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
result=json.loads((args.output/'latest_result.json').read_text())
parent=Path(result['release'])
frozen=json.loads((parent/'frozen.json').read_text())
config=result['config'];out=parent/'development_refit'
out.mkdir(exist_ok=True)
epochs={r['seed']:r['best_epoch'] for r in frozen['winner']['runs']}
protocol=dict(parent_seal=frozen['sha256'],config=config,epochs=epochs,
              policy=json.loads((args.output/'development_refit_policy.json').read_text()),
              training='train plus validation; epochs fixed before test',seeds=[42,43,44])
write_json(out/'frozen.json',dict(sha256=digest(protocol),protocol=protocol))
experiment=Experiment(args.output);torch.set_num_threads(1)
experiment.data.train_end=experiment.data.development_end
train=experiment.arrays('development',config)
assert len(train['x'])==996
sx,sy=experiment.augmentation(config)
past=experiment.data.windows('development',config['context'])['raw_x']
means=past.mean(axis=1);scales=past.std(axis=1)
rng=np.random.default_rng(42)
chosen=rng.integers(len(past),size=len(sx))
factor=np.exp(rng.uniform(np.log(.1),np.log(3),size=len(sx))) if config['level_jitter'] else np.ones(len(sx))
sm=means[chosen,None]*factor[:,None];ss=scales[chosen,None]*factor[:,None]
sx,sy,_,_=experiment.normalize(np.maximum(sx*ss+sm,0),np.maximum(sy*ss+sm,0),config)
tx=np.concatenate([train['x'],sx]);ty=np.concatenate([train['y'],sy])
centers=np.concatenate([train['mean'],np.zeros((len(sx),1))]).astype('float32')
scales=np.concatenate([train['scale'],np.ones((len(sx),1))]).astype('float32')
flags=np.concatenate([np.ones(len(train['x'])),np.zeros(len(sx))]).astype('float32')
scores=[]
with threadpool_limits(limits=1):
    for seed in (42,43,44):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        model=FlexibleMLP(config)
        loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(ty),torch.from_numpy(centers),torch.from_numpy(scales),torch.from_numpy(flags)),batch_size=config['batch_size'],shuffle=True,num_workers=0)
        cls=torch.optim.AdamW if config['optimizer']=='adamw' else torch.optim.Adam
        optimizer=cls(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        history=[]
        for epoch in range(1,epochs[seed]+1):
            model.train();total=0
            for x,y,center,scale,is_real in loader:
                optimizer.zero_grad(set_to_none=True)
                reconstructed,pred=model(x)
                per_sample=relative_losses(reconstructed,pred,x,y,config)
                weights=torch.where(is_real.bool(),1.0,config['synthetic_weight'])
                loss=(per_sample*weights).mean()
                assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                total+=float(loss.detach())*len(x)
            history.append(dict(epoch=epoch,loss=total/len(tx)))
        torch.save(model.state_dict(),out/f'{seed}_model.pt')
        write_json(out/f'{seed}_training.json',dict(epochs=epochs[seed],training_windows=996,synthetic_windows=len(sx),history=history))
        pred=experiment.prediction(model,experiment.arrays('test',config),config)
        frame=prediction_frame(experiment.data,'test',pred,seed)
        frame.to_csv(out/f'{seed}_predictions.csv',index=False)
        saved=pd.read_csv(out/f'{seed}_predictions.csv')
        score=metrics(saved.actual.to_numpy(),saved.prediction.to_numpy())
        scores.append(dict(seed=seed,**score));print(scores[-1],flush=True)
    summary=dict(config=config,epochs=epochs,release=str(out),
                 validation_mape=result['validation_mape'],per_seed=scores,
                 test={k:float(np.mean([s[k] for s in scores])) for k in ('mae','mape_percent','wape_percent')},
                 training='development refit with validation-frozen epochs',
                 target_achieved=float(np.mean([s['mape_percent'] for s in scores]))<=30,
                 interpretation='previously examined test period; exploratory')
    write_json(out/'result.json',summary)
    print(json.dumps(summary,indent=2))
