"""Resumable validation-only Optuna search for an SIR-augmented MLP."""
import argparse
import copy
import fcntl
import hashlib
import json
import random
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from scripts.benchmark_chronological import environment
from src.forecast.benchmark_protocol import BenchmarkData, digest, metrics, prediction_frame, write_json
from src.forecast.models.mlp_sim_search import FlexibleMLP, normalize_windows, inverse_forecasts
from src.forecast.models.notebook_training import augment_notebook_windows

VERSION = 'mlp-sim-robust-v2'
CONTEXTS = [7, 14, 21, 30, 45, 60]
PARENT = Path('output/chronological_20261129_213014')


def source_digest():
    paths = [Path(__file__), Path('src/forecast/models/mlp_sim_search.py'),
             Path('src/forecast/models/notebook_training.py'),
             Path('src/forecast/benchmark_protocol.py'), Path('uv.lock')]
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def suggest(trial):
    return dict(
        context=trial.suggest_categorical('context', CONTEXTS),
        width=trial.suggest_categorical('width', [32,64,128]),
        normalizer=trial.suggest_categorical('normalizer',['window','last','fixed','global']),
        level_jitter=trial.suggest_categorical('level_jitter',[False,True]),
        depth=trial.suggest_int('depth',1,3),
        activation=trial.suggest_categorical('activation', ['relu','gelu','tanh','silu','sigmoid']),
        dropout=trial.suggest_categorical('dropout', [0.0,0.1,0.2,0.3]),
        layer_norm=trial.suggest_categorical('layer_norm', [False,True]),
        base=trial.suggest_categorical('base', ['direct','last','weekly','trend']),
        skip=trial.suggest_categorical('skip', [False,True]),
        zero_init=trial.suggest_categorical('zero_init', [False,True]),
        transform=trial.suggest_categorical('transform', ['standard','log']),
        learning_rate=trial.suggest_float('learning_rate', 0.0001,0.02,log=True),
        weight_decay=trial.suggest_float('weight_decay', 1e-8,0.01,log=True),
        optimizer=trial.suggest_categorical('optimizer', ['adam','adamw']),
        batch_size=trial.suggest_categorical('batch_size', [32,64,128,256]),
        curves=trial.suggest_categorical('curves', [1000,3000,10000]),
        synthetic_weight=trial.suggest_float('synthetic_weight',0.01,2.0,log=True),
        reconstruction_weight=trial.suggest_float('reconstruction_weight',0.0001,100,log=True),
        mape_weight=trial.suggest_categorical('mape_weight',[0.0,0.5,1.0]),
        loss=trial.suggest_categorical('loss',['mse','mae','huber']),
        max_epochs=250, patience=35,
    )


def point_loss(prediction, target, name):
    if name == 'mse':
        return (prediction-target).square().mean(dim=1)
    if name == 'mae':
        return (prediction-target).abs().mean(dim=1)
    return F.smooth_l1_loss(prediction,target,reduction='none').mean(dim=1)


class Experiment:
    def __init__(self, out, fold='late'):
        self.out = out
        daily = pd.read_csv(PARENT/'actuals.csv',index_col=0,parse_dates=True)
        self.data = BenchmarkData(daily)
        bounds={'early':(450,620),'middle':(650,868),'late':(868,1085)}
        self.data.train_end,self.data.development_end=bounds[fold]
        self.fold=fold
        self.cache = {}
        self.synthetic = {}

    def arrays(self, part, config):
        key = (part,config['context'],config['transform'],config['normalizer'])
        if key not in self.cache:
            windows = self.data.windows(part,config['context'])
            x,y,mean,scale = self.normalize(windows['raw_x'],windows['raw_y'],config)
            self.cache[key] = dict(x=x,y=y,mean=mean,scale=scale,raw_y=windows['raw_y'])
        return self.cache[key]

    def normalize(self, raw_x, raw_y, config):
        x=np.asarray(raw_x,dtype=float);y=np.asarray(raw_y,dtype=float)
        log=config['transform']=='log'
        if log:
            x,y=np.log1p(x),np.log1p(y)
        if config['normalizer']=='window':
            mean=x.mean(axis=1,keepdims=True);scale=x.std(axis=1,keepdims=True)
        elif config['normalizer']=='last':
            mean=x[:,-1:];scale=np.ones_like(mean) if log else np.maximum(np.abs(mean),1)
        elif config['normalizer']=='fixed':
            mean=np.zeros((len(x),1));scale=np.full((len(x),1),1.0 if log else 1000.0)
        else:
            real=self.data.daily.active_cases.iloc[:self.data.train_end].to_numpy(dtype=float)
            if log:
                real=np.log1p(real)
            mean=np.full((len(x),1),real.mean());scale=np.full((len(x),1),real.std())
        scale=np.where(scale>1e-8,scale,1.0)
        return ((x-mean)/scale).astype('float32'),((y-mean)/scale).astype('float32'),mean,scale

    def augmentation(self, config):
        key = (config['context'],config['curves'])
        if key not in self.synthetic:
            folder = self.out/'synthetic'
            folder.mkdir(exist_ok=True)
            path = folder/f'context{key[0]}_curves{key[1]}.npz'
            if path.exists():
                with np.load(path) as saved:
                    sx,sy=saved['x'].copy(),saved['y'].copy()
            else:
                real = self.arrays('train',dict(config,transform='standard'))
                print('Generating SIR cache:',key,flush=True)
                _,sx,sy=augment_notebook_windows(real['x'],real['y'],curves=key[1])
                np.savez_compressed(path,x=sx,y=sy)
            self.synthetic[key]=(sx,sy)
        return self.synthetic[key]

    @staticmethod
    def prediction(model, arrays, config):
        model.eval()
        with torch.no_grad():
            output = np.concatenate([model(torch.from_numpy(arrays['x'][i:i+256]))[1].numpy()
                                     for i in range(0,len(arrays['x']),256)])
        return inverse_forecasts(output,arrays['mean'],arrays['scale'],config['transform'])

    def fit(self, config, seed, folder, trial=None):
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/'result.json').exists():
            return json.loads((folder/'result.json').read_text())
        train=self.arrays('train',config)
        val=self.arrays('validation',config)
        sx,sy=self.augmentation(config)
        # Place SIR shapes at levels sampled strictly from this fold's training past.
        past=self.data.windows('train',config['context'])['raw_x']
        means=past.mean(axis=1);scales=past.std(axis=1)
        rng=np.random.default_rng(42)
        chosen=rng.integers(len(past),size=len(sx))
        factor=np.exp(rng.uniform(np.log(.1),np.log(3),size=len(sx))) if config['level_jitter'] else np.ones(len(sx))
        sm=means[chosen,None]*factor[:,None];ss=scales[chosen,None]*factor[:,None]
        raw_x=np.maximum(sx*ss+sm,0);raw_y=np.maximum(sy*ss+sm,0)
        sx,sy,_,_=self.normalize(raw_x,raw_y,config)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        torch.save(torch.get_rng_state(),folder/'initial_rng.pt')
        model=FlexibleMLP(config)
        nreal=len(train['x'])
        tx=np.concatenate([train['x'],sx]);ty=np.concatenate([train['y'],sy])
        centers=np.concatenate([train['mean'],np.zeros((len(sx),1))]).astype('float32')
        scales=np.concatenate([train['scale'],np.ones((len(sx),1))]).astype('float32')
        flags=np.concatenate([np.ones(nreal),np.zeros(len(sx))]).astype('float32')
        loader=DataLoader(TensorDataset(torch.from_numpy(tx),torch.from_numpy(ty),
                         torch.from_numpy(centers),torch.from_numpy(scales),torch.from_numpy(flags)),
                         batch_size=config['batch_size'],shuffle=True,num_workers=0)
        optimizer_cls=torch.optim.AdamW if config['optimizer']=='adamw' else torch.optim.Adam
        optimizer=optimizer_cls(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        best=float('inf');best_epoch=0;stale=0;state=None;history=[]
        started=time.monotonic()
        for epoch in range(1,config['max_epochs']+1):
            model.train();total=0
            for x,y,center,scale,is_real in loader:
                optimizer.zero_grad(set_to_none=True)
                reconstruction,pred=model(x)
                forecast_loss=point_loss(pred,y,config['loss'])
                if config['mape_weight']:
                    raw_pred=pred*scale+center
                    raw_target=y*scale+center
                    if config['transform']=='log':
                        raw_pred=torch.expm1(raw_pred.clamp(-20,20))
                        raw_target=torch.expm1(raw_target.clamp(-20,20))
                    percentage=((raw_pred-raw_target).abs()/raw_target.abs().clamp(min=1)).mean(dim=1)
                    real_loss=(1-config['mape_weight'])*forecast_loss+config['mape_weight']*percentage
                    forecast_loss=torch.where(is_real.bool(),real_loss,forecast_loss)
                per_sample=forecast_loss+config['reconstruction_weight']*point_loss(reconstruction,x,'mse')
                weights=torch.where(is_real.bool(),1.0,config['synthetic_weight'])
                loss=(per_sample*weights).mean()
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite training loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                optimizer.step();total+=float(loss.detach())*len(x)
            predicted=self.prediction(model,val,config)
            score=metrics(val['raw_y'],predicted)['mape_percent']
            history.append(dict(epoch=epoch,loss=total/len(tx),validation_mape=score))
            if score<best:
                best=score;best_epoch=epoch;state=copy.deepcopy(model.state_dict());stale=0
            else:
                stale+=1
            if trial is not None:
                trial.report(best,epoch)
                if trial.should_prune():
                    write_json(folder/'pruned.json',dict(epoch=epoch,best_validation_mape=best))
                    raise optuna.TrialPruned()
            if stale>=config['patience']:
                break
        model.load_state_dict(state)
        torch.save(model.state_dict(),folder/'model.pt')
        pd.DataFrame(history).to_csv(folder/'training.csv',index=False)
        prediction=self.prediction(model,val,config)
        frame=prediction_frame(self.data,'validation',prediction,seed)
        frame.to_csv(folder/'validation_predictions.csv',index=False)
        result=dict(config=config,seed=seed,best_epoch=best_epoch,epochs_run=epoch,
                    validation=metrics(val['raw_y'],prediction),synthetic_windows=len(sx),
                    seconds=time.monotonic()-started)
        write_json(folder/'result.json',result)
        return result


def presets():
    base=dict(context=14,width=64,depth=1,activation='relu',dropout=0.0,
              layer_norm=False,base='direct',skip=False,zero_init=False,
              transform='standard',normalizer='fixed',level_jitter=True,
              learning_rate=.007,weight_decay=.0001,optimizer='adam',
              batch_size=64,curves=1000,synthetic_weight=.01,
              reconstruction_weight=.0001,mape_weight=0.0,loss='mse')
    return [dict(base,**change) for change in (
        {},dict(context=7),dict(context=21),dict(context=30),
        dict(context=14,mape_weight=1.0,loss='huber'),
        dict(context=14,base='last',mape_weight=1.0,loss='huber'),
        dict(context=14,normalizer='last',mape_weight=1.0,loss='huber'),
        dict(context=30,normalizer='last',transform='log',mape_weight=1.0,loss='huber'),
        dict(context=60,normalizer='window',transform='log',mape_weight=1.0,loss='huber'),
        dict(context=30,normalizer='global',mape_weight=1.0,loss='huber'),
    )]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--trials',type=int,default=200)
    parser.add_argument('--stage',choices=['tune','evaluate','all'],default='all')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'runner.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    experiments=[Experiment(args.output,fold) for fold in ('early','middle','late')]
    experiment=experiments[-1]
    manifest=dict(version=VERSION,source_sha256=source_digest(),environment=environment(),
                  actuals_sha256=hashlib.sha256((PARENT/'actuals.csv').read_bytes()).hexdigest(),
                  split=experiment.data.description(),contexts=CONTEXTS,horizon=30,
                  objective='three causal folds: mean validation MAPE plus 0.25 population SD',seeds=[42,43,44],
                  folds=[dict(train_end=e.data.train_end,validation_end=e.data.development_end) for e in experiments],
                  augmentation='notebook SIR shapes; input levels sampled from each fold training past only',
                  initial_trial_budget=200,pruning='median after epoch 35; failed trials do not satisfy budget',
                  test_interpretation='previously examined; exploratory comparison',
                  final_training='restore train-only validation-selected checkpoint; no development refit')
    path=args.output/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text())==manifest,'Incompatible study; use new directory'
    else:
        write_json(path,manifest)
    storage=optuna.storages.RDBStorage('sqlite:///'+(args.output/'optuna.db').resolve().as_posix())
    study=optuna.create_study(study_name=VERSION,storage=storage,direction='minimize',
        load_if_exists=True,sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=35,multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=15,n_warmup_steps=35,interval_steps=5))
    for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number,state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        for p in presets():
            study.enqueue_trial(p)
    def objective(trial):
        config=suggest(trial)
        trial.set_user_attr('config',config)
        completed={digest(t.user_attrs['config']) for t in study.trials if t.state==optuna.trial.TrialState.COMPLETE}
        if digest(config) in completed:
            raise optuna.TrialPruned('duplicate')
        runs=[]
        for index,fold in enumerate(experiments):
            run=fold.fit(config,42,args.output/'trials'/str(trial.number)/fold.fold,trial if index==0 else None)
            runs.append(run)
            trial.set_user_attr('fold_validation_mapes',[r['validation']['mape_percent'] for r in runs])
        values=[r['validation']['mape_percent'] for r in runs]
        score=float(np.mean(values)+.25*np.std(values))
        trial.set_user_attr('best_epoch',runs[-1]['best_epoch'])
        trial.set_user_attr('synthetic_windows',runs[-1]['synthetic_windows'])
        return score
    with threadpool_limits(limits=1):
        if args.stage in ('tune','all'):
            existing=len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,optuna.trial.TrialState.PRUNED)))
            while existing < args.trials:
                study.optimize(objective,n_trials=1,catch=(ValueError,RuntimeError))
                existing=len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,optuna.trial.TrialState.PRUNED)))
                failures=len(study.get_trials(states=(optuna.trial.TrialState.FAIL,)))
                if failures > max(30,args.trials):
                    raise RuntimeError('Repeated fit failures; inspect the study before continuing.')
                write_json(args.output/'progress.json',dict(
                    completed=len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))),
                    pruned=len(study.get_trials(states=(optuna.trial.TrialState.PRUNED,))),
                    failed=len(study.get_trials(states=(optuna.trial.TrialState.FAIL,))),
                    best_validation_objective=study.best_value if any(t.state==optuna.trial.TrialState.COMPLETE for t in study.trials) else None))
            study.trials_dataframe().to_csv(args.output/'trials.csv',index=False)
        if args.stage in ('evaluate','all'):
            candidates=sorted(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)),key=lambda t:t.value)[:3]
            if not candidates:
                raise ValueError('No completed trials')
            finalists=[]
            for candidate in candidates:
                config=candidate.user_attrs['config'];key=digest(config)
                runs=[];seed_scores=[];fold_scores=[]
                for seed in (42,43,44):
                    current=[fold.fit(config,seed,args.output/'finalists'/key/str(seed)/fold.fold) for fold in experiments]
                    scores=[r['validation']['mape_percent'] for r in current]
                    seed_scores.append(float(np.mean(scores)+.25*np.std(scores)))
                    fold_scores.append(dict(seed=seed,mapes=scores))
                    runs.append(current[-1])
                finalists.append(dict(config=config,key=key,runs=runs,fold_scores=fold_scores,
                    validation_mape=float(np.mean(seed_scores))))
            winner=min(finalists,key=lambda x:x['validation_mape'])
            seal=digest(dict(protocol=manifest,winner=winner))
            release=args.output/'releases'/seal
            release.mkdir(parents=True,exist_ok=True)
            write_json(release/'frozen.json',dict(sha256=seal,winner=winner,finalists=finalists))
            scores=[]
            for seed in (42,43,44):
                config=winner['config'];folder=args.output/'finalists'/winner['key']/str(seed)/'late'
                model=FlexibleMLP(config)
                model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
                predicted=experiment.prediction(model,experiment.arrays('test',config),config)
                frame=prediction_frame(experiment.data,'test',predicted,seed)
                frame.to_csv(release/f'{seed}_predictions.csv',index=False)
                # Saved predictions, not rounded table entries, determine metrics.
                restored=pd.read_csv(release/f'{seed}_predictions.csv')
                score=metrics(restored.actual.to_numpy(),restored.prediction.to_numpy())
                scores.append(dict(seed=seed,**score))
                torch.save(model.state_dict(),release/f'{seed}_model.pt')
            result=dict(validation_mape=winner['validation_mape'],config=winner['config'],
                        test={key:float(np.mean([s[key] for s in scores])) for key in ('mae','mape_percent','wape_percent')},
                        per_seed=scores,release=str(release),target_mape=30,
                        target_achieved=float(np.mean([s['mape_percent'] for s in scores]))<=30,
                        interpretation=manifest['test_interpretation'])
            write_json(release/'result.json',result)
            write_json(args.output/'latest_result.json',result)
            print(json.dumps(result,indent=2),flush=True)
    storage.remove_session();storage.engine.dispose()


if __name__=='__main__':
    main()
