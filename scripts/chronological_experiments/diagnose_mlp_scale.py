import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from scripts.tune_pytorch_sim_robust import Experiment
from src.forecast.models.mlp_sim_search import FlexibleMLP
from src.forecast.benchmark_protocol import metrics
root=Path(Path('output/chronological_setup/robust_optuna_directory.txt').read_text().strip())
r=json.loads((root/'latest_result.json').read_text());config=r['config']
assert config['normalizer']=='fixed' and config['transform']=='standard'
model=FlexibleMLP(config);model.load_state_dict(torch.load(Path(r['release'])/'42_model.pt',map_location='cpu',weights_only=True))
exp=Experiment(root);arrays=exp.arrays('validation',config)
torch.set_num_threads(1)
with threadpool_limits(limits=1):
 base=exp.prediction(model,arrays,config)
 for factor in (.1,.3,1.0,3.0):
  changed=dict(arrays,x=arrays['x']*factor,raw_y=arrays['raw_y']*factor)
  predicted=exp.prediction(model,changed,config)
  print(dict(factor=factor,mape=metrics(changed['raw_y'],predicted)['mape_percent'],mean_nonproportional_offset_cases=float(np.mean(predicted-base*factor))),flush=True)
