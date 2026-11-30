"""Ensure robust-search normalization remains input-only and invertible."""
import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd

from scripts.tune_pytorch_sim_robust import Experiment
from src.forecast.models.mlp_sim_search import inverse_forecasts


class RobustScalingTests(unittest.TestCase):
    def test_every_scaler_is_causal_and_round_trips(self):
        exp=Experiment.__new__(Experiment)
        exp.data=SimpleNamespace(
            daily=pd.DataFrame({'active_cases':np.arange(1,201,dtype=float)}),
            train_end=100)
        past=np.array([[10.,20.,30.],[100.,100.,100.]])
        target=np.array([[40.,50.],[90.,80.]])
        for normalizer in ('window','last','fixed','global'):
            for transform in ('standard','log'):
                config=dict(normalizer=normalizer,transform=transform)
                x,y,mean,scale=exp.normalize(past,target,config)
                x2,_,mean2,scale2=exp.normalize(past,target*100,config)
                np.testing.assert_array_equal(x,x2)
                np.testing.assert_array_equal(mean,mean2)
                np.testing.assert_array_equal(scale,scale2)
                np.testing.assert_allclose(inverse_forecasts(y,mean,scale,transform),target,rtol=1e-6)
                exp.data.daily.loc[100:,'active_cases']*=100
                x3,_,mean3,scale3=exp.normalize(past,target,config)
                np.testing.assert_array_equal(x,x3)
                np.testing.assert_array_equal(mean,mean3)
                np.testing.assert_array_equal(scale,scale3)


if __name__=='__main__':
    unittest.main()
