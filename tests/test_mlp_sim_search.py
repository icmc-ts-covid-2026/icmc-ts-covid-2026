"""Small fixtures for the exploratory MLP and its causal preprocessing."""
import unittest
import numpy as np
import torch
from src.forecast.models.mlp_sim_search import (
    FlexibleMLP, inverse_forecasts, normalize_windows,
)


class MlpSimSearchTests(unittest.TestCase):
    def test_scalers_depend_only_on_the_input(self):
        past=np.array([[1.,2.,3.,4.],[10.,10.,10.,10.]])
        future=np.array([[5.,6.],[10.,12.]])
        for transform in ('standard','log'):
            x,y,mean,scale=normalize_windows(past,future,transform)
            x2,_,mean2,scale2=normalize_windows(past,future*100,transform)
            np.testing.assert_array_equal(x,x2)
            np.testing.assert_array_equal(mean,mean2)
            np.testing.assert_array_equal(scale,scale2)
            np.testing.assert_allclose(inverse_forecasts(y,mean,scale,transform),future,rtol=1e-6)
            self.assertTrue(np.isfinite(x).all())

    def test_zero_initialized_residual_has_the_declared_baseline(self):
        x=torch.arange(28,dtype=torch.float32).reshape(2,14)
        config=dict(context=14,width=8,depth=2,activation='silu',dropout=0,
                    layer_norm=False,base='last',skip=True,zero_init=True)
        for base in ('direct','last','weekly','trend'):
            model=FlexibleMLP(dict(config,base=base))
            reconstruction,future=model(x)
            self.assertEqual(reconstruction.shape,(2,14))
            self.assertEqual(future.shape,(2,30))
            self.assertTrue(torch.isfinite(future).all())
            if base=='direct':
                torch.testing.assert_close(future,torch.zeros(2,30))
            if base=='last':
                torch.testing.assert_close(future,x[:,-1:].expand(-1,30))
            loss=(future-torch.ones_like(future)).square().mean()
            loss.backward()
            self.assertTrue(torch.isfinite(model.head.weight.grad).all())

    def test_every_activation_produces_thirty_forecast_leads(self):
        for activation in ('relu','gelu','tanh','silu','sigmoid'):
            config=dict(context=7,width=8,depth=1,activation=activation,
                        dropout=0.1,layer_norm=True,base='trend',skip=False,
                        zero_init=False)
            reconstruction,future=FlexibleMLP(config)(torch.randn(3,7))
            self.assertEqual(reconstruction.shape,(3,7))
            self.assertEqual(future.shape,(3,30))
            self.assertTrue(torch.isfinite(future).all())


if __name__=='__main__':
    unittest.main()
