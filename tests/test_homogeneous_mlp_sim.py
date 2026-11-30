"""Scale invariance protects extrapolation to lower case levels."""
import unittest
import torch
from src.forecast.models.homogeneous_mlp_sim import HomogeneousMLP, relative_losses


class HomogeneousTests(unittest.TestCase):
    def test_forecasts_and_reconstruction_scale_with_cases(self):
        torch.manual_seed(42)
        config=dict(context=14,width=16,depth=2,activation='relu',
                    dropout=0.0,layer_norm=False,base='weekly',skip=True,
                    zero_init=False)
        model=HomogeneousMLP(config).eval()
        x=torch.rand(5,14)*100+50
        reconstruction,future=model(x)
        for factor in (.1,.3,3.0,10.0):
            r2,f2=model(x*factor)
            torch.testing.assert_close(r2,reconstruction*factor,rtol=1e-5,atol=.001)
            torch.testing.assert_close(f2,future*factor,rtol=1e-5,atol=.001)
        zero=model(torch.zeros_like(x))[1]
        torch.testing.assert_close(zero,torch.zeros_like(zero))

    def test_relative_losses_have_consistent_scale(self):
        config=dict(loss='huber',mape_floor=.05,mape_weight=.5,
                    reconstruction_weight=.01)
        x=torch.full((2,14),100.0);y=torch.full((2,30),120.0)
        reconstruction=x+10;future=y-20
        loss=relative_losses(reconstruction,future,x,y,config)
        for factor in (.1,.3,3.0):
            scaled=relative_losses(reconstruction*factor,future*factor,x*factor,y*factor,config)
            torch.testing.assert_close(loss,scaled)


if __name__=='__main__':
    unittest.main()
