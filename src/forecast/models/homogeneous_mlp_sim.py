"""Scale-equivariant MLP and consistent relative training losses."""
import torch
from torch import nn
from torch.nn import functional as F
from src.forecast.models.mlp_sim_search import FlexibleMLP


class HomogeneousMLP(FlexibleMLP):
    """Enforce F(c*x)=c*F(x) for positive case-count scales c."""

    def __init__(self, config):
        assert config['activation']=='relu'
        assert not config['layer_norm']
        super().__init__(config)
        for module in self.modules():
            if isinstance(module,nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
                module.bias.requires_grad_(False)


def relative_losses(reconstruction, prediction, inputs, target, config):
    """Use dimensionless errors for both real and synthetic windows."""
    level=inputs.abs().mean(dim=1,keepdim=True).clamp(min=1.0)
    error=(prediction-target)/level
    if config['loss']=='mse':
        shape=error.square().mean(dim=1)
    elif config['loss']=='mae':
        shape=error.abs().mean(dim=1)
    else:
        shape=F.smooth_l1_loss(error,torch.zeros_like(error),reduction='none').mean(dim=1)
    floor=(level*config['mape_floor']).clamp(min=1.0)
    percentage=((prediction-target).abs()/target.abs().maximum(floor)).mean(dim=1)
    forecast=(1-config['mape_weight'])*shape+config['mape_weight']*percentage
    reconstruction_loss=((reconstruction-inputs)/level).square().mean(dim=1)
    return forecast+config['reconstruction_weight']*reconstruction_loss
