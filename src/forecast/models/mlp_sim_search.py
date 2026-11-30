"""Flexible feed-forward SIR-augmented model for exploratory tuning."""
import numpy as np
import torch
from torch import nn


class FlexibleMLP(nn.Module):
    """Reconstruct inputs and forecast with optional residual baselines."""

    def __init__(self, config):
        super().__init__()
        self.context = config['context']
        self.base = config['base']
        self.skip = config['skip']
        activations = dict(relu=nn.ReLU, gelu=nn.GELU, tanh=nn.Tanh,
                           silu=nn.SiLU, sigmoid=nn.Sigmoid)
        layers = []
        previous = self.context
        for _ in range(config['depth']):
            layers.append(nn.Linear(previous, config['width']))
            if config['layer_norm']:
                layers.append(nn.LayerNorm(config['width']))
            layers.append(activations[config['activation']]())
            if config['dropout']:
                layers.append(nn.Dropout(config['dropout']))
            previous = config['width']
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(previous, self.context + 30)
        self.linear = nn.Linear(self.context, 30, bias=False) if self.skip else None
        if config['zero_init']:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
            if self.linear is not None:
                nn.init.zeros_(self.linear.weight)

    def forward(self, x):
        output = self.head(self.body(x))
        reconstruction, future = output[:, :self.context], output[:, self.context:]
        if self.linear is not None:
            future = future + self.linear(x)
        if self.base == 'last':
            future = future + x[:, -1:]
        elif self.base == 'weekly':
            future = future + x[:, -7:].mean(dim=1, keepdim=True)
        elif self.base == 'trend':
            recent = x[:, -7:].mean(dim=1, keepdim=True)
            older = x[:, -14:-7].mean(dim=1, keepdim=True) if self.context >= 14 else x[:, :1]
            slope = (recent - older) / 7
            lead = torch.arange(1, 31, device=x.device)[None, :]
            future = future + recent + slope * lead * 0.5
        return reconstruction, future


def normalize_windows(raw_x, raw_y, transform):
    """Fit each input scaler to real past only; transform its own target."""
    x, y = np.asarray(raw_x, dtype=float), np.asarray(raw_y, dtype=float)
    if transform == 'log':
        x, y = np.log1p(x), np.log1p(y)
    mean = x.mean(axis=1, keepdims=True)
    scale = x.std(axis=1, keepdims=True)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return ((x-mean)/scale).astype('float32'), ((y-mean)/scale).astype('float32'), mean, scale


def inverse_forecasts(prediction, mean, scale, transform):
    """Undo input-only normalization and constrain counts to nonnegative."""
    values = prediction * scale + mean
    if transform == 'log':
        values = np.expm1(np.clip(values, -20, 20))
    return np.maximum(values, 0)
