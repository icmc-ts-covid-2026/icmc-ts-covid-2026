import time

import numpy as np
import torch
from torch import nn

from src.forecast.models.torch_common import (
    base_metadata, cycle_offset, fit_windows, forecast_frame, predict_last,
    resolve_device, seed_everything, validate_series,
)


class RecurrentCycle(nn.Module):
    """Learnable recurrent cycle from the official CycleNet architecture."""

    def __init__(self, cycle_length, channels=1):
        super().__init__()
        self.cycle_length = cycle_length
        self.data = nn.Parameter(torch.zeros(cycle_length, channels))

    def forward(self, index, length):
        offsets = torch.arange(length, device=index.device)
        gather_index = (index.reshape(-1, 1) + offsets) % self.cycle_length
        return self.data[gather_index]


class CycleNet(nn.Module):
    """CycleNet with a linear or MLP residual-cycle backbone.

    Architecture reference: https://github.com/ACAT-SCUT/CycleNet
    """

    def __init__(self, context_length, horizon, *, period=7,
                 model_type="linear", hidden_size=64, use_revin=True):
        super().__init__()
        if model_type not in {"linear", "mlp"}:
            raise ValueError("model_type must be 'linear' or 'mlp'.")
        if model_type == "mlp" and hidden_size < 1:
            raise ValueError("hidden_size must be positive for the MLP.")
        self.context_length = context_length
        self.horizon = horizon
        self.use_revin = use_revin
        self.cycle = RecurrentCycle(period)
        if model_type == "linear":
            self.backbone = nn.Linear(context_length, horizon)
        else:
            self.backbone = nn.Sequential(
                nn.Linear(context_length, hidden_size), nn.ReLU(),
                nn.Linear(hidden_size, horizon),
            )

    def forward(self, context, cycle_index):
        """Forecast tensors shaped (batch, time, channel)."""
        if self.use_revin:
            mean = context.mean(dim=1, keepdim=True)
            variance = context.var(
                dim=1, keepdim=True, unbiased=self.context_length > 1
            )
            scale = torch.sqrt(variance + 1e-5)
            normalized = (context - mean) / scale
        else:
            normalized = context
        residual = normalized - self.cycle(
            cycle_index, self.context_length
        )
        output = self.backbone(residual.transpose(1, 2)).transpose(1, 2)
        output = output + self.cycle(
            (cycle_index + self.context_length) % self.cycle.cycle_length,
            self.horizon,
        )
        if self.use_revin:
            output = output * scale + mean
        return output


def forecast_cyclenet(
        data, *, population=None, fit_days=56, horizon=14, period=7,
        model_type="linear", hidden_size=64, use_revin=True,
        log_transform=True, epochs=30, batch_size=64, learning_rate=0.01,
        device=None, seed=2024, target="new_cases"):
    """Fit CycleNet and return ``(observed, forecast, metadata)``.

    ``data`` can be a daily Series or the processed cases DataFrame. The
    estimator is refit on every call, which supports rolling-origin notebook
    evaluation. ``population`` is accepted for the common CLI model interface
    and is not used by this univariate model.
    """
    del population
    series = validate_series(data, target)
    if fit_days < period or horizon < 1 or period < 1:
        raise ValueError("Use fit_days >= period, period >= 1, horizon >= 1.")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Use positive epochs, batch size, and learning rate.")
    device = resolve_device(device)
    seed_everything(seed)
    values = series.to_numpy(dtype=np.float32)
    if log_transform:
        values = np.log1p(values)
    model = CycleNet(
        fit_days, horizon, period=period, model_type=model_type,
        hidden_size=hidden_size, use_revin=use_revin,
    ).to(device)
    training = fit_windows(
        model, values, context_length=fit_days, horizon=horizon,
        period=period, cycle_offset=cycle_offset(series.index, period),
        epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, device=device, seed=seed,
    )
    inference_started = time.perf_counter()
    prediction = predict_last(
        model, values, context_length=fit_days, horizon=horizon,
        period=period, cycle_offset=cycle_offset(series.index, period),
        device=device,
    )
    inference_seconds = time.perf_counter() - inference_started
    if log_transform:
        prediction = np.expm1(prediction)
    forecast = forecast_frame(series, prediction, target)
    metadata = base_metadata(
        series, target=target, context_length=fit_days, horizon=horizon,
        model=model, device=device, seed=seed,
        log_transform=log_transform,
    )
    metadata.update(
        model="cyclenet", period=period, model_type=model_type,
        hidden_size=hidden_size if model_type == "mlp" else None,
        use_revin=use_revin, batch_size=batch_size,
        learning_rate=learning_rate, inference_seconds=inference_seconds,
        **training,
    )
    return series.tail(fit_days).to_frame(target), forecast, metadata
