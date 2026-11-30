import time

import numpy as np
from torch import nn

from src.forecast.models.torch_common import (
    base_metadata, fit_windows, forecast_frame, predict_last, resolve_device,
    seed_everything, validate_series,
)


class SparseTSF(nn.Module):
    """Cross-period sparse forecaster from the official architecture.

    Architecture reference: https://github.com/lss-1138/SparseTSF
    """

    def __init__(self, context_length, horizon, *, period=7,
                 model_type="linear", hidden_size=64):
        super().__init__()
        if model_type not in {"linear", "mlp"}:
            raise ValueError("model_type must be 'linear' or 'mlp'.")
        if model_type == "mlp" and hidden_size < 1:
            raise ValueError("hidden_size must be positive for the MLP.")
        if context_length % period or horizon % period:
            raise ValueError(
                "SparseTSF requires fit_days and horizon to be divisible "
                "by period."
            )
        self.context_length = context_length
        self.horizon = horizon
        self.period = period
        self.segments_in = context_length // period
        self.segments_out = horizon // period
        kernel_size = 1 + 2 * (period // 2)
        self.convolution = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=period // 2,
            padding_mode="zeros", bias=False,
        )
        if model_type == "linear":
            self.backbone = nn.Linear(
                self.segments_in, self.segments_out, bias=False
            )
        else:
            self.backbone = nn.Sequential(
                nn.Linear(self.segments_in, hidden_size), nn.ReLU(),
                nn.Linear(hidden_size, self.segments_out),
            )

    def forward(self, context):
        """Forecast tensors shaped (batch, time, channel)."""
        batch_size, _, channels = context.shape
        mean = context.mean(dim=1, keepdim=True)
        centered = (context - mean).transpose(1, 2)
        smoothed = self.convolution(
            centered.reshape(-1, 1, self.context_length)
        ).reshape(batch_size, channels, self.context_length)
        downsampled = (centered + smoothed).reshape(
            batch_size, channels, self.segments_in, self.period
        ).permute(0, 1, 3, 2)
        output = self.backbone(downsampled)
        output = output.permute(0, 1, 3, 2).reshape(
            batch_size, channels, self.horizon
        )
        return output.transpose(1, 2) + mean


def forecast_sparsetsf(
        data, *, population=None, fit_days=56, horizon=14, period=7,
        model_type="linear", hidden_size=64, log_transform=True,
        epochs=30, batch_size=64, learning_rate=0.02, device=None,
        seed=2024, target="new_cases"):
    """Fit SparseTSF and return ``(observed, forecast, metadata)``.

    Both ``fit_days`` and ``horizon`` must be multiples of ``period``. The
    estimator is refit on every call for rolling-origin evaluation.
    ``population`` is accepted only for the common CLI model interface.
    """
    del population
    series = validate_series(data, target)
    if period < 1 or fit_days < period or horizon < 1:
        raise ValueError("Use positive horizon and fit_days >= period >= 1.")
    if epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Use positive epochs, batch size, and learning rate.")
    device = resolve_device(device)
    seed_everything(seed)
    values = series.to_numpy(dtype=np.float32)
    if log_transform:
        values = np.log1p(values)
    model = SparseTSF(
        fit_days, horizon, period=period, model_type=model_type,
        hidden_size=hidden_size,
    ).to(device)
    training = fit_windows(
        model, values, context_length=fit_days, horizon=horizon,
        epochs=epochs, batch_size=batch_size,
        learning_rate=learning_rate, device=device, seed=seed,
    )
    inference_started = time.perf_counter()
    prediction = predict_last(
        model, values, context_length=fit_days, horizon=horizon,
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
        model="sparsetsf", period=period, model_type=model_type,
        hidden_size=hidden_size if model_type == "mlp" else None,
        batch_size=batch_size, learning_rate=learning_rate,
        inference_seconds=inference_seconds, **training,
    )
    return series.tail(fit_days).to_frame(target), forecast, metadata
