"""Leakage-free adapters for the MLP and ARIMA notebook experiments."""

import copy
import time
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.integrate import solve_ivp
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.arima.model import ARIMA
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.forecast.models.torch_common import (
    resolve_device, seed_everything, validate_series,
)


def normalized_windows(values, context, horizon):
    """Standardize each input and its target using only that input."""
    windows = np.lib.stride_tricks.sliding_window_view(
        np.asarray(values, dtype=float), context + horizon,
    )
    x, y = windows[:, :context], windows[:, context:]
    mean = x.mean(axis=1, keepdims=True)
    scale = x.std(axis=1, keepdims=True)
    scale = np.where(scale < 1e-12, 1.0, scale)
    return ((x - mean) / scale).astype('float32'), (
        (y - mean) / scale
    ).astype('float32')


def split_windows(values, context, horizon):
    """Keep training target dates strictly before validation targets."""
    boundary = int(len(values) * 0.8)
    if boundary < context + horizon or len(values) - boundary < horizon:
        raise ValueError('Insufficient history for chronological validation.')
    train = normalized_windows(values[:boundary], context, horizon)
    valid = normalized_windows(values[boundary - context:], context, horizon)
    return train, valid


@lru_cache(maxsize=12)
def simulated_windows(context, horizon, seed=42, curves=3000):
    """Generate the notebook's noisy SIR infected-population windows."""
    rng = np.random.default_rng(seed)
    inputs, targets = [], []

    def sir(_time, state, beta, gamma):
        s, i, _ = state
        infections, removals = beta * s * i, gamma * i
        return -infections, infections - removals, removals

    def peak(_time, state, beta, gamma):
        return state[0] - gamma / beta

    peak.direction = -1
    peak.terminal = False
    for _ in range(curves):
        gamma = 1 / rng.uniform(6, 18)
        beta = rng.uniform(1.3, 4.0) * gamma
        infected = rng.uniform(0.00001, 0.001)
        result = solve_ivp(
            sir, (0, 730), (1 - infected, infected, 0),
            args=(beta, gamma), events=peak, dense_output=True,
            max_step=2.0, rtol=1e-7, atol=1e-10,
        )
        if not result.success or not len(result.t_events[0]):
            continue
        start = int(round(result.t_events[0][0])) + rng.integers(-30, 31)
        if start - context < 0 or start + horizon - 1 > 730:
            continue
        days = np.arange(start - context, start + horizon)
        clean = np.maximum(result.sol(days)[1], 0) * 1_000_000
        noisy = np.maximum(clean * (1 + rng.normal(0, 0.03, len(days))), 0)
        x, y = normalized_windows(noisy, context, horizon)
        inputs.append(x[0])
        targets.append(y[0])
    if not inputs:
        raise ValueError('No valid synthetic windows generated.')
    return np.stack(inputs), np.stack(targets)


class ForecastMLP(nn.Module):
    """Notebook sigmoid MLP with optional input reconstruction."""

    def __init__(self, context, horizon, hidden_sizes, dropout=0.1):
        super().__init__()
        layers = []
        width = context
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(width, hidden), nn.Sigmoid(),
                           nn.Dropout(dropout)])
            width = hidden
        layers.append(nn.Linear(width, context + horizon))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs):
        return self.network(inputs)


def reconstruction_loss(prediction, targets, horizon, weight):
    """Combine the notebook's separate reconstruction and forecast MSEs."""
    return weight * nn.functional.mse_loss(
        prediction[:, :-horizon], targets[:, :-horizon],
    ) + nn.functional.mse_loss(
        prediction[:, -horizon:], targets[:, -horizon:],
    )


def train_torch(values, context, horizon, config, device, seed, simulated):
    """Train a fresh notebook network and restore its best validation state."""
    if config.get('max_epochs', 500) < 1 or config.get('patience', 40) < 1:
        raise ValueError('Use positive max_epochs and patience.')
    (x, y), (vx, vy) = split_windows(values, context, horizon)
    real_count = len(x)
    if simulated:
        sx, sy = simulated_windows(
            context, horizon, 42, config.get('simulation_curves', 3000),
        )
        x, y = np.concatenate([x, sx]), np.concatenate([y, sy])
    targets = np.concatenate([x, y], axis=1)
    vtargets = np.concatenate([vx, vy], axis=1)
    generator = torch.Generator().manual_seed(seed)
    batch = config.get('batch_size', 24)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(targets)),
        batch_size=batch, shuffle=True, generator=generator,
    )
    vloader = DataLoader(
        TensorDataset(torch.from_numpy(vx), torch.from_numpy(vtargets)),
        batch_size=batch,
    )
    model = ForecastMLP(
        context, horizon, config.get('hidden_sizes', [256] * 5),
        config.get('dropout', 0.1),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.get('learning_rate', 0.001),
        weight_decay=config.get('weight_decay', 0.0001),
    )
    weight = config.get('reconstruction_weight', 100 if simulated else 10)
    best, state, stale, losses = float('inf'), None, 0, []
    for epoch in range(config.get('max_epochs', 500)):
        model.train()
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = reconstruction_loss(
                model(inputs.to(device)), targets.to(device), horizon, weight,
            )
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite MLP training loss.')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for inputs, targets in vloader:
                loss = reconstruction_loss(
                    model(inputs.to(device)), targets.to(device),
                    horizon, weight,
                )
                val_sum += loss.item() * len(inputs)
        val_loss = val_sum / len(vx)
        if not np.isfinite(val_loss):
            raise ValueError('Nonfinite MLP validation loss.')
        losses.append(val_loss)
        if val_loss < best:
            best, state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= config.get('patience', 40):
            break
    model.load_state_dict(state)
    model.eval()
    return model, {'epochs_run': epoch + 1, 'validation_loss': best,
                   'validation_losses': losses, 'real_windows': real_count,
                   'synthetic_windows': len(x) - real_count}


def forecast_notebook(model_id, data, config, *, horizon=30,
                      target='active_cases', device='cpu', seed=2024):
    """Forecast with a fresh sklearn/PyTorch MLP or per-window ARIMA fit."""
    series = validate_series(data, target)
    context = config.get('context_days', 30)
    required = context if model_id == 'arima' else context + horizon
    if context < 30 or horizon < 1 or len(series) < required:
        raise ValueError('Need context >= 30 and sufficient training history.')
    values = series.to_numpy(dtype=float)
    tail = values[-context:]
    mean, scale = tail.mean(), tail.std()
    scale = scale if scale >= 1e-12 else 1.0
    last = ((tail - mean) / scale).astype('float32')
    seed_everything(seed)
    metadata = dict(config, model=model_id, target=target, seed=seed,
                    context_length=context, horizon=horizon)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if model_id == 'arima':
            fitted = ARIMA(last, order=tuple(config.get('order', [1, 1, 0])))
            fitted = fitted.fit(method_kwargs={'maxiter': 500})
            metadata['converged'] = bool(
                fitted.mle_retvals.get('converged', True)
            )
            metadata['fit_seconds'] = time.perf_counter() - started
            prediction = fitted.forecast(horizon)
            metadata['device'] = 'cpu'
        elif model_id == 'sklearn_mlp':
            x, y = normalized_windows(values, context, horizon)
            fitted = MLPRegressor(
                hidden_layer_sizes=tuple(config.get('hidden_sizes', [32] * 3)),
                activation='tanh', solver='lbfgs', max_iter=3000,
                random_state=seed,
            ).fit(x, y)
            metadata['fit_seconds'] = time.perf_counter() - started
            prediction = fitted.predict(last[None])[0]
            metadata.update(device='cpu', iterations=int(fitted.n_iter_))
        elif model_id in {'pytorch_mlp', 'pytorch_mlp_sim'}:
            device = resolve_device(device)
            fitted, training = train_torch(
                values, context, horizon, config, device, seed,
                model_id == 'pytorch_mlp_sim',
            )
            metadata.update(training, device=str(device))
            metadata['fit_seconds'] = time.perf_counter() - started
            with torch.no_grad():
                prediction = fitted(torch.from_numpy(last[None]).to(device))
                prediction = prediction.cpu().numpy()[0, -horizon:]
        else:
            raise ValueError(f'Unknown notebook model: {model_id}')
    metadata['warnings'] = list(dict.fromkeys(str(w.message) for w in caught))
    prediction = np.asarray(prediction) * scale + mean
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite notebook forecast.')
    metadata['inference_seconds'] = (
        time.perf_counter() - started - metadata['fit_seconds']
    )
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                          periods=horizon, name='date')
    forecast = pd.DataFrame({target: np.maximum(prediction, 0)}, index=dates)
    return series.tail(context).to_frame(), forecast, metadata
