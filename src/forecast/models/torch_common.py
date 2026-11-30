import random
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


class SlidingWindows(Dataset):
    """Create direct multi-step windows from one univariate series."""

    def __init__(self, values, context_length, horizon, *, period=None,
                 cycle_offset=0):
        self.values = np.asarray(values, dtype=np.float32)
        self.context_length = context_length
        self.horizon = horizon
        self.period = period
        self.cycle_offset = cycle_offset

    def __len__(self):
        return max(
            0, len(self.values) - self.context_length - self.horizon + 1
        )

    def __getitem__(self, index):
        context_end = index + self.context_length
        target_end = context_end + self.horizon
        context = self.values[index:context_end, None]
        target = self.values[context_end:target_end, None]
        item = [torch.from_numpy(context), torch.from_numpy(target)]
        if self.period is not None:
            cycle_index = (self.cycle_offset + index) % self.period
            item.append(torch.tensor(cycle_index, dtype=torch.long))
        return tuple(item)


def validate_series(data, target="new_cases"):
    """Return a complete, nonnegative daily series with a datetime index."""
    if isinstance(data, pd.DataFrame):
        if target not in data:
            raise ValueError(f"Missing target column {target!r}.")
        series = data[target].copy()
    elif isinstance(data, pd.Series):
        series = data.copy()
        if series.name is None:
            series.name = target
    else:
        raise TypeError("Expected a pandas Series or DataFrame.")
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError("The series index must be a pandas DatetimeIndex.")
    if not series.index.is_monotonic_increasing or series.index.has_duplicates:
        raise ValueError("Dates must be sorted and unique.")
    if len(series) > 1 and not (series.index.to_series().diff().iloc[1:]
                                == pd.Timedelta(days=1)).all():
        raise ValueError("The series must contain consecutive daily dates.")
    if series.empty:
        raise ValueError("The target series is empty.")
    values = series.to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("The target contains missing or infinite values.")
    if (values < 0).any():
        raise ValueError("The target must contain nonnegative counts.")
    return series


def resolve_device(device=None):
    """Select an available accelerator, preferring CUDA then Apple MPS."""
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable.")
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable.")
    return resolved


def seed_everything(seed):
    """Seed Python, NumPy, and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cycle_offset(index, period):
    """Align cycle positions to calendar days rather than window positions."""
    epoch = pd.Timestamp("1970-01-01", tz=index.tz)
    return int((index[0] - epoch).days % period)


def fit_windows(model, values, *, context_length, horizon, period=None,
                cycle_offset=0, epochs=30, batch_size=64,
                learning_rate=1e-2, device=None, seed=2024):
    """Fit a direct forecaster with the authors' Adam and MSE setup."""
    dataset = SlidingWindows(
        values, context_length, horizon, period=period,
        cycle_offset=cycle_offset,
    )
    if len(dataset) < 1:
        needed = context_length + horizon
        raise ValueError(f"Need at least {needed} observations to train.")
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = torch.nn.MSELoss()
    history = []
    started = time.perf_counter()
    for _ in range(epochs):
        model.train()
        loss_sum = 0.0
        examples = 0
        for batch in loader:
            batch = [item.to(device) for item in batch]
            context, target = batch[:2]
            cycle_index = batch[2] if period is not None else None
            optimizer.zero_grad(set_to_none=True)
            if cycle_index is None:
                prediction = model(context)
            else:
                prediction = model(context, cycle_index)
            loss = criterion(prediction, target)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(context)
            examples += len(context)
        history.append(loss_sum / examples)
    return {
        "training_windows": len(dataset),
        "epochs_run": epochs,
        "train_loss": history,
        "fit_seconds": time.perf_counter() - started,
    }


def predict_last(model, values, *, context_length, horizon, period=None,
                 cycle_offset=0, device=None):
    """Forecast from the final context window without gradient updates."""
    context = np.asarray(values[-context_length:], dtype=np.float32)
    context = torch.from_numpy(context[None, :, None]).to(device)
    model.eval()
    with torch.no_grad():
        if period is None:
            prediction = model(context)
        else:
            index = (cycle_offset + len(values) - context_length) % period
            cycle_index = torch.tensor([index], dtype=torch.long,
                                       device=device)
            prediction = model(context, cycle_index)
    result = prediction[0, :, 0].cpu().numpy()
    if result.shape != (horizon,) or not np.isfinite(result).all():
        raise RuntimeError("The model produced invalid forecast values.")
    return result


def forecast_frame(series, values, target):
    """Build a finite, nonnegative daily forecast DataFrame."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise RuntimeError("The inverse-transformed forecast is not finite.")
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                          periods=len(values), name="date")
    return pd.DataFrame({target: np.maximum(values, 0)}, index=dates)


def base_metadata(series, *, target, context_length, horizon, model,
                  device, seed, log_transform):
    """Describe data and settings in a JSON-serializable dictionary."""
    return {
        "target": target,
        "data_start": str(series.index[0].date()),
        "data_end": str(series.index[-1].date()),
        "observations": len(series),
        "context_length": context_length,
        "horizon": horizon,
        "device": str(device),
        "seed": seed,
        "log_transform": log_transform,
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        ),
    }
