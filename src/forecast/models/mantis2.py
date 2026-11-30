import time
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from src.forecast.models.torch_common import resolve_device, validate_series


DEFAULT_CACHE = Path(__file__).resolve().parents[3] / ".cache" / "mantis2"
RELEASE = "https://github.com/carsondudley1/Mantis/releases/download/mantis-v2.0.0"


def load_mantis2_model(*, device=None, cache_dir=DEFAULT_CACHE,
                       local_files_only=False):
    """Load the tagged Mantis 2 checkpoint, downloading it if permitted."""
    try:
        from mantis.v2 import Mantis2
    except ImportError as error:
        raise ImportError("Mantis 2 requires the tagged 'mantis[v2]' package.") from error
    device = resolve_device(device)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for filename in ("config.json", "model.safetensors"):
        destination = cache_dir / filename
        if not destination.is_file():
            if local_files_only:
                raise FileNotFoundError(destination)
            partial = destination.with_suffix(destination.suffix + ".part")
            urlretrieve(f"{RELEASE}/{filename}", partial)
            partial.replace(destination)
    model = Mantis2(checkpoint_dir=cache_dir, device=str(device))
    model._covid_parana_provenance = {
        "model_id": "mantis-v2.0.0", "revision": "mantis-v2.0.0",
        "device": str(device),
    }
    return model


def weekday_profile(series, days=28):
    """Estimate normalized Monday-to-Sunday proportions from recent counts."""
    recent = series.tail(days)
    profile = recent.groupby(recent.index.day_of_week).sum()
    profile = profile.reindex(range(7), fill_value=0).to_numpy(dtype=float)
    if profile.sum() <= 0:
        return np.repeat(1 / 7, 7)
    return profile / profile.sum()


def disaggregate_weekly(weekly, dates, profile):
    """Distribute weekly values using a seven-day nonnegative profile."""
    weekly = np.asarray(weekly, dtype=float)
    dates = pd.DatetimeIndex(dates)
    week_index = np.arange(len(dates)) // 7
    weights = np.asarray(profile, dtype=float)[dates.day_of_week]
    if weekly.ndim == 1:
        return weekly[week_index] * weights
    return weekly[week_index] * weights[..., None]


def forecast_mantis2(data, *, population=None, fit_days=512, horizon=14,
                     model=None, device=None, cache_dir=DEFAULT_CACHE,
                     local_files_only=False, target="new_cases",
                     profile_days=28):
    """Adapt native weekly Mantis 2 forecasts to daily count forecasts.

    Complete seven-day history blocks are summed before inference. Native
    weekly quantiles are then distributed with a trailing weekday profile.
    Daily quantiles are approximate marginals, not a joint daily distribution.
    """
    del population
    series = validate_series(data, target)
    if fit_days < 56 or horizon % 7 or not 0 < horizon <= 112:
        raise ValueError(
            "Mantis 2 needs fit_days >= 56 and a weekly-multiple horizon "
            "of at most 112 days."
        )
    if len(series) < fit_days:
        raise ValueError(f"Need {fit_days} observations. Found {len(series)}.")
    if model is None:
        model = load_mantis2_model(
            device=device, cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    complete_days = (fit_days // 7) * 7
    context = series.tail(complete_days)
    weekly = context.to_numpy(dtype=np.float32).reshape(-1, 7).sum(axis=1)
    started = time.perf_counter()
    weekly_forecast = np.asarray(model.predict(weekly))
    inference_seconds = time.perf_counter() - started
    levels = tuple(float(level) for level in model.quantiles)
    weeks = horizon // 7
    expected = (1, len(levels), 16)
    if weekly_forecast.shape != expected:
        raise RuntimeError(f"Unexpected Mantis 2 shape {weekly_forecast.shape}.")
    weekly_forecast = weekly_forecast[0, :, :weeks].T
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                          periods=horizon, name="date")
    profile = weekday_profile(series, profile_days)
    daily = disaggregate_weekly(weekly_forecast, dates, profile)
    if not np.isfinite(daily).all():
        raise RuntimeError("Mantis 2 produced non-finite values.")
    median = levels.index(0.5) if 0.5 in levels else len(levels) // 2
    forecast = pd.DataFrame({target: np.maximum(daily[:, median], 0)},
                            index=dates)
    for index, level in enumerate(levels):
        forecast[f"q{level:g}"] = np.maximum(daily[:, index], 0)
    provenance = getattr(model, "_covid_parana_provenance", {})
    metadata = {
        "model": "mantis2", "model_id": "mantis-v2.0.0",
        "revision": "mantis-v2.0.0", "target": target,
        "context_length": fit_days, "weekly_context_observations": len(weekly),
        "horizon": horizon, "quantile_levels": list(levels),
        "zero_shot": True, "device": provenance.get("device", str(device)),
        "inference_seconds": inference_seconds,
        "local_files_only": local_files_only,
        "daily_adaptation": (
            "Seven-day sums disaggregated by trailing weekday proportions; "
            "daily quantiles are approximate marginals."
        ),
        "profile_days": profile_days,
        "weights_license": "PolyForm Noncommercial 1.0.0",
    }
    return context.to_frame(target), forecast, metadata
