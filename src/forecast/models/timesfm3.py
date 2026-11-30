import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast.models.chronos2 import _cached_revision
from src.forecast.models.torch_common import resolve_device, validate_series


DEFAULT_MODEL = "google/timesfm-3.0-pytorch"
DEFAULT_REVISION = "297aa8f81ab7e152fa70c00de64e2da596d50572"
DEFAULT_CACHE = Path(__file__).resolve().parents[3] / ".cache" / "huggingface"


def load_timesfm3_model(*, model_id=DEFAULT_MODEL, device=None,
                        cache_dir=DEFAULT_CACHE, revision=DEFAULT_REVISION,
                        local_files_only=False):
    """Load official TimesFM 3.0 with a project-local checkpoint cache."""
    try:
        from timesfm3 import ModelConfig, TimesFM3Evaluator
    except ImportError as error:
        raise ImportError("TimesFM 3.0 requires 'timesfm[torch]>=3.0'.") from error
    device = resolve_device(device)
    config = ModelConfig(
        checkpoint_path=model_id, per_core_batch_size=32,
        device=str(device), cache_dir=str(cache_dir), revision=revision,
        local_files_only=local_files_only,
    )
    forecaster = TimesFM3Evaluator(config)
    forecaster._covid_parana_provenance = {
        "model_id": model_id,
        "revision": _cached_revision(model_id, revision, cache_dir),
        "device": str(device),
        "quantiles": list(config.quantiles),
    }
    return forecaster


def forecast_timesfm3(data, *, population=None, fit_days=512, horizon=14,
                      model=None, model_id=DEFAULT_MODEL, device=None,
                      cache_dir=DEFAULT_CACHE, revision=DEFAULT_REVISION,
                      local_files_only=False, target="new_cases"):
    """Return zero-shot TimesFM 3.0 median and decile forecasts."""
    del population
    series = validate_series(data, target)
    if fit_days < 1 or horizon < 1 or len(series) < fit_days:
        raise ValueError("Require positive horizon and fit_days observations.")
    if model is None:
        model = load_timesfm3_model(
            model_id=model_id, device=device, cache_dir=cache_dir,
            revision=revision, local_files_only=local_files_only,
        )
    context = series.tail(fit_days).to_numpy(dtype=np.float32)
    started = time.perf_counter()
    output = list(model.predict_batch(
        [context], horizon=horizon, return_quantiles=True,
        use_symmetric_averaging=False,
    ))[0]
    inference_seconds = time.perf_counter() - started
    quantiles = np.asarray(output.quantiles)
    levels = tuple(getattr(model, "_covid_parana_provenance", {}).get(
        "quantiles", (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    ))
    if quantiles.shape != (horizon, len(levels)):
        raise RuntimeError(f"Unexpected TimesFM shape {quantiles.shape}.")
    if not np.isfinite(quantiles).all():
        raise RuntimeError("TimesFM produced non-finite values.")
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                          periods=horizon, name="date")
    point = np.maximum(quantiles[:, len(levels) // 2], 0)
    forecast = pd.DataFrame({target: point}, index=dates)
    for index, level in enumerate(levels):
        forecast[f"q{level:g}"] = np.maximum(quantiles[:, index], 0)
    provenance = getattr(model, "_covid_parana_provenance", {})
    metadata = {
        "model": "timesfm3", "model_id": provenance.get("model_id", model_id),
        "revision": provenance.get("revision", revision),
        "target": target, "context_length": fit_days, "horizon": horizon,
        "quantile_levels": list(levels), "zero_shot": True,
        "device": provenance.get("device", str(device)),
        "inference_seconds": inference_seconds,
        "local_files_only": local_files_only,
        "weights_license": "timesfm-non-commercial-license-v1.0",
    }
    return series.tail(fit_days).to_frame(target), forecast, metadata
