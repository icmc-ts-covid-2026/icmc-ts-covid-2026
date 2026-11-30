import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.forecast.models.chronos2 import _cached_revision
from src.forecast.models.torch_common import resolve_device, validate_series


DEFAULT_MODEL = "NX-AI/TiRex-2"
DEFAULT_REVISION = "352636173653592b6dceb3fbeee9224ca97952a9"
DEFAULT_CACHE = Path(__file__).resolve().parents[3] / ".cache" / "huggingface"
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def load_tirex2_model(*, model_id=DEFAULT_MODEL, device=None,
                      cache_dir=DEFAULT_CACHE, revision=DEFAULT_REVISION,
                      local_files_only=False):
    """Load the official TiRex-2 model with a project-local cache."""
    try:
        from tirex2 import load_model
    except ImportError as error:
        raise ImportError("TiRex-2 requires 'tirex-2>=0.5'.") from error
    device = resolve_device(device)
    hf_kwargs = {
        "cache_dir": str(cache_dir), "local_files_only": local_files_only,
    }
    if revision is not None:
        hf_kwargs["revision"] = revision
    model = load_model(
        model_id, device=str(device), hf_kwargs=hf_kwargs, compile=False,
    )
    model._covid_parana_provenance = {
        "model_id": model_id,
        "revision": _cached_revision(model_id, revision, cache_dir),
        "device": str(device),
    }
    return model


def forecast_tirex2(data, *, population=None, fit_days=512, horizon=14,
                    model=None, model_id=DEFAULT_MODEL, device=None,
                    cache_dir=DEFAULT_CACHE, revision=DEFAULT_REVISION,
                    local_files_only=False, target="new_cases"):
    """Return zero-shot TiRex-2 median and decile forecasts."""
    del population
    series = validate_series(data, target)
    if fit_days < 1 or horizon < 1 or len(series) < fit_days:
        raise ValueError("Require positive horizon and fit_days observations.")
    if model is None:
        model = load_tirex2_model(
            model_id=model_id, device=device, cache_dir=cache_dir,
            revision=revision, local_files_only=local_files_only,
        )
    from tirex2 import TimeseriesType

    context = series.tail(fit_days).to_numpy(dtype=np.float32)
    timeseries = TimeseriesType(
        target=torch.from_numpy(context[None, :]),
        past_covariates=None, future_covariates=None,
    )
    started = time.perf_counter()
    # TiRex has compiled submodules even with load_model(compile=False).
    # Eager execution preserves its computations on pre-Volta GPUs and
    # CPU hosts without an Inductor compiler (notably Windows).
    actual_device = getattr(model, "_covid_parana_provenance", {}).get(
        "device", str(device or "cpu")
    )
    eager = (str(actual_device).startswith("cpu") or (
        str(actual_device).startswith("cuda")
        and torch.cuda.get_device_capability(torch.device(actual_device))[0] < 7
    ))
    stance = (torch.compiler.set_stance("force_eager") if eager and
              hasattr(torch.compiler, "set_stance") else nullcontext())
    with stance:
        prediction = model.forecast(
            [timeseries], prediction_length=horizon, output_type="numpy"
        )[0]
    inference_seconds = time.perf_counter() - started
    prediction = np.asarray(prediction)
    if prediction.ndim == 3:
        prediction = prediction[0]
    expected = (len(QUANTILES), horizon)
    if prediction.shape != expected:
        raise RuntimeError(f"Unexpected TiRex-2 shape {prediction.shape}.")
    prediction = prediction.T
    if not np.isfinite(prediction).all():
        raise RuntimeError("TiRex-2 produced non-finite values.")
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                          periods=horizon, name="date")
    point = np.maximum(prediction[:, QUANTILES.index(0.5)], 0)
    forecast = pd.DataFrame({target: point}, index=dates)
    for index, level in enumerate(QUANTILES):
        forecast[f"q{level:g}"] = np.maximum(prediction[:, index], 0)
    provenance = getattr(model, "_covid_parana_provenance", {})
    metadata = {
        "model": "tirex2", "model_id": provenance.get("model_id", model_id),
        "revision": provenance.get("revision", revision),
        "target": target, "context_length": fit_days, "horizon": horizon,
        "quantile_levels": list(QUANTILES), "zero_shot": True,
        "device": provenance.get("device", str(device)),
        "inference_seconds": inference_seconds,
        "eager_execution": eager,
        "local_files_only": local_files_only,
    }
    return series.tail(fit_days).to_frame(target), forecast, metadata
