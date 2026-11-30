from importlib.metadata import PackageNotFoundError, version
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast.models.torch_common import resolve_device, validate_series


DEFAULT_MODEL = "amazon/chronos-2"
DEFAULT_REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
DEFAULT_CACHE = (Path(__file__).resolve().parents[3] / ".cache"
                 / "huggingface")
DEFAULT_QUANTILES = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95,
                     0.975)


def _chronos_version():
    """Return the installed official package version when available."""
    try:
        return version("chronos-forecasting")
    except PackageNotFoundError:
        return None


def _cached_revision(model_id, revision, cache_dir):
    """Resolve a branch or tag to its cached immutable commit when possible."""
    if revision is None or len(revision) == 40:
        return revision
    model_cache = f"models--{model_id.replace('/', '--')}"
    for root in (Path(cache_dir) / "hub", Path(cache_dir)):
        reference = root / model_cache / "refs" / revision
        try:
            return reference.read_text(encoding="utf-8").strip()
        except OSError:
            continue
    return revision


def load_chronos2_pipeline(*, model_id=DEFAULT_MODEL, device=None,
                           cache_dir=DEFAULT_CACHE, revision=None,
                           local_files_only=False):
    """Load the official pipeline with pinned weights and local provenance."""
    try:
        from chronos import Chronos2Pipeline
    except ImportError as error:
        raise ImportError(
            "Chronos-2 requires 'chronos-forecasting>=2.0'. Run 'uv sync'."
        ) from error
    device = resolve_device(device)
    revision = DEFAULT_REVISION if revision is None else revision
    # Resolve locally first: Chronos' adapter probe otherwise ignores both
    # cache_dir and revision, and may use the user-wide cache or network.
    from huggingface_hub import snapshot_download
    checkpoint = snapshot_download(
        model_id, revision=revision, cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    pipeline = Chronos2Pipeline.from_pretrained(
        checkpoint, device_map=str(device), cache_dir=cache_dir,
        revision=revision, local_files_only=local_files_only,
    )
    pipeline._covid_parana_provenance = {
        "model_id": model_id,
        "revision": _cached_revision(model_id, revision, cache_dir),
        "local_files_only": local_files_only,
    }
    return pipeline


def _prediction_array(values, horizon, columns=None):
    """Convert one pipeline output to a NumPy array and check its shape."""
    array = values[0].detach().cpu().numpy()
    if array.ndim == 3 or (columns is None and array.ndim == 2):
        array = array[0]
    expected = (horizon,) if columns is None else (horizon, columns)
    if array.shape != expected:
        raise RuntimeError(
            f"Unexpected Chronos-2 output shape {array.shape}; "
            f"expected {expected}."
        )
    return array


def forecast_chronos2(
        data, *, population=None, fit_days=512, horizon=14,
        quantile_levels=DEFAULT_QUANTILES, model_id=DEFAULT_MODEL,
        pipeline=None, device=None, cache_dir=DEFAULT_CACHE, revision=None,
        local_files_only=False, target="new_cases"):
    """Return zero-shot Chronos-2 point and quantile forecasts.

    The return value is ``(observed, forecast, metadata)``. The point forecast
    is the predictive median in the ``target`` column; quantiles use columns
    such as ``q0.1`` and ``q0.9``. Pass an already loaded ``pipeline`` to reuse
    weights across rolling origins in a notebook. No local fitting occurs.
    """
    del population
    series = validate_series(data, target)
    if fit_days < 1 or horizon < 1:
        raise ValueError("fit_days and horizon must be positive.")
    if len(series) < fit_days:
        raise ValueError(f"Need {fit_days} observations. Found {len(series)}.")
    levels = tuple(float(level) for level in quantile_levels)
    if (not levels or any(not 0 < level < 1 for level in levels)
            or tuple(sorted(set(levels))) != levels or 0.5 not in levels):
        raise ValueError(
            "Quantiles must be unique, sorted, between 0 and 1, and "
            "include 0.5."
        )
    pipeline_supplied = pipeline is not None
    if pipeline is None:
        pipeline = load_chronos2_pipeline(
            model_id=model_id, device=device, cache_dir=cache_dir,
            revision=revision, local_files_only=local_files_only,
        )
    context = series.tail(fit_days)
    inference_started = time.perf_counter()
    quantiles, _ = pipeline.predict_quantiles(
        [context.to_numpy(dtype=np.float32)], prediction_length=horizon,
        quantile_levels=list(levels), context_length=fit_days,
    )
    inference_seconds = time.perf_counter() - inference_started
    intervals = _prediction_array(quantiles, horizon, len(levels))
    point = intervals[:, levels.index(0.5)].copy()
    if not np.isfinite(point).all() or not np.isfinite(intervals).all():
        raise RuntimeError("Chronos-2 produced non-finite forecast values.")
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1),
                          periods=horizon, name="date")
    forecast = pd.DataFrame({target: np.maximum(point, 0)}, index=dates)
    for position, level in enumerate(levels):
        forecast[f"q{level:g}"] = np.maximum(intervals[:, position], 0)

    model = getattr(pipeline, "model", None)
    config = getattr(model, "config", None)
    provenance = getattr(pipeline, "_covid_parana_provenance", {})
    resolved_model = (provenance.get("model_id")
                      or getattr(config, "_name_or_path", None))
    if resolved_model is None and not pipeline_supplied:
        resolved_model = model_id
    resolved_revision = (provenance.get("revision")
                         or getattr(config, "_commit_hash", None) or revision)
    metadata = {
        "model": "chronos2", "model_id": resolved_model,
        "revision": resolved_revision,
        "chronos_forecasting_version": _chronos_version(),
        "target": target, "data_start": str(series.index[0].date()),
        "data_end": str(series.index[-1].date()),
        "observations": len(series), "context_length": fit_days,
        "horizon": horizon, "quantile_levels": list(levels),
        "inference_seconds": inference_seconds,
        "device": str(getattr(model, "device", device)),
        "zero_shot": True, "pipeline_reused": pipeline_supplied,
        "local_files_only": provenance.get(
            "local_files_only", local_files_only
        ),
    }
    return context.to_frame(target), forecast, metadata
