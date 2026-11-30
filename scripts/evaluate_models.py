"""Run reproducible rolling-origin forecasts and compare their performance.

The module is intentionally importable from notebooks. Use ``run_evaluation``
to run models or ``load_evaluation`` to inspect a previously saved run.
"""

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.controls.app import DEFAULT_CASES, PARANA_POPULATION
from src.data.processing.cases import process_cases
from src.forecast.models.chronos2 import (
    DEFAULT_MODEL, forecast_chronos2, load_chronos2_pipeline,
)
from src.forecast.models.cyclenet import forecast_cyclenet
from src.forecast.models.mantis2 import forecast_mantis2, load_mantis2_model
from src.forecast.models.sird import forecast_sird
from src.forecast.models.sparsetsf import forecast_sparsetsf
from src.forecast.models.timesfm3 import forecast_timesfm3, load_timesfm3_model
from src.forecast.models.tirex2 import forecast_tirex2, load_tirex2_model
from src.forecast.models.torch_common import resolve_device


MODELS = (
    "persistence", "seasonal_naive", "sird", "chronos2", "cyclenet",
    "sparsetsf", "tirex2", "timesfm3", "mantis2",
)
FOUNDATION_MODELS = ("chronos2", "tirex2", "timesfm3", "mantis2")
QUANTILE_LEVELS = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95,
                   0.975)
QUANTILE_COLUMNS = [f"q{level:g}" for level in QUANTILE_LEVELS]
INTERVALS = ((0.25, 0.75), (0.1, 0.9), (0.05, 0.95),
             (0.025, 0.975))
MODEL_LABELS = {
    "persistence": "Persistence",
    "seasonal_naive": "Seasonal naive (7d)",
    "sird": "SIRD",
    "chronos2": "Chronos-2",
    "cyclenet": "CycleNet",
    "sparsetsf": "SparseTSF",
    "tirex2": "TiRex-2",
    "timesfm3": "TimesFM 3.0",
    "mantis2": "Mantis 2 (daily adapted)",
}


@dataclass
class EvaluationResults:
    """In-memory evaluation tables and their serialization location."""

    output_dir: Path
    config: dict
    actuals: pd.DataFrame
    histories: pd.DataFrame
    predictions: pd.DataFrame
    metrics: pd.DataFrame
    by_horizon: pd.DataFrame
    by_origin: pd.DataFrame
    runs: pd.DataFrame
    history: pd.DataFrame


def make_origins(index, *, horizon=14, count=6, stride=7,
                 outcome_maturity_days=0):
    """Return origins with complete, explicitly matured outcome paths."""
    if (horizon < 1 or count < 1 or stride < 1
            or outcome_maturity_days < 0):
        raise ValueError("Invalid horizon, origins, stride, or maturity buffer.")
    maturity = pd.Timedelta(days=outcome_maturity_days)
    last = index[-1] - maturity - pd.Timedelta(days=horizon)
    origins = [last - pd.Timedelta(days=stride * offset)
               for offset in reversed(range(count))]
    if origins[0] < index[0]:
        raise ValueError("The series is too short for the requested origins.")
    return pd.DatetimeIndex(origins, name="origin")


def sird_incidence(observed, forecast):
    """Convert SIRD susceptible declines into daily new-case forecasts."""
    previous = np.concatenate((observed["susceptible"].to_numpy()[-1:],
                               forecast["susceptible"].to_numpy()[:-1]))
    incidence = previous - forecast["susceptible"].to_numpy()
    if not np.isfinite(incidence).all():
        raise RuntimeError("SIRD produced non-finite incidence.")
    return np.maximum(incidence, 0)


def baseline_forecast(history, horizon, *, seasonal=False):
    """Forecast persistence or repeat the final observed week."""
    values = history["new_cases"].to_numpy(dtype=float)
    if seasonal:
        if len(values) < 7:
            raise ValueError("Seasonal naive requires seven observations.")
        prediction = np.resize(values[-7:], horizon)
    else:
        prediction = np.repeat(values[-1], horizon)
    dates = pd.date_range(history.index[-1] + pd.Timedelta(days=1),
                          periods=horizon, name="date")
    return pd.DataFrame({"new_cases": prediction}, index=dates)


def _prediction_rows(origin, model, forecast, actual, target="new_cases"):
    """Align one model forecast with observed outcomes in long format."""
    rows = []
    for lead, (date, row) in enumerate(forecast.iterrows(), start=1):
        record = {
            "origin": origin, "model": model, "date": date,
            "horizon": lead, "actual": float(actual.loc[date]),
            "prediction": float(row[target]),
        }
        for column in QUANTILE_COLUMNS:
            if column in row:
                record[column] = float(row[column])
        rows.append(record)
    return rows


def _run_one(model, history, *, horizon, context_days, chronos_context,
             period, epochs, batch_size, learning_rates, seed, device,
             population, pipeline, target="new_cases"):
    """Dispatch one origin while keeping model interfaces comparable."""
    options = {"population": population, "horizon": horizon}
    if target != "new_cases":
        from scripts.tune_models import forecast_with_config
        config = dict(context_days=(chronos_context if model in
                                     FOUNDATION_MODELS else context_days),
                      fit_days=14, model_type="linear", log_transform=True,
                      use_revin=True, epochs=epochs, batch_size=batch_size,
                      learning_rate=learning_rates.get(model, 0.01))
        if model not in {"persistence", "seasonal_naive"}:
            return forecast_with_config(
                model, config, history, horizon=horizon, population=population,
                device=device, seed=seed, pipeline=pipeline.get(model),
                target=target,
            )
        history = history.rename(columns={"new_cases": "_new_cases",
                                           target: "new_cases"})
    if model == "persistence":
        forecast = baseline_forecast(history, horizon)
        metadata = {"model": model, "device": "cpu"}
    elif model == "seasonal_naive":
        forecast = baseline_forecast(history, horizon, seasonal=True)
        metadata = {"model": model, "period": 7, "device": "cpu"}
    elif model == "sird":
        observed, compartments, metadata = forecast_sird(
            history, fit_days=14, include_timing=True, **options,
        )
        incidence = sird_incidence(observed, compartments)
        forecast = pd.DataFrame({"new_cases": incidence},
                                index=compartments.index)
    elif model in FOUNDATION_MODELS:
        if model == "chronos2":
            _, forecast, metadata = forecast_chronos2(
                history, fit_days=chronos_context,
                pipeline=pipeline[model], **options,
            )
        else:
            forecaster = {
                "tirex2": forecast_tirex2, "timesfm3": forecast_timesfm3,
                "mantis2": forecast_mantis2,
            }[model]
            _, forecast, metadata = forecaster(
                history, fit_days=chronos_context, model=pipeline[model],
                device=device, **options,
            )
    elif model in {"cyclenet", "sparsetsf"}:
        forecaster = (forecast_cyclenet if model == "cyclenet"
                      else forecast_sparsetsf)
        _, forecast, metadata = forecaster(
            history, fit_days=context_days, period=period, epochs=epochs,
            batch_size=batch_size, learning_rate=learning_rates[model],
            device=device, seed=seed, **options,
        )
    else:
        raise ValueError(f"Unknown model: {model}")
    if target != "new_cases":
        forecast = forecast.rename(columns={"new_cases": target})
    return forecast, metadata


def add_probabilistic_scores(predictions):
    """Add errors, WIS, and central interval coverage indicators."""
    result = predictions.copy()
    for column in QUANTILE_COLUMNS:
        if column not in result:
            result[column] = np.nan
    result["absolute_error"] = abs(result["prediction"] - result["actual"])
    result["squared_error"] = (result["prediction"] - result["actual"]) ** 2
    result["signed_error"] = result["prediction"] - result["actual"]
    result["wis"] = np.nan
    complete = result[["q0.5", *[f"q{level:g}" for pair in INTERVALS
                                 for level in pair]]].notna().all(axis=1)
    if complete.any():
        rows = result.loc[complete]
        score = 0.5 * abs(rows["actual"] - rows["q0.5"])
        for lower_level, upper_level in INTERVALS:
            alpha = 2 * lower_level
            lower = rows[f"q{lower_level:g}"]
            upper = rows[f"q{upper_level:g}"]
            interval = upper - lower
            interval = interval + (2 / alpha) * (lower - rows["actual"]) * (
                rows["actual"] < lower
            )
            interval = interval + (2 / alpha) * (rows["actual"] - upper) * (
                rows["actual"] > upper
            )
            score = score + (alpha / 2) * interval
        result.loc[complete, "wis"] = score / (len(INTERVALS) + 0.5)
    for lower_level, upper_level in INTERVALS:
        coverage = int(round(100 * (1 - 2 * lower_level)))
        lower = result[f"q{lower_level:g}"]
        upper = result[f"q{upper_level:g}"]
        result[f"coverage_{coverage}"] = (
            (result["actual"] >= lower) & (result["actual"] <= upper)
        ).where(lower.notna() & upper.notna()).astype(float)
        result[f"width_{coverage}"] = upper - lower
    return result


def _point_metrics(group):
    """Calculate count-scale point metrics for one group."""
    return pd.Series({
        "origins": group["origin"].nunique() if "origin" in group else 1,
        "mae": group["absolute_error"].mean(),
        "rmse": np.sqrt(group["squared_error"].mean()),
        "bias": group["signed_error"].mean(),
    })


def _summary_metrics(group):
    """Add probabilistic summaries to point metrics."""
    summary = _point_metrics(group)
    for column in ("wis", "coverage_50", "coverage_80", "coverage_95",
                   "width_50", "width_80", "width_95"):
        summary[column] = group[column].mean()
    return summary


def _paired_predictions(predictions):
    """Restrict scores to origin/lead pairs available for every model."""
    pair_sets = []
    for _, group in predictions.groupby("model"):
        pair_sets.append(set(zip(group["origin"], group["horizon"])))
    if not pair_sets:
        return predictions.iloc[0:0]
    common = set.intersection(*pair_sets)
    pairs = list(zip(predictions["origin"], predictions["horizon"]))
    paired = predictions.loc[[pair in common for pair in pairs]]
    if paired.empty:
        raise ValueError("Models have no common origin/lead pairs to score.")
    return paired


def calculate_metrics(predictions, runs, *, reference="seasonal_naive"):
    """Create paired overall, horizon, origin, and resource score tables."""
    predictions = _paired_predictions(predictions)
    overall = (predictions.groupby("model", sort=False)
               .apply(_summary_metrics, include_groups=False)
               .reset_index())
    by_horizon = (predictions.groupby(["model", "horizon"], sort=False)
                  .apply(_point_metrics, include_groups=False)
                  .reset_index())
    by_origin = (predictions.groupby(["model", "origin"], sort=False)
                 .apply(_point_metrics, include_groups=False)
                 .reset_index())
    if reference in overall["model"].values:
        reference_mae = overall.loc[overall["model"] == reference,
                                    "mae"].iloc[0]
        overall["relative_mae"] = overall["mae"] / reference_mae
        reference_horizon = by_horizon.loc[
            by_horizon["model"] == reference, ["horizon", "mae"]
        ].rename(columns={"mae": "reference_mae"})
        by_horizon = by_horizon.merge(reference_horizon, on="horizon",
                                      how="left")
        by_horizon["relative_mae"] = (by_horizon["mae"]
                                      / by_horizon["reference_mae"])
        by_horizon = by_horizon.drop(columns="reference_mae")
    else:
        overall["relative_mae"] = np.nan
        by_horizon["relative_mae"] = np.nan
    common_origins = set(predictions["origin"])
    successful = runs.loc[(runs["status"] == "success")
                          & runs["origin"].isin(common_origins)]
    timing = (successful.groupby("model").agg(
        runtime_mean=("runtime_seconds", "mean"),
        runtime_total=("runtime_seconds", "sum"),
        training_mean=("training_seconds", "mean"),
        inference_mean=("inference_seconds", "mean"),
        adapter_mean=("adapter_seconds", "mean"),
    ).reset_index())
    expected = runs.groupby("model")["status"].size().rename("expected")
    successes = (runs.loc[runs["status"] == "success"]
                 .groupby("model")["origin"].nunique()
                 .rename("successful_origins"))
    overall = (overall.merge(timing, on="model", how="left")
               .merge(expected, on="model", how="left")
               .merge(successes, on="model", how="left"))
    overall["successful_origins"] = overall["successful_origins"].fillna(0)
    overall["success_rate"] = (overall["successful_origins"]
                               / overall["expected"])
    return overall, by_horizon, by_origin


def _file_sha256(path):
    """Hash an input snapshot without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_evaluation(
        *, cases=DEFAULT_CASES, city=None, population=None, output_dir=None,
        origins=6, horizon=14, stride=7, outcome_maturity_days=14,
        models=MODELS, context_days=56, chronos_context=512, period=7,
        epochs=30, batch_size=64, learning_rates=None, seed=2024,
        device="cpu", local_files_only=False, chronos_model=DEFAULT_MODEL,
        target="new_cases"):
    """Run rolling-origin evaluation and save tables, charts, and settings.

    Every origin is reprocessed with ``as_of`` before any model sees it.
    Outcomes come from the final archive, so this is a retrospective backtest
    with revised outcomes, not a reconstruction of historical data vintages.
    """
    if target not in {"new_cases", "active_cases"}:
        raise ValueError("Choose new_cases or active_cases as target.")
    started = time.perf_counter()
    device = str(resolve_device(device))
    models = tuple(models)
    unknown = set(models) - set(MODELS)
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    if "sird" in models:
        if city is not None and population is None:
            raise ValueError("City SIRD evaluation requires population.")
        population = population or PARANA_POPULATION
    if horizon % period and "sparsetsf" in models:
        raise ValueError("SparseTSF requires horizon to be divisible by period.")
    rates = {"cyclenet": 0.01, "sparsetsf": 0.02}
    rates.update(learning_rates or {})
    output_dir = (Path(output_dir) if output_dir is not None
                  else ROOT / "output" / "model_comparison")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "charts").mkdir(exist_ok=True)

    process_options = {
        "city": city, "diagnosis_delay": 5, "recovery_days": 14,
    }
    actuals = process_cases(cases, **process_options)
    origin_dates = make_origins(
        actuals.index, horizon=horizon, count=origins, stride=stride,
        outcome_maturity_days=outcome_maturity_days,
    )
    outcome_cutoff = (actuals.index[-1]
                      - pd.Timedelta(days=outcome_maturity_days))
    pipeline = {}
    pipeline_load_seconds = {}
    loaders = {
        "chronos2": load_chronos2_pipeline, "tirex2": load_tirex2_model,
        "timesfm3": load_timesfm3_model, "mantis2": load_mantis2_model,
    }
    for model in FOUNDATION_MODELS:
        if model not in models:
            continue
        load_started = time.perf_counter()
        options = {"device": device, "local_files_only": local_files_only}
        if model == "chronos2":
            options["model_id"] = chronos_model
        pipeline[model] = loaders[model](**options)
        pipeline_load_seconds[model] = time.perf_counter() - load_started

    predictions = []
    history_rows = []
    run_rows = []
    loss_rows = []
    for origin in origin_dates:
        history = process_cases(cases, as_of=origin, **process_options)
        future_dates = pd.date_range(origin + pd.Timedelta(days=1),
                                     periods=horizon, name="date")
        actual = actuals.loc[future_dates, target]
        origin_history = history[[target]].copy()
        origin_history.insert(0, "origin", origin)
        origin_history.insert(1, "date", origin_history.index)
        history_rows.extend(origin_history.to_dict("records"))
        print(f"Origin {origin.date()}: {len(history)} observations", flush=True)
        def call_model(model):
            return _run_one(
                model, history, horizon=horizon,
                context_days=context_days, chronos_context=chronos_context,
                period=period, epochs=epochs, batch_size=batch_size,
                learning_rates=rates, seed=seed, device=device,
                population=population, pipeline=pipeline, target=target,
            )

        for model in models:
            run = {"origin": origin, "model": model, "status": "success",
                   "error": None}
            model_started = time.perf_counter()
            try:
                forecast, metadata = call_model(model)
                if not forecast.index.equals(future_dates):
                    raise ValueError("Forecast dates do not match the horizon.")
                numeric = forecast.select_dtypes(include="number").to_numpy()
                if not np.isfinite(numeric).all() or (numeric < 0).any():
                    raise ValueError("Forecast values are invalid.")
                run.update(
                    device=metadata.get("device"),
                    trainable_parameters=metadata.get(
                        "trainable_parameters"
                    ),
                    training_windows=metadata.get("training_windows"),
                    final_train_loss=(metadata.get("train_loss") or [np.nan])[-1],
                    training_seconds=metadata.get("fit_seconds", 0.0),
                    inference_seconds=metadata.get("inference_seconds"),
                    model_revision=metadata.get("revision"),
                    chronos_forecasting_version=metadata.get(
                        "chronos_forecasting_version"
                    ),
                )
                for epoch, loss in enumerate(metadata.get("train_loss", []), 1):
                    loss_rows.append({"origin": origin, "model": model,
                                      "epoch": epoch, "loss": loss})
            except Exception as error:  # Record failed origins per model.
                run.update(status="error", error=str(error))
                print(f"  {model}: ERROR {error}", flush=True)
            run["runtime_seconds"] = time.perf_counter() - model_started
            if run["status"] == "success":
                if run["inference_seconds"] is None:
                    run["inference_seconds"] = run["runtime_seconds"]
                run["adapter_seconds"] = max(
                    0, run["runtime_seconds"] - run["training_seconds"]
                    - run["inference_seconds"]
                )
                predictions.extend(_prediction_rows(
                    origin, model, forecast, actual, target=target,
                ))
                print(f"  {model}: {run['runtime_seconds']:.3f}s", flush=True)
            run_rows.append(run)

    if not predictions:
        raise RuntimeError("All model forecasts failed; no metrics to save.")
    prediction_frame = add_probabilistic_scores(pd.DataFrame(predictions))
    histories = pd.DataFrame(history_rows)
    runs = pd.DataFrame(run_rows)
    history = pd.DataFrame(
        loss_rows, columns=["origin", "model", "epoch", "loss"]
    )
    metrics, by_horizon, by_origin = calculate_metrics(prediction_frame, runs)
    chronos_provenance = next((run for run in run_rows
                               if run["model"] == "chronos2"
                               and run["status"] == "success"), {})
    config = {
        "created_at": datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
        "cases": str(Path(cases).resolve()),
        "cases_sha256": _file_sha256(cases),
        "city": city, "population": population,
        "origins": [str(origin.date()) for origin in origin_dates],
        "horizon": horizon, "stride": stride, "models": list(models),
        "target": target,
        "outcome_maturity_days": outcome_maturity_days,
        "outcome_cutoff": str(outcome_cutoff.date()),
        "context_days": context_days, "chronos_context": chronos_context,
        "period": period, "epochs": epochs, "batch_size": batch_size,
        "learning_rates": rates, "seed": seed, "device": device,
        "chronos_model": chronos_model,
        "chronos_revision": chronos_provenance.get("model_revision"),
        "chronos_forecasting_version": chronos_provenance.get(
            "chronos_forecasting_version"
        ),
        "local_files_only": local_files_only,
        "chronos_load_seconds": pipeline_load_seconds,
        "hardware": platform.machine(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "torch_version": torch.__version__,
        "evaluation_seconds": time.perf_counter() - started,
        "design": (
            "retrospective rolling-origin with revised outcomes and an "
            "explicit outcome-maturity buffer"
        ),
        "timing_scope": (
            "Per-origin model fit and inference only; excludes case "
            "processing, model download/load, plotting, and scoring."
        ),
    }
    results = EvaluationResults(
        output_dir=output_dir, config=config, actuals=actuals,
        histories=histories, predictions=prediction_frame, metrics=metrics,
        by_horizon=by_horizon, by_origin=by_origin, runs=runs,
        history=history,
    )
    save_evaluation(results)
    save_charts(results)
    return results


def save_evaluation(results):
    """Write all evaluation tables as notebook-readable CSV files."""
    output = results.output_dir
    results.actuals.to_csv(output / "actuals.csv")
    for name in ("histories", "predictions", "metrics", "by_horizon",
                 "by_origin", "runs", "history"):
        frame = getattr(results, name)
        frame.to_csv(output / f"{name}.csv", index=False)
    (output / "run.json").write_text(
        json.dumps(results.config, indent=2) + "\n", encoding="utf-8"
    )


def load_evaluation(output_dir=None):
    """Load a saved evaluation without rerunning any model."""
    output_dir = (Path(output_dir) if output_dir is not None
                  else ROOT / "output" / "model_comparison")
    tables = {}
    for name in ("histories", "predictions", "metrics", "by_horizon",
                 "by_origin", "runs", "history"):
        table = pd.read_csv(output_dir / f"{name}.csv")
        for column in ("origin", "date"):
            if column in table:
                table[column] = pd.to_datetime(table[column])
        tables[name] = table
    actuals = pd.read_csv(output_dir / "actuals.csv", index_col="date",
                          parse_dates=True)
    config = json.loads((output_dir / "run.json").read_text(
        encoding="utf-8"
    ))
    return EvaluationResults(output_dir=output_dir, config=config,
                             actuals=actuals, **tables)


def _model_order(frame):
    """Use the registry order for consistent plot legends."""
    return [model for model in MODELS if model in set(frame["model"])]


def plot_overall_metrics(results, path=None):
    """Plot overall MAE and RMSE for every successful model."""
    metrics = results.metrics.sort_values("mae")
    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    positions = np.arange(len(metrics))
    axis.bar(positions - 0.2, metrics["mae"], width=0.4, label="MAE")
    axis.bar(positions + 0.2, metrics["rmse"], width=0.4, label="RMSE")
    axis.set_xticks(positions, [MODEL_LABELS.get(model, model)
                                for model in metrics["model"]], rotation=25)
    axis.set_ylabel("Error (daily cases)")
    axis.set_title("Rolling-origin point forecast performance")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    return _finish_plot(fig, path)


def plot_mae_by_horizon(results, path=None):
    """Plot MAE separately for each forecast lead."""
    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for model in _model_order(results.by_horizon):
        rows = results.by_horizon[results.by_horizon["model"] == model]
        axis.plot(rows["horizon"], rows["mae"], marker="o", markersize=3,
                  label=MODEL_LABELS.get(model, model))
    axis.set(xlabel="Forecast lead (days)", ylabel="MAE (daily cases)",
             xticks=range(1, int(results.by_horizon["horizon"].max()) + 1),
             title="Error by forecast horizon")
    axis.legend(ncol=2)
    axis.grid(alpha=0.25)
    return _finish_plot(fig, path)


def plot_origin_mae(results, path=None):
    """Plot origin-level MAE to expose epidemic-regime variation."""
    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for model in _model_order(results.by_origin):
        rows = results.by_origin[results.by_origin["model"] == model]
        axis.plot(rows["origin"], rows["mae"], marker="o",
                  label=MODEL_LABELS.get(model, model))
    axis.set(xlabel="Forecast origin", ylabel="MAE (daily cases)",
             title="Performance across rolling origins")
    axis.tick_params(axis="x", rotation=25)
    axis.legend(ncol=2)
    axis.grid(alpha=0.25)
    return _finish_plot(fig, path)


def plot_training_loss(results, path=None):
    """Plot mean and range of trainable-model losses across origins."""
    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    history = results.history
    if history.empty:
        axis.text(0.5, 0.5, "No trainable models in this run",
                  ha="center", va="center", transform=axis.transAxes)
    for model in _model_order(history):
        rows = history[history["model"] == model]
        grouped = rows.groupby("epoch")["loss"]
        mean = grouped.mean()
        minimum = grouped.min()
        maximum = grouped.max()
        label = MODEL_LABELS.get(model, model)
        axis.plot(mean.index, mean, marker="o", markersize=3, label=label)
        axis.fill_between(mean.index, minimum, maximum, alpha=0.15)
    axis.set(xlabel="Epoch", ylabel="Training MSE (log1p scale)",
             title="Training loss across rolling origins")
    if not history.empty:
        axis.legend()
    axis.grid(alpha=0.25)
    return _finish_plot(fig, path)


def plot_latest_forecasts(results, path=None):
    """Plot the latest origin's forecasts, actual outcomes, and intervals."""
    predictions = results.predictions
    origin = predictions["origin"].max()
    rows = predictions[predictions["origin"] == origin]
    target = results.config.get("target", "new_cases")
    history = (results.histories[results.histories["origin"] == origin]
               .set_index("date")[target].tail(56))
    actual = rows.drop_duplicates("date").set_index("date")["actual"]
    fig, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    axis.plot(history.index, history, color="black", label="Observed at origin")
    axis.plot(actual.index, actual, color="black", linewidth=2.5,
              linestyle=":", label="Revised outcome")
    for model in _model_order(rows):
        model_rows = rows[rows["model"] == model].set_index("date")
        axis.plot(model_rows.index, model_rows["prediction"], marker="o",
                  markersize=3, label=MODEL_LABELS.get(model, model))
        if model == "chronos2" and {"q0.1", "q0.9"} <= set(model_rows):
            axis.fill_between(model_rows.index, model_rows["q0.1"],
                              model_rows["q0.9"], alpha=0.12)
    axis.axvline(origin, color="gray", alpha=0.5)
    target_label = ("Active cases" if results.config.get("target") ==
                    "active_cases" else "Daily new cases")
    axis.set(ylabel=target_label,
             title=f"Forecasts from {origin.date()} (80% Chronos-2 band)")
    axis.tick_params(axis="x", rotation=25)
    axis.legend(ncol=2)
    axis.grid(alpha=0.25)
    return _finish_plot(fig, path)


def plot_runtime(results, path=None):
    """Plot mean training and inference time for each model."""
    runs = results.runs[results.runs["status"] == "success"]
    timing = runs.groupby("model")[["training_seconds", "inference_seconds",
                                    "adapter_seconds"]].mean()
    timing["total"] = timing.sum(axis=1)
    timing = timing.sort_values("total")
    labels = [MODEL_LABELS.get(model, model) for model in timing.index]
    fig, axis = plt.subplots(figsize=(9, 4.5), layout="constrained")
    axis.bar(labels, timing["training_seconds"], label="Training/fitting")
    axis.bar(labels, timing["inference_seconds"],
             bottom=timing["training_seconds"], label="Inference/projection")
    axis.bar(labels, timing["adapter_seconds"],
             bottom=timing["training_seconds"] + timing["inference_seconds"],
             label="Adapter/other")
    axis.set(ylabel="Mean seconds per origin",
             title="Training and inference time")
    axis.tick_params(axis="x", rotation=25)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    return _finish_plot(fig, path)


def _finish_plot(fig, path):
    """Save a chart when requested while keeping it notebook-displayable."""
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def save_charts(results):
    """Save the standard comparison charts and close their figures."""
    charts = (
        (plot_overall_metrics, "overall_metrics.png"),
        (plot_mae_by_horizon, "mae_by_horizon.png"),
        (plot_origin_mae, "mae_by_origin.png"),
        (plot_training_loss, "training_loss.png"),
        (plot_latest_forecasts, "latest_forecasts.png"),
        (plot_runtime, "training_inference_time.png"),
    )
    for function, filename in charts:
        fig = function(results, results.output_dir / "charts" / filename)
        plt.close(fig)


def build_parser():
    """Define the rolling-origin evaluation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--city")
    parser.add_argument("--population", type=int)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output" / "model_comparison")
    parser.add_argument("--origins", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--target", choices=("new_cases", "active_cases"),
                        default="new_cases")
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--outcome-maturity-days", type=int, default=14)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--context-days", type=int, default=56)
    parser.add_argument("--chronos-context", type=int, default=512)
    parser.add_argument("--period", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def main(argv=None):
    """Run evaluation from the command line and print its output folder."""
    args = build_parser().parse_args(argv)
    results = run_evaluation(
        cases=args.cases, city=args.city, population=args.population,
        output_dir=args.output, origins=args.origins, horizon=args.horizon,
        stride=args.stride, outcome_maturity_days=args.outcome_maturity_days,
        models=args.models, target=args.target,
        context_days=args.context_days, chronos_context=args.chronos_context,
        period=args.period, epochs=args.epochs, batch_size=args.batch_size,
        seed=args.seed, device=args.device,
        local_files_only=args.local_files_only,
    )
    print(f"\nSaved evaluation to {results.output_dir}")
    print(results.metrics[["model", "mae", "rmse", "relative_mae"]]
          .to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
