"""Resumable rolling-origin Optuna tuning for the Paraná forecast models."""

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import optuna
import pandas as pd
import torch

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from optuna.samplers import GridSampler, RandomSampler, TPESampler
from optuna.trial import TrialState

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_models import (
    _file_sha256, _prediction_rows, _summary_metrics,
    add_probabilistic_scores, make_origins, sird_incidence,
)
from src.controls.app import DEFAULT_CASES, PARANA_POPULATION
from src.data.processing.cases import process_cases
from src.forecast.models.chronos2 import (
    forecast_chronos2, load_chronos2_pipeline,
)
from src.forecast.models.cyclenet import forecast_cyclenet
from src.forecast.models.mantis2 import forecast_mantis2, load_mantis2_model
from src.forecast.models.sird import forecast_sird
from src.forecast.models.sparsetsf import forecast_sparsetsf
from src.forecast.models.timesfm3 import forecast_timesfm3, load_timesfm3_model
from src.forecast.models.tirex2 import forecast_tirex2, load_tirex2_model
from src.forecast.models.torch_common import resolve_device


TUNABLE_MODELS = (
    "sird", "chronos2", "cyclenet", "sparsetsf", "tirex2", "timesfm3",
    "mantis2",
)
NEURAL_MODELS = ("cyclenet", "sparsetsf")
FOUNDATION_MODELS = ("chronos2", "tirex2", "timesfm3", "mantis2")
NEURAL_CONTEXTS = (28, 56, 112, 224)
CHRONOS_CONTEXTS = (28, 56, 128, 256, 512, 1024)
MANTIS_CONTEXTS = (56, 112, 224, 512)
SIRD_FIT_WINDOWS = (7, 14, 21, 28, 42, 56)
SEARCH_SPACE_VERSION = "2026-11-28.3"
DEFAULT_PARAMETERS = {
    "sird": {"fit_days": 14},
    "chronos2": {"context_days": 512},
    "tirex2": {"context_days": 512},
    "timesfm3": {"context_days": 512},
    "mantis2": {"context_days": 512},
    "cyclenet": {
        "context_days": 56, "model_type": "linear", "log_transform": True,
        "use_revin": True, "learning_rate": 0.01, "batch_size": 64,
        "epochs": 30,
    },
    "sparsetsf": {
        "context_days": 56, "model_type": "linear", "log_transform": True,
        "learning_rate": 0.02, "batch_size": 64, "epochs": 30,
    },
}


@dataclass
class OriginDataset:
    """One historical input and its revised future outcomes."""

    origin: pd.Timestamp
    history: pd.DataFrame
    outcomes: pd.Series


@dataclass
class TuningDataset:
    """Cached inner and outer origins sharing one outcome snapshot."""

    actuals: pd.DataFrame
    inner: tuple[OriginDataset, ...]
    outer: tuple[OriginDataset, ...]
    cases_sha256: str
    config: dict


@dataclass
class StudyResult:
    """Best-configuration study and outer evaluation artifacts."""

    study: optuna.Study
    output_dir: Path
    best_params: dict
    inner_predictions: pd.DataFrame
    outer_predictions: pd.DataFrame
    outer_metrics: pd.DataFrame


def make_inner_origins(first_outer, *, count=12, horizon=14, stride=7,
                       gap_days=7):
    """End inner targets before the outer block with a temporal embargo."""
    if count < 1 or horizon < 1 or stride < 1 or gap_days < 0:
        raise ValueError("Invalid inner origins or gap configuration.")
    first_outer = pd.Timestamp(first_outer)
    last = first_outer - pd.Timedelta(days=horizon + gap_days)
    return pd.DatetimeIndex(
        [last - pd.Timedelta(days=stride * offset)
         for offset in reversed(range(count))], name="origin",
    )


def prepare_tuning_dataset(
        *, cases=DEFAULT_CASES, city=None, inner_origins=12,
        outer_origins=6, horizon=14, stride=7, gap_days=7,
        outcome_maturity_days=14, target="new_cases"):
    """Process and cache all histories before starting Optuna."""
    if target not in {"new_cases", "active_cases"}:
        raise ValueError("Choose new_cases or active_cases as target.")
    options = {"city": city, "diagnosis_delay": 5, "recovery_days": 14}
    actuals = process_cases(cases, **options)
    outer_dates = make_origins(
        actuals.index, horizon=horizon, count=outer_origins, stride=stride,
        outcome_maturity_days=outcome_maturity_days,
    )
    inner_dates = make_inner_origins(
        outer_dates[0], count=inner_origins, horizon=horizon, stride=stride,
        gap_days=gap_days,
    )
    datasets = {}
    for origin in (*inner_dates, *outer_dates):
        history = process_cases(cases, as_of=origin, **options)
        dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon)
        datasets[origin] = OriginDataset(
            origin, history, actuals.loc[dates, target]
        )
    config = {
        "cases": str(Path(cases).resolve()), "city": city, "target": target,
        "horizon": horizon, "stride": stride, "gap_days": gap_days,
        "outcome_maturity_days": outcome_maturity_days,
        "outcome_cutoff": str((actuals.index[-1]
                               - pd.Timedelta(days=outcome_maturity_days)).date()),
        "inner_origins": [str(origin.date()) for origin in inner_dates],
        "outer_origins": [str(origin.date()) for origin in outer_dates],
    }
    return TuningDataset(
        actuals, tuple(datasets[date] for date in inner_dates),
        tuple(datasets[date] for date in outer_dates),
        _file_sha256(cases), config,
    )


def suggest_parameters(trial, model, *, max_epochs=50):
    """Suggest a compact, domain-informed model configuration."""
    if model == "sird":
        return {"fit_days": trial.suggest_categorical(
            "fit_days", SIRD_FIT_WINDOWS
        )}
    if model in FOUNDATION_MODELS:
        contexts = MANTIS_CONTEXTS if model == "mantis2" else CHRONOS_CONTEXTS
        return {"context_days": trial.suggest_categorical(
            "context_days", contexts
        )}
    if model not in NEURAL_MODELS:
        raise ValueError(f"Model {model!r} is not tunable.")
    params = {
        "context_days": trial.suggest_categorical(
            "context_days", NEURAL_CONTEXTS
        ),
        "model_type": trial.suggest_categorical(
            "model_type", ["linear", "mlp"]
        ),
        "log_transform": trial.suggest_categorical(
            "log_transform", [True, False]
        ),
        "learning_rate": trial.suggest_float(
            "learning_rate", 1e-4, 3e-2, log=True
        ),
        "batch_size": trial.suggest_categorical(
            "batch_size", [16, 32, 64, 128]
        ),
        "epochs": trial.suggest_int("epochs", 10, max_epochs, step=10),
    }
    if model == "cyclenet":
        params["use_revin"] = trial.suggest_categorical(
            "use_revin", [True, False]
        )
    if params["model_type"] == "mlp":
        params["hidden_size"] = trial.suggest_categorical(
            "hidden_size", [32, 64, 128]
        )
    return params


def forecast_with_config(model, config, history, *, horizon, population,
                         device, seed, pipeline=None, target="new_cases",
                         round_weekly=False):
    """Run one configuration through the common new-case contract."""
    requested_horizon = horizon
    if round_weekly and model in {"sparsetsf", "mantis2"}:
        horizon = ((horizon + 6) // 7) * 7
    if model == "sird":
        observed, compartments, metadata = forecast_sird(
            history, population=population, fit_days=config["fit_days"],
            horizon=horizon, include_timing=True,
        )
        forecast = pd.DataFrame({
            target: (compartments["infected"].to_numpy()
                     if target == "active_cases"
                     else sird_incidence(observed, compartments)),
        }, index=compartments.index)
    elif model in FOUNDATION_MODELS:
        if model == "chronos2":
            _, forecast, metadata = forecast_chronos2(
                history, fit_days=config["context_days"], horizon=horizon,
                pipeline=pipeline, device=device, target=target,
            )
        else:
            forecaster = {
                "tirex2": forecast_tirex2, "timesfm3": forecast_timesfm3,
                "mantis2": forecast_mantis2,
            }[model]
            _, forecast, metadata = forecaster(
                history, fit_days=config["context_days"], horizon=horizon,
                model=pipeline, device=device, target=target,
            )
    elif model in NEURAL_MODELS:
        forecaster = (forecast_cyclenet if model == "cyclenet"
                      else forecast_sparsetsf)
        options = {
            "fit_days": config["context_days"], "horizon": horizon,
            "period": 7, "model_type": config["model_type"], "target": target,
            "hidden_size": config.get("hidden_size", 64),
            "log_transform": config["log_transform"],
            "epochs": config["epochs"], "batch_size": config["batch_size"],
            "learning_rate": config["learning_rate"], "device": device,
            "seed": seed,
        }
        if model == "cyclenet":
            options["use_revin"] = config["use_revin"]
        _, forecast, metadata = forecaster(
            history, population=population, **options,
        )
    elif model in {"sklearn_mlp", "pytorch_mlp", "pytorch_mlp_sim", "arima"}:
        from src.forecast.models.notebook_models import forecast_notebook
        _, forecast, metadata = forecast_notebook(
            model, history, config, horizon=horizon, target=target,
            device=device, seed=seed,
        )
    else:
        raise ValueError(f"Unsupported model {model!r}.")
    metadata.update(requested_horizon=requested_horizon,
                    internal_horizon=horizon, target=target)
    forecast = forecast.iloc[:requested_horizon].copy()
    expected = pd.date_range(history.index[-1] + pd.Timedelta(days=1),
                             periods=requested_horizon, name="date")
    if not forecast.index.equals(expected):
        raise ValueError("Forecast dates do not match the horizon.")
    values = forecast.select_dtypes(include="number").to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Forecast contains invalid values.")
    return forecast, metadata


def evaluate_configuration(model, config, origins, *, horizon=14,
                           population=None, device="cpu", seeds=(2024,),
                           pipeline=None, target="new_cases",
                           round_weekly=False, metadata_path=None):
    """Return long predictions and pooled metrics for one configuration."""
    started = time.perf_counter()
    rows = []
    fit_seconds = 0.0
    inference_seconds = 0.0
    native_inference = False
    calls = 0
    stochastic = (*NEURAL_MODELS, "sklearn_mlp", "pytorch_mlp",
                  "pytorch_mlp_sim")
    seed_values = seeds if model in stochastic else seeds[:1]
    for origin in origins:
        for seed in seed_values:
            forecast, metadata = forecast_with_config(
                model, config, origin.history, horizon=horizon,
                population=population, device=device, seed=seed,
                pipeline=pipeline, target=target, round_weekly=round_weekly,
            )
            origin_rows = _prediction_rows(
                origin.origin, model, forecast, origin.outcomes, target=target,
            )
            if metadata_path is not None:
                with Path(metadata_path).open("a", encoding="utf-8") as log:
                    log.write(json.dumps(dict(metadata,
                                              origin=str(origin.origin),
                                              seed=seed),
                                         default=str) + "\n")
            for row in origin_rows:
                row["seed"] = seed
            rows.extend(origin_rows)
            fit_seconds += metadata.get("fit_seconds", 0.0)
            inference = metadata.get("inference_seconds")
            if inference is not None:
                inference_seconds += inference
                native_inference = True
            calls += 1
    elapsed = time.perf_counter() - started
    predictions = add_probabilistic_scores(pd.DataFrame(rows))
    origin_mae = predictions.groupby("origin")["absolute_error"].mean()
    summary = {
        "mae": predictions["absolute_error"].mean(),
        "rmse": math.sqrt(predictions["squared_error"].mean()),
        "bias": predictions["signed_error"].mean(),
        "origin_mae_std": origin_mae.std(ddof=0),
        "origin_mae_max": origin_mae.max(),
        "runtime_seconds_per_call": elapsed / calls,
        "training_seconds_per_call": fit_seconds / calls,
        "inference_seconds_per_call": (inference_seconds / calls
                                       if native_inference else None),
        "calls": calls,
    }
    nonzero = predictions["actual"].ne(0)
    summary["mape"] = float((100 * predictions.loc[
        nonzero, "absolute_error"
    ] / predictions.loc[nonzero, "actual"].abs()).mean())
    summary["mape_excluded_zeros"] = int((~nonzero).sum())
    return predictions, summary


def metric_tables(predictions):
    """Summarize predictions by seed, origin, and forecast lead."""
    overall = (predictions.groupby(["model", "seed"], sort=False)
               .apply(_summary_metrics, include_groups=False).reset_index())
    by_origin = (predictions.groupby(["model", "seed", "origin"], sort=False)
                 .apply(_summary_metrics, include_groups=False).reset_index())
    by_horizon = (predictions.groupby(["model", "seed", "horizon"], sort=False)
                  .apply(_summary_metrics, include_groups=False).reset_index())
    return overall, by_origin, by_horizon


def save_metric_tables(predictions, prefix, output):
    """Save per-seed, origin, and horizon tables with a common prefix."""
    overall, by_origin, by_horizon = metric_tables(predictions)
    overall.to_csv(output / f"{prefix}_metrics.csv", index=False)
    by_origin.to_csv(output / f"{prefix}_metrics_by_origin.csv", index=False)
    by_horizon.to_csv(output / f"{prefix}_metrics_by_horizon.csv", index=False)


def _sampler(model, name, seed):
    """Use grids for six-point deterministic searches and TPE otherwise."""
    if model == "sird":
        return GridSampler({"fit_days": SIRD_FIT_WINDOWS}, seed=seed)
    if model in FOUNDATION_MODELS:
        contexts = MANTIS_CONTEXTS if model == "mantis2" else CHRONOS_CONTEXTS
        return GridSampler({"context_days": contexts}, seed=seed)
    if name == "random":
        return RandomSampler(seed=seed)
    if name == "tpe":
        return TPESampler(seed=seed, multivariate=True, group=True)
    raise ValueError("sampler must be 'tpe' or 'random'.")


def save_study_charts(study, output_dir):
    """Save Optuna optimization and parameter diagnostics when available."""
    from optuna.visualization import matplotlib as optuna_plots

    completed = [trial for trial in study.trials
                 if trial.state == TrialState.COMPLETE]
    figures = [("optimization_history", optuna_plots.plot_optimization_history)]
    if len(completed) > 1:
        figures.extend((("slice", optuna_plots.plot_slice),
                        ("param_importances", optuna_plots.plot_param_importances)))
    for name, function in figures:
        try:
            artifact = function(study)
            if isinstance(artifact, np.ndarray):
                artifact = artifact.flat[0]
            figure = getattr(artifact, "figure", artifact)
            figure.savefig(output_dir / f"{name}.png", dpi=150)
            plt.close(figure)
        except (ImportError, ValueError, RuntimeError):
            plt.close("all")


def run_study(model, dataset, *, output_dir=None, population=None,
              total_trials=50, max_epochs=50, device="cpu", seeds=(2024,),
              sampler="tpe", search_seed=2024, local_files_only=False):
    """Run or resume a study to a total trial count and save its best result."""
    if model not in TUNABLE_MODELS:
        raise ValueError(f"Choose a model from {TUNABLE_MODELS}.")
    if total_trials < 1 or not seeds:
        raise ValueError("Use at least one total trial and one seed.")
    if model in NEURAL_MODELS and max_epochs < 10:
        raise ValueError("max_epochs must be at least 10.")
    if model == "sparsetsf" and dataset.config["horizon"] % 7:
        raise ValueError("SparseTSF requires a horizon divisible by seven.")
    if model == "mantis2" and (dataset.config["horizon"] % 7
                               or dataset.config["horizon"] > 112):
        raise ValueError("Mantis 2 needs a weekly-multiple horizon <= 112.")
    if model == "sird":
        if dataset.config["city"] is not None and population is None:
            raise ValueError("City SIRD tuning requires an explicit population.")
        population = PARANA_POPULATION if population is None else population
        if population < 1:
            raise ValueError("Population must be positive.")
    device = str(resolve_device(device))
    signature_payload = {
        "dataset": dataset.config, "population": population,
        "seeds": list(seeds), "max_epochs": max_epochs, "sampler": sampler,
        "search_seed": search_seed, "device": device,
        "search_space_version": SEARCH_SPACE_VERSION,
        "optuna_version": optuna.__version__, "torch_version": torch.__version__,
    }
    signature = hashlib.sha256(json.dumps(
        signature_payload, sort_keys=True
    ).encode()).hexdigest()[:10]
    is_grid = model == "sird" or model in FOUNDATION_MODELS
    base_name = f"{model}-{dataset.cases_sha256[:10]}-{signature}"
    output_root = Path(output_dir or ROOT / "output" / "hpo")
    storage = f"sqlite:///{(output_root / 'optuna.db').resolve()}"
    study_name = base_name
    study = optuna.create_study(
        study_name=study_name, storage=storage, direction="minimize",
        sampler=_sampler(model, sampler, search_seed), load_if_exists=True,
    )
    # Failed grid trials look "evaluated" to GridSampler, which then refuses
    # to sample the missing points. Start a fresh grid study in that case.
    failures = [trial for trial in study.trials
                if trial.state == TrialState.FAIL]
    if is_grid and failures:
        study_name = f"{base_name}-retry{len(failures)}"
        study = optuna.create_study(
            study_name=study_name, storage=storage, direction="minimize",
            sampler=_sampler(model, sampler, search_seed),
            load_if_exists=True,
        )
    study.set_user_attr("model", model)
    # This pipeline is sequential; mark interrupted runs failed on resume.
    for stale in list(study.trials):
        if stale.state == TrialState.RUNNING:
            study.tell(stale.number, state=TrialState.FAIL)
    default = dict(DEFAULT_PARAMETERS[model])
    if model in NEURAL_MODELS:
        default["epochs"] = min(default["epochs"], max_epochs)
        if not study.trials:
            study.enqueue_trial(default)
    pipeline = None
    loaders = {
        "chronos2": load_chronos2_pipeline, "tirex2": load_tirex2_model,
        "timesfm3": load_timesfm3_model, "mantis2": load_mantis2_model,
    }
    if model in FOUNDATION_MODELS:
        pipeline = loaders[model](
            device=device, local_files_only=local_files_only
        )
        provenance = getattr(pipeline, "_covid_parana_provenance", {})
        study.set_user_attr("model_revision", provenance.get("revision"))

    def objective(trial):
        params = suggest_parameters(trial, model, max_epochs=max_epochs)
        try:
            _, summary = evaluate_configuration(
                model, params, dataset.inner,
                horizon=dataset.config["horizon"], population=population,
                device=device, seeds=seeds, pipeline=pipeline,
                target=dataset.config.get("target", "new_cases"),
            )
        except Exception as error:
            trial.set_user_attr("error", str(error))
            raise
        for key, value in summary.items():
            trial.set_user_attr(key, value)
        return summary["mae"]

    is_grid = model == "sird" or model in FOUNDATION_MODELS
    grid_size = len(MANTIS_CONTEXTS) if model == "mantis2" else 6
    target = min(total_trials, grid_size) if is_grid else total_trials
    completed = [trial for trial in study.trials
                 if trial.state == TrialState.COMPLETE]
    accounted = len(completed) if is_grid else len(
        [trial for trial in study.trials
         if trial.state in {TrialState.COMPLETE, TrialState.FAIL,
                            TrialState.PRUNED}]
    )
    remaining = max(0, target - accounted)
    print(f"{model}: {len(completed)} complete; {remaining} new trials")
    if remaining:
        study.optimize(
            objective, n_trials=remaining, n_jobs=1, gc_after_trial=True,
            catch=(ValueError, RuntimeError),
        )
    output_dir = output_root / model / study.study_name
    output_dir.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(output_dir / "trials.csv", index=False)
    completed = [trial for trial in study.trials
                 if trial.state == TrialState.COMPLETE]
    if not completed:
        raise RuntimeError(f"No successful {model} trials to evaluate.")
    inner_predictions, inner_summary = evaluate_configuration(
        model, study.best_params, dataset.inner,
        horizon=dataset.config["horizon"], population=population,
        device=device, seeds=seeds, pipeline=pipeline,
        target=dataset.config.get("target", "new_cases"),
    )
    outer_predictions, outer_summary = evaluate_configuration(
        model, study.best_params, dataset.outer,
        horizon=dataset.config["horizon"], population=population,
        device=device, seeds=seeds, pipeline=pipeline,
        target=dataset.config.get("target", "new_cases"),
    )
    inner_predictions.to_csv(output_dir / "inner_predictions.csv", index=False)
    outer_predictions.to_csv(output_dir / "outer_predictions.csv", index=False)
    pd.DataFrame([inner_summary]).to_csv(
        output_dir / "inner_metrics_pooled.csv", index=False
    )
    outer_metrics = pd.DataFrame([outer_summary])
    outer_metrics.to_csv(output_dir / "outer_metrics_pooled.csv", index=False)
    save_metric_tables(inner_predictions, "inner", output_dir)
    save_metric_tables(outer_predictions, "outer", output_dir)
    payload = {
        "study_name": study_name, "model": model,
        "search_space_version": SEARCH_SPACE_VERSION,
        "best_value_inner_mae": study.best_value,
        "best_params": dict(study.best_params),
        "best_trial_user_attrs": study.best_trial.user_attrs,
        "dataset": dataset.config, "cases_sha256": dataset.cases_sha256,
        "population": population if model == "sird" else None,
        "requested_device": device,
        "actual_device": "cpu" if model == "sird" else device,
        "hardware": (torch.cuda.get_device_name(torch.device(device))
                     if device.startswith("cuda") else platform.machine()),
        "seeds": list(seeds), "sampler": sampler,
        "search_seed": search_seed, "max_epochs": max_epochs,
        "target_trials": target, "n_jobs": 1,
        "trial_states": study.trials_dataframe()["state"].value_counts().to_dict(),
        "python_version": platform.python_version(),
        "optuna_version": optuna.__version__, "torch_version": torch.__version__,
        "model_revision": study.user_attrs.get("model_revision"),
        "objective": "pooled inner-origin MAE on original daily count scale",
        "outer_warning": (
            "Reused confirmation origins, not a pristine final test."
        ),
    }
    (output_dir / "best_trial.json").write_text(
        json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
    )
    save_study_charts(study, output_dir)
    return StudyResult(study, output_dir, dict(study.best_params),
                       inner_predictions, outer_predictions, outer_metrics)


def load_study_result(output_dir, model, study_name=None):
    """Load one saved study without deserializing Python objects."""
    model_dir = Path(output_dir) / model
    if study_name is None:
        candidates = [path for path in model_dir.iterdir() if path.is_dir()]
        if len(candidates) != 1:
            raise ValueError(
                f"Specify study_name; found {[path.name for path in candidates]}"
            )
        study_name = candidates[0].name
    output_dir = model_dir / study_name
    payload = json.loads((output_dir / "best_trial.json").read_text())
    tables = {}
    for name in ("trials", "inner_predictions", "outer_predictions",
                 "outer_metrics_pooled", "outer_metrics",
                 "outer_metrics_by_origin", "outer_metrics_by_horizon"):
        frame = pd.read_csv(output_dir / f"{name}.csv")
        for column in ("origin", "date"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        tables[name] = frame
    return payload, tables


def build_parser():
    """Define the resumable Optuna command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--city")
    parser.add_argument("--population", type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "hpo")
    parser.add_argument("--models", nargs="+", choices=TUNABLE_MODELS,
                        default=TUNABLE_MODELS)
    parser.add_argument("--total-trials", type=int, default=50)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--inner-origins", type=int, default=12)
    parser.add_argument("--outer-origins", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--target", choices=("new_cases", "active_cases"),
                        default="new_cases")
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--gap-days", type=int, default=7)
    parser.add_argument("--outcome-maturity-days", type=int, default=14)
    parser.add_argument("--seeds", nargs="+", type=int, default=[2024])
    parser.add_argument("--sampler", choices=("tpe", "random"), default="tpe")
    parser.add_argument("--search-seed", type=int, default=2024)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def main(argv=None):
    """Prepare cached origins and run each requested study sequentially."""
    args = build_parser().parse_args(argv)
    if "sparsetsf" in args.models and args.horizon % 7:
        raise ValueError("SparseTSF requires a horizon divisible by seven.")
    if "mantis2" in args.models and (args.horizon % 7 or args.horizon > 112):
        raise ValueError("Mantis 2 needs a weekly-multiple horizon <= 112.")
    dataset = prepare_tuning_dataset(
        cases=args.cases, city=args.city, inner_origins=args.inner_origins,
        outer_origins=args.outer_origins, horizon=args.horizon,
        stride=args.stride, gap_days=args.gap_days,
        outcome_maturity_days=args.outcome_maturity_days,
        target=args.target,
    )
    for model in args.models:
        result = run_study(
            model, dataset, output_dir=args.output, population=args.population,
            total_trials=args.total_trials, max_epochs=args.max_epochs,
            device=args.device, seeds=tuple(args.seeds), sampler=args.sampler,
            search_seed=args.search_seed,
            local_files_only=args.local_files_only,
        )
        print(f"{model}: inner MAE={result.study.best_value:.3f}; "
              f"outer MAE={result.outer_metrics['mae'].iloc[0]:.3f}; "
              f"params={result.best_params}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
