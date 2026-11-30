"""Tune, freeze, evaluate, and report a retrospective 30-day benchmark."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import optuna
import torch
from threadpoolctl import threadpool_limits

from src.controls.app import DEFAULT_CASES
from src.data.processing.cases import process_cases
from src.forecast.benchmark_engine import Engine, save_model
from src.forecast.benchmark_protocol import (
    BenchmarkData,
    CONTEXTS,
    FOUNDATION,
    LONG_CONTEXTS,
    MODELS,
    SEEDS,
    STOCHASTIC,
    baseline,
    digest,
    mandatory_params,
    metrics,
    prediction_frame,
    suggest_config,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
VERSION = "chronological-active-v1"


def source_hash():
    """Include model/data implementation and dependency definitions in resume."""
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths += [Path(__file__), ROOT / "pyproject.toml", ROOT / "uv.lock"]
    result = hashlib.sha256()
    for path in paths:
        result.update(str(path.relative_to(ROOT)).encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def environment():
    """Capture installed versions and checkpoint behavior for reproducibility."""
    packages = {}
    for name in (
        "numpy",
        "pandas",
        "torch",
        "scikit-learn",
        "statsmodels",
        "optuna",
        "chronos-forecasting",
        "timesfm",
        "tirex-2",
        "mantis",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return dict(
        python=platform.python_version(),
        packages=packages,
        platform=platform.platform(),
        device="cpu",
    )


def manifest_for(cases, data, trials):
    """Freeze all externally configurable protocol inputs before tuning."""
    return dict(
        version=VERSION,
        cases_sha256=hashlib.sha256(cases.read_bytes()).hexdigest(),
        source_sha256=source_hash(),
        environment=environment(),
        target="active_cases",
        forecast_days=30,
        split=data.description(),
        trial_budget=trials,
        contexts=list(CONTEXTS),
        foundation_contexts=list(LONG_CONTEXTS),
        seeds=list(SEEDS),
        models=list(MODELS),
        objective="validation MAPE; denominator >=1 case",
        training="one development refit, frozen during test",
        interpretation="retrospective revised archive; previously examined dates",
        pretraining_overlap="unknown; not claimed to be unseen by pretraining",
    )


def ensure_manifest(output, manifest):
    """Reject reuse with a changed dataset, code, environment, or protocol."""
    path = output / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Protocol differs: use a new output directory.")
    else:
        if any(output.iterdir()):
            raise ValueError("New experiment output must be empty.")
        write_json(path, manifest)


def validate_frozen(output):
    """Require selections for every model before any test prediction."""
    frozen_path = output / "frozen.json"
    if not frozen_path.is_file():
        raise ValueError("Tune and freeze every model before test evaluation.")
    frozen = json.loads(frozen_path.read_text())
    selections = {
        name: json.loads((output / name / "selection.json").read_text())
        for name in MODELS
    }
    protocol = json.loads((output / "protocol.json").read_text())
    actual = digest(dict(protocol=protocol, selections=selections))
    if frozen["sha256"] != actual:
        raise ValueError("Frozen selection/protocol hash mismatch.")
    return selections


def evaluate_validation(engine, output, name, config, seed):
    """Cache validation runs by effective config and independent seed."""
    folder = output / name / "validation" / digest(config) / str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    score_path = folder / "result.json"
    if score_path.exists():
        result = json.loads(score_path.read_text())
        if result["config"] != config or result["seed"] != seed:
            raise ValueError("Validation cache identity mismatch.")
        return result
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prediction, metadata, model = engine.run(
            name,
            config,
            "validation",
            seed,
        )
    frame = prediction_frame(engine.data, "validation", prediction, seed)
    score = metrics(frame.actual.to_numpy(), frame.prediction.to_numpy())
    frame.to_csv(folder / "predictions.csv", index=False)
    save_model(folder / "model", model)
    write_json(folder / "training.json", metadata)
    write_json(folder / "warnings.json", [str(w.message) for w in caught])
    result = dict(
        config=config,
        seed=seed,
        metrics=score,
        epochs=metadata.get("best_epoch"),
    )
    write_json(score_path, result)
    return result


def successful_configs(study):
    """Return unique completed candidates, excluding failed/duplicate trials."""
    return {
        digest(t.user_attrs["config"]): t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    }


def tune_model(engine, output, name, trials):
    """Release SQLite connections on success and failure, also on Windows."""
    folder = output / name
    folder.mkdir(exist_ok=True)
    if (folder / "selection.json").exists():
        return
    storage = optuna.storages.RDBStorage(
        "sqlite:///" + (folder / "optuna.db").resolve().as_posix(),
    )
    try:
        return _tune_model(engine, output, name, trials, storage)
    finally:
        storage.remove_session()
        storage.engine.dispose()


def _tune_model(engine, output, name, trials, storage):
    """Run a finite context grid or a guaranteed-coverage TPE search."""
    folder = output / name
    folder.mkdir(exist_ok=True)
    if (folder / "selection.json").exists():
        return
    contexts = LONG_CONTEXTS if name in FOUNDATION else CONTEXTS
    finite = name in FOUNDATION or name == "sird"
    budget = len(contexts) if finite else trials
    study = optuna.create_study(
        study_name=VERSION + "-" + name,
        storage=storage,
        direction="minimize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.NopPruner(),
    )
    # An interrupted RUNNING trial cannot block context coverage on resume.
    for trial in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
    baseline_config = baseline(name)
    print("Validating baseline:", name, flush=True)
    evaluate_validation(engine, output, name, baseline_config, 42)

    def objective(trial):
        config = suggest_config(trial, name)
        key = digest(config)
        if key in successful_configs(study):
            raise optuna.TrialPruned("Duplicate effective configuration")
        trial.set_user_attr("config", config)
        try:
            result = evaluate_validation(engine, output, name, config, 42)
        except Exception as error:
            trial.set_user_attr("error", repr(error))
            raise
        trial.set_user_attr("epochs", result["epochs"])
        return result["metrics"]["mape_percent"]

    for context in contexts:
        covered = any(
            t.user_attrs["config"]["context_days"] == context
            for t in successful_configs(study).values()
        )
        if not covered:
            study.enqueue_trial(mandatory_params(name, context))
            study.optimize(objective, n_trials=1, catch=(Exception,))
            covered = any(
                t.user_attrs["config"]["context_days"] == context
                for t in successful_configs(study).values()
            )
            if not covered:
                raise RuntimeError(
                    f"{name}: required context {context} failed; inspect study."
                )
    attempts = 0
    while len(successful_configs(study)) < budget:
        study.optimize(objective, n_trials=1, catch=(Exception,))
        attempts += 1
        if attempts >= budget * 25:
            raise RuntimeError("Search attempt limit reached; inspect study.")
    study.trials_dataframe().to_csv(folder / "trials.csv", index=False)
    optimized = study.best_trial.user_attrs["config"]
    candidates = {}
    seeds = SEEDS if name in STOCHASTIC else (42,)
    for label, config in [
        ("baseline", baseline_config),
        ("optimized", optimized),
    ]:
        runs = [
            evaluate_validation(engine, output, name, config, seed)
            for seed in seeds
        ]
        candidates[label] = dict(
            config=config,
            validation_mape=float(
                np.mean([run["metrics"]["mape_percent"] for run in runs])
            ),
            epochs={str(run["seed"]): run["epochs"] for run in runs},
        )
    selected = (
        "optimized"
        if candidates["optimized"]["validation_mape"]
        < candidates["baseline"]["validation_mape"]
        else "baseline"
    )
    write_json(
        folder / "selection.json",
        dict(
            selected=selected,
            candidates=candidates,
            successful_trials=len(successful_configs(study)),
            selection_rule="lowest mean validation MAPE; baseline wins exact ties",
        ),
    )


def tune(engine, output, trials):
    """Complete all validation selection before sealing the test boundary."""
    if (output / "frozen.json").exists():
        validate_frozen(output)
        return
    for name in MODELS:
        tune_model(engine, output, name, trials)
    protocol = json.loads((output / "protocol.json").read_text())
    selections = {
        name: json.loads((output / name / "selection.json").read_text())
        for name in MODELS
    }
    write_json(
        output / "frozen.json",
        dict(
            sha256=digest(dict(protocol=protocol, selections=selections)),
            frozen_at=datetime.now(ZoneInfo("America/Sao_Paulo")).isoformat(),
        ),
    )


def evaluate(engine, output):
    """Evaluate both sealed candidates; never change the selected label."""
    selections = validate_frozen(output)
    for name, selection in selections.items():
        for label, candidate in selection["candidates"].items():
            folder = output / name / "test" / label
            folder.mkdir(parents=True, exist_ok=True)
            seeds = SEEDS if name in STOCHASTIC else (42,)
            for seed in seeds:
                done = folder / f"{seed}_done.json"
                if done.exists():
                    if (
                        json.loads(done.read_text())["seal"]
                        != json.loads((output / "frozen.json").read_text())[
                            "sha256"
                        ]
                    ):
                        raise ValueError("Test cache seal mismatch.")
                    continue
                print("Evaluating test:", name, label, seed, flush=True)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    predictions, metadata, model = engine.run(
                        name,
                        candidate["config"],
                        "test",
                        seed,
                        epochs=candidate["epochs"].get(str(seed)),
                    )
                frame = prediction_frame(
                    engine.data, "test", predictions, seed
                )
                frame.to_csv(folder / f"{seed}_predictions.csv", index=False)
                save_model(folder / f"{seed}_model", model)
                write_json(folder / f"{seed}_training.json", metadata)
                write_json(
                    folder / f"{seed}_warnings.json",
                    [str(w.message) for w in caught],
                )
                write_json(
                    done,
                    dict(
                        seal=json.loads((output / "frozen.json").read_text())[
                            "sha256"
                        ]
                    ),
                )
    engine.data.daily.to_csv(output / "actuals.csv")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument(
        "--stage", choices=("tune", "evaluate", "report", "all"), default="all"
    )
    result.add_argument(
        "--trials",
        type=int,
        default=20,
        help="Distinct successful trials for non-finite spaces",
    )
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.trials < len(CONTEXTS):
        raise ValueError("Need at least three trials for context coverage.")
    torch.set_num_threads(1)
    data = BenchmarkData(process_cases(args.cases))
    args.output.mkdir(parents=True, exist_ok=True)
    ensure_manifest(args.output, manifest_for(args.cases, data, args.trials))
    engine = Engine(data)
    with threadpool_limits(limits=1):
        if args.stage in {"tune", "all"}:
            tune(engine, args.output, args.trials)
        if args.stage in {"evaluate", "all"}:
            evaluate(engine, args.output)
        if args.stage in {"report", "all"}:
            from src.forecast.benchmark_report import report

            validate_frozen(args.output)
            report(data, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
