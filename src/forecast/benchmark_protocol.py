"""Frozen chronological splits, search spaces, and benchmark metrics."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = (
    "sird",
    "mantis2",
    "sparsetsf",
    "cyclenet",
    "timesfm3",
    "chronos2",
    "tirex2",
    "sklearn_mlp",
    "sklearn_mlp_reconstruction",
    "pytorch_mlp",
    "arima",
    "pytorch_mlp_sim",
)
LABELS = dict(
    zip(
        MODELS,
        (
            "SIRD",
            "Mantis 2",
            "SparseTSF",
            "CycleNet",
            "TimesFM-3",
            "Chronos-2",
            "TiRex-2",
            "sklearn MLP",
            "sklearn MLP + Reconstruction",
            "PyTorch MLP",
            "ARIMA",
            "PyTorch MLP + Sim",
        ),
    )
)
FOUNDATION = {"mantis2", "timesfm3", "chronos2", "tirex2"}
STOCHASTIC = set(MODELS) - FOUNDATION - {"sird", "arima"}
SEEDS = (42, 43, 44)
HORIZON = 30
CONTEXTS = (14, 30, 60)
LONG_CONTEXTS = (*CONTEXTS, 512, 1024)


def digest(value):
    """Hash a JSON-compatible protocol or configuration canonically."""
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def write_json(path, value):
    """Atomically replace a JSON artifact after successful computation."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(
            value,
            indent=2,
            allow_nan=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def baseline(name):
    """Notebook architectures and original model defaults, at horizon 30."""
    config = {"context_days": 30}
    if name in FOUNDATION:
        return {"context_days": 512}
    if name == "sird":
        return {"context_days": 14}
    if name == "arima":
        return dict(config, order=[1, 1, 0])
    if name.startswith("sklearn"):
        reconstruction = name.endswith("reconstruction")
        return dict(
            config,
            hidden_sizes=[64 if reconstruction else 32] * 3,
            alpha=0.0001,
        )
    if name.startswith("pytorch"):
        return dict(
            config,
            hidden_sizes=[256] * 5,
            learning_rate=0.001,
            dropout=0.1,
            reconstruction_weight=(100 if name.endswith("sim") else 10),
            batch_size=24,
            max_epochs=500,
            patience=40,
            weight_decay=0.0001,
            simulation_curves=3000,
        )
    config.update(
        context_days=56,
        model_type="linear",
        log_transform=True,
        learning_rate=0.01 if name == "cyclenet" else 0.02,
        batch_size=64,
        epochs=30,
    )
    if name == "cyclenet":
        config["use_revin"] = True
    return config


def suggest_config(trial, name):
    """Sample the predeclared space, without consulting archived winners."""
    config = baseline(name)
    config["context_days"] = trial.suggest_categorical(
        "context_days",
        LONG_CONTEXTS if name in FOUNDATION else CONTEXTS,
    )
    if name in FOUNDATION or name == "sird":
        return config
    if name == "arima":
        config["order"] = [
            trial.suggest_int("p", 0, 3),
            trial.suggest_int("d", 0, 2),
            trial.suggest_int("q", 0, 3),
        ]
    elif name.startswith("sklearn"):
        config["hidden_sizes"] = [
            trial.suggest_categorical(
                "width",
                [32, 64, 128],
            )
        ] * 3
        config["alpha"] = trial.suggest_float("alpha", 0.00001, 0.01, log=True)
    elif name.startswith("pytorch"):
        architecture = trial.suggest_categorical(
            "architecture",
            ["notebook", "compact"],
        )
        config.update(
            hidden_sizes=(
                [256] * 5
                if architecture == "notebook"
                else [96, 96, 64, 32, 16]
            ),
            learning_rate=trial.suggest_float(
                "learning_rate",
                0.0003,
                0.003,
                log=True,
            ),
            dropout=trial.suggest_categorical("dropout", [0.0, 0.1, 0.2]),
            reconstruction_weight=trial.suggest_categorical(
                "reconstruction_weight",
                [10, 100, 1000],
            ),
        )
    else:
        rate = config["learning_rate"]
        config.update(
            model_type=trial.suggest_categorical(
                "model_type",
                ["linear", "mlp"],
            ),
            learning_rate=trial.suggest_float(
                "learning_rate",
                rate / 3,
                rate * 3,
                log=True,
            ),
            batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
            epochs=trial.suggest_categorical("epochs", [20, 30, 50]),
            log_transform=trial.suggest_categorical(
                "log_transform",
                [True, False],
            ),
        )
        if config["model_type"] == "mlp":
            config["hidden_size"] = trial.suggest_categorical(
                "hidden_size",
                [32, 64, 128],
            )
        if name == "cyclenet":
            config["use_revin"] = trial.suggest_categorical(
                "use_revin",
                [True, False],
            )
    return config


def mandatory_params(name, context):
    """Enqueue default-like candidates to guarantee context coverage."""
    config = baseline(name)
    params = {"context_days": context}
    if name == "arima":
        params.update(p=1, d=1, q=0)
    elif name.startswith("sklearn"):
        params["width"] = config["hidden_sizes"][0]
        params["alpha"] = config["alpha"]
    elif name.startswith("pytorch"):
        params.update(
            architecture="notebook",
            learning_rate=0.001,
            dropout=0.1,
            reconstruction_weight=config["reconstruction_weight"],
        )
    elif name in {"cyclenet", "sparsetsf"}:
        params.update(
            {
                key: config[key]
                for key in (
                    "model_type",
                    "learning_rate",
                    "batch_size",
                    "epochs",
                    "log_transform",
                )
            }
        )
        if name == "cyclenet":
            params["use_revin"] = True
    return params


class BenchmarkData:
    """Keep chronological boundaries separate from model context lengths."""

    def __init__(self, daily):
        self.daily = daily.sort_index().copy()
        index = self.daily.index
        if not index.equals(pd.date_range(index[0], periods=len(index))):
            raise ValueError("Expected a unique, complete daily index.")
        values = self.daily.active_cases.to_numpy(dtype=float)
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Active cases must be finite and nonnegative.")
        self.development_end = int(len(index) * 0.8)
        self.train_end = int(self.development_end * 0.8)
        if self.train_end < 90 or len(index) - self.development_end < 30:
            raise ValueError("Insufficient data for this protocol.")

    def positions(self, part):
        """Return forecast starts with whole targets inside one partition."""
        bounds = {
            "train": (60, self.train_end),
            "development": (60, self.development_end),
            "validation": (self.train_end, self.development_end),
            "test": (self.development_end, len(self.daily)),
        }
        start, end = bounds[part]
        return np.arange(start, end - HORIZON + 1)

    def windows(self, part, context):
        """Extract past-only, input-scaled windows on shared origins."""
        from sklearn.preprocessing import StandardScaler

        values = self.daily.active_cases.to_numpy(dtype=float)
        inputs, targets, means, scales = [], [], [], []
        positions = self.positions(part)
        for start in positions:
            if start < context:
                raise ValueError("Learned inputs require genuine history.")
            past = values[start - context : start]
            scaler = StandardScaler().fit(past[:, None])
            inputs.append(scaler.transform(past[:, None]).ravel())
            target = values[start : start + HORIZON]
            targets.append(scaler.transform(target[:, None]).ravel())
            means.append(float(scaler.mean_[0]))
            scales.append(float(scaler.scale_[0]))
        return dict(
            x=np.asarray(inputs, dtype=np.float32),
            y=np.asarray(targets, dtype=np.float32),
            raw_x=np.stack([values[i - context : i] for i in positions]),
            raw_y=np.stack([values[i : i + HORIZON] for i in positions]),
            mean=np.asarray(means)[:, None],
            scale=np.asarray(scales)[:, None],
            positions=positions,
        )

    def description(self):
        """Record exact dates and counts before tuning starts."""
        bounds = {
            "train": (0, self.train_end),
            "validation": (self.train_end, self.development_end),
            "test": (self.development_end, len(self.daily)),
        }
        return {
            name: dict(
                days=b - a,
                start=str(self.daily.index[a].date()),
                end=str(self.daily.index[b - 1].date()),
                origins=len(self.positions(name)),
            )
            for name, (a, b) in bounds.items()
        }


def metrics(actual, predicted):
    """Compute origin/lead metrics in cases; percentages use denominator >=1."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid predictions or target shape.")
    error = np.abs(actual - predicted)
    return dict(
        mae=float(error.mean()),
        mape_percent=float(
            (error / np.maximum(np.abs(actual), 1)).mean() * 100
        ),
        wape_percent=float(error.sum() / max(np.abs(actual).sum(), 1) * 100),
    )


def prediction_frame(data, part, predictions, seed):
    """Build an auditable origin/lead table with exact target dates."""
    starts = data.positions(part)
    values = data.daily.active_cases.to_numpy(dtype=float)
    actual = np.stack([values[i : i + HORIZON] for i in starts])
    if predictions.shape != actual.shape:
        raise ValueError("Forecast must have exactly 30 leads per origin.")
    metrics(actual, predictions)
    return pd.DataFrame(
        dict(
            seed=seed,
            origin=np.repeat(data.daily.index[starts - 1], HORIZON),
            date=np.concatenate(
                [data.daily.index[i : i + HORIZON] for i in starts]
            ),
            lead=np.tile(np.arange(1, HORIZON + 1), len(starts)),
            actual=actual.ravel(),
            prediction=predictions.ravel(),
        )
    )
