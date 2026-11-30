"""Model fitting and inference for the chronological benchmark."""

import copy
import random

import numpy as np
import torch
from sklearn.neural_network import MLPRegressor
from statsmodels.tsa.arima.model import ARIMA
from torch.utils.data import DataLoader, TensorDataset

from src.controls.app import PARANA_POPULATION
from src.forecast.benchmark_protocol import FOUNDATION, HORIZON, metrics
from src.forecast.models.notebook_training import (
    ForecastMLP,
    ReconstructionForecastLoss,
    augment_notebook_windows,
)


def seed_everything(seed):
    """Use independent, explicitly recorded streams for every fitted model."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def restore(values, windows):
    """Undo an input-only StandardScaler and constrain counts to zero."""
    return np.maximum(values * windows["scale"] + windows["mean"], 0)


def weekly_context(history, requested):
    """Weekly active-case means anchored at the forecast origin, NaN padded."""
    real = np.asarray(history[-requested:], dtype=float)
    chunks = [real[max(0, end - 7) : end] for end in range(len(real), 0, -7)][
        ::-1
    ]
    weekly = np.array([chunk.mean() for chunk in chunks], dtype=np.float32)
    missing = max(0, 8 - len(weekly))
    return np.pad(weekly, (missing, 0), constant_values=np.nan), dict(
        requested_days=requested,
        real_days=len(real),
        missing_days=max(0, requested - len(real)),
        native_weeks=len(weekly) + missing,
        masked_weeks=missing,
        oldest_week_days=len(chunks[0]),
        adaptation="weekly means; partial oldest week; missing weeks NaN",
    )


def fit_arima(history, order):
    """Retry numerical convergence for the same ARIMA likelihood."""
    model = ARIMA(history, order=tuple(order))
    attempts = []
    for optimizer in ("lbfgs", "bfgs", "powell"):
        fitted = model.fit(
            method_kwargs={"maxiter": 500, "method": optimizer}
        )
        converged = bool(fitted.mle_retvals.get("converged", True))
        attempts.append(dict(optimizer=optimizer, converged=converged))
        if converged:
            return fitted, attempts
    raise ValueError(f"ARIMA did not converge: {attempts}")


class Engine:
    """Cache frozen checkpoints; learned models are fitted once per call."""

    def __init__(self, data):
        self.data = data
        self.loaded = {}
        self.synthetic = {}

    def load_foundation(self, name):
        if name not in self.loaded:
            from src.forecast.models.chronos2 import load_chronos2_pipeline
            from src.forecast.models.mantis2 import load_mantis2_model
            from src.forecast.models.timesfm3 import load_timesfm3_model
            from src.forecast.models.tirex2 import load_tirex2_model

            loaders = dict(
                chronos2=load_chronos2_pipeline,
                mantis2=load_mantis2_model,
                timesfm3=load_timesfm3_model,
                tirex2=load_tirex2_model,
            )
            # Keep one large checkpoint resident at a time on this computer.
            self.loaded.clear()
            self.loaded[name] = loaders[name](
                device="cpu",
                local_files_only=True,
            )
        return self.loaded[name]

    def run(self, name, config, part, seed=42, epochs=None):
        """Fit on train/development and predict validation/test respectively."""
        seed_everything(seed)
        if part not in {"validation", "test"}:
            raise ValueError("Only validation and test can be scored.")
        if name in FOUNDATION or name in {"sird", "arima"}:
            return self.point_predictions(name, config, part)
        train_part = "train" if part == "validation" else "development"
        context = config["context_days"]
        train = self.data.windows(train_part, context)
        target = self.data.windows(part, context)
        if name.startswith("sklearn"):
            y = train["y"]
            if name.endswith("reconstruction"):
                y = np.concatenate([train["x"], y], axis=1)
            model = MLPRegressor(
                hidden_layer_sizes=tuple(config["hidden_sizes"]),
                activation="tanh",
                solver="lbfgs",
                max_iter=3000,
                random_state=seed,
                alpha=config["alpha"],
            ).fit(train["x"], y)
            prediction = restore(model.predict(target["x"])[:, -30:], target)
            return (
                prediction,
                dict(
                    training_windows=len(y),
                    iterations=int(model.n_iter_),
                    context_days=context,
                ),
                model,
            )
        return self.fit_torch(name, config, train, target, part, epochs)

    def fit_torch(self, name, config, train, target, part, epochs):
        """Select MAPE checkpoints on validation; use fixed epochs on test."""
        from src.forecast.models.cyclenet import CycleNet
        from src.forecast.models.sparsetsf import SparseTSF

        context = config["context_days"]
        is_mlp = name.startswith("pytorch")
        native = ((context + 6) // 7) * 7 if name == "sparsetsf" else context
        if is_mlp:
            model = ForecastMLP(
                context,
                context + HORIZON,
                config["hidden_sizes"],
                config["dropout"],
            )
            criterion = ReconstructionForecastLoss(
                forecast_size=HORIZON,
                reconstruction_weight=config["reconstruction_weight"],
            )
            tx = train["x"]
            ty = np.concatenate([tx, train["y"]], axis=1)
            vx = target["x"]
            indices = np.zeros(len(tx), dtype="int64")
            vi = np.zeros(len(vx), dtype="int64")
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config["learning_rate"],
                weight_decay=config["weight_decay"],
            )
        else:
            kwargs = dict(
                period=7,
                model_type=config["model_type"],
                hidden_size=config.get("hidden_size", 64),
            )
            model = (
                SparseTSF(native, 35, **kwargs)
                if name == "sparsetsf"
                else CycleNet(
                    context, HORIZON, **kwargs, use_revin=config["use_revin"]
                )
            )
            tx, ty, indices = self.cycle_arrays(train, native, config)
            vx, _, vi = self.cycle_arrays(target, native, config)
            criterion = torch.nn.MSELoss()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=config["learning_rate"],
            )
        synthetic_count = 0
        if name.endswith("_sim"):
            key = (context, config["simulation_curves"])
            if key not in self.synthetic:
                _, sx, sy = augment_notebook_windows(
                    train["x"],
                    train["y"],
                    batch_size=config["batch_size"],
                    curves=config["simulation_curves"],
                )
                self.synthetic[key] = (sx, sy)
            # The shared notebook helper uses generation seed 42 exclusively.
            synthetic_x, synthetic_y = self.synthetic[key]
            tx = np.concatenate([train["x"], synthetic_x])
            ty = np.concatenate([train["y"], synthetic_y])
            ty = np.concatenate([tx, ty], axis=1)
            indices = np.zeros(len(tx), dtype="int64")
            synthetic_count = len(synthetic_x)
        loader = DataLoader(
            TensorDataset(
                torch.tensor(tx), torch.tensor(ty), torch.tensor(indices)
            ),
            batch_size=config["batch_size"],
            shuffle=True,
            num_workers=0,
        )
        validation_x = torch.tensor(vx)
        validation_i = torch.tensor(vi)

        def forward(x, index):
            result = model(x, index) if name == "cyclenet" else model(x)
            return result if is_mlp else result[:, :HORIZON]

        maximum = config["max_epochs"] if is_mlp else config["epochs"]
        if part == "test":
            if epochs is None or epochs < 1:
                raise ValueError("Test refits require frozen epoch counts.")
            maximum = epochs
        best, best_epoch, stale, state = float("inf"), 0, 0, None
        history = []
        for epoch in range(1, maximum + 1):
            model.train()
            total = 0.0
            for bx, by, bi in loader:
                optimizer.zero_grad(set_to_none=True)
                output = forward(bx, bi)
                loss = criterion(output, by)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss.")
                loss.backward()
                if is_mlp:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(bx)
            row = dict(epoch=epoch, loss=total / len(tx))
            if part == "validation":
                prediction = self.torch_predict(
                    model,
                    forward,
                    validation_x,
                    validation_i,
                    target,
                    config,
                    is_mlp,
                )
                actual = target["raw_y"]
                score = metrics(actual, prediction)["mape_percent"]
                row["validation_mape"] = score
                if score < best:
                    best, best_epoch, stale = score, epoch, 0
                    state = copy.deepcopy(model.state_dict())
                else:
                    stale += 1
            history.append(row)
            if part == "validation" and is_mlp and stale >= config["patience"]:
                break
        if part == "validation":
            model.load_state_dict(state)
        prediction = self.torch_predict(
            model,
            forward,
            validation_x,
            validation_i,
            target,
            config,
            is_mlp,
        )
        return (
            prediction,
            dict(
                history=history,
                best_epoch=(best_epoch if part == "validation" else maximum),
                training_windows=len(train["x"]),
                synthetic_windows=synthetic_count,
                simulation_seed=42 if synthetic_count else None,
                requested_input=context,
                native_input=native,
                input_padding=("edge" if native > context else "none"),
                native_horizon=HORIZON if name != "sparsetsf" else 35,
            ),
            model,
        )

    def cycle_arrays(self, windows, native, config):
        """Use original units/log1p and explicit weekly input padding."""
        x, y = windows["raw_x"], windows["raw_y"]
        if config["log_transform"]:
            x, y = np.log1p(np.maximum(x, 0)), np.log1p(np.maximum(y, 0))
        context = x.shape[1]
        x = np.pad(x, ((0, 0), (native - context, 0)), mode="edge")
        dates = self.data.daily.index[windows["positions"]] - np.timedelta64(
            native, "D"
        )
        indices = ((dates - np.datetime64("1970-01-01")).days % 7).to_numpy()
        return (
            x.astype("float32")[:, :, None],
            y.astype("float32")[:, :, None],
            indices,
        )

    @staticmethod
    def torch_predict(model, forward, x, indices, target, config, is_mlp):
        model.eval()
        with torch.no_grad():
            result = np.concatenate(
                [
                    forward(x[a : a + 128], indices[a : a + 128]).numpy()
                    for a in range(0, len(x), 128)
                ]
            )
        if is_mlp:
            return restore(result[:, -HORIZON:], target)
        result = result[:, :, 0]
        if config["log_transform"]:
            result = np.expm1(result)
        return np.maximum(result, 0)

    def point_predictions(self, name, config, part):
        """Fit local models or infer from fixed pretrained weights, past only."""
        from src.forecast.models.sird import forecast_sird
        from src.forecast.models.chronos2 import forecast_chronos2
        from src.forecast.models.timesfm3 import forecast_timesfm3
        from src.forecast.models.tirex2 import forecast_tirex2

        forecasters = dict(
            chronos2=forecast_chronos2,
            timesfm3=forecast_timesfm3,
            tirex2=forecast_tirex2,
        )
        model = self.load_foundation(name) if name in FOUNDATION else None
        result, calls = [], []
        context = config["context_days"]
        for start in self.data.positions(part):
            past = self.data.daily.iloc[:start]
            real = past.active_cases.tail(context)
            info = dict(
                requested_days=context,
                real_days=len(real),
                missing_days=max(0, context - len(real)),
                native_input=len(real),
                padding="native API handles patches",
            )
            if name == "sird":
                _, forecast, extra = forecast_sird(
                    past,
                    population=PARANA_POPULATION,
                    fit_days=context,
                    horizon=HORIZON,
                )
                prediction = forecast.infected.to_numpy()
                info.update(extra, inputs="S,I,R,D compartments")
            elif name == "arima":
                mean, scale = real.mean(), real.std(ddof=0)
                scale = scale if scale > 0 else 1.0
                fitted, attempts = fit_arima(
                    (real.to_numpy() - mean) / scale, config["order"]
                )
                prediction = fitted.forecast(HORIZON) * scale + mean
                info["converged"] = True
                info["fit_attempts"] = attempts
            elif name == "mantis2":
                weekly, adaptation = weekly_context(real.to_numpy(), context)
                output = np.asarray(model.predict(weekly))
                median = list(model.quantiles).index(0.5)
                prediction = np.repeat(output[0, median, :5], 7)[:HORIZON]
                info.update(adaptation)
            else:
                options = dict(
                    fit_days=len(real),
                    horizon=HORIZON,
                    target="active_cases",
                    device="cpu",
                )
                options["pipeline" if name == "chronos2" else "model"] = model
                _, forecast, extra = forecasters[name](real, **options)
                prediction = forecast.active_cases.to_numpy()
                info.update(extra)
            result.append(np.maximum(prediction, 0))
            calls.append(dict(origin=str(past.index[-1]), **info))
        return (
            np.stack(result),
            dict(
                calls=calls,
                checkpoint=getattr(model, "_covid_parana_provenance", {}),
                pretraining_overlap="unknown" if model is not None else None,
            ),
            None,
        )


def save_model(path, model):
    """Save fitted weights/estimators alongside their training audit trail."""
    if isinstance(model, torch.nn.Module):
        torch.save(model.state_dict(), path.with_suffix(".pt"))
    elif model is not None:
        import joblib

        joblib.dump(model, path.with_suffix(".joblib"))
