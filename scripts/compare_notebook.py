"""Evaluate notebook baselines and fixed saved settings; never run Optuna."""

import argparse
import copy
import gc
import hashlib
import json
import platform
import random
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
from matplotlib import dates as mdates
from matplotlib import pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, TensorDataset

from src.controls.app import DEFAULT_CASES, PARANA_POPULATION
from src.data.processing.notebook_protocol import (
    preparar_dados_modelo,
    undo_scaling,
)
from src.forecast.models.notebook_training import (
    ForecastMLP,
    ReconstructionForecastLoss,
    augment_notebook_windows,
    train_model,
)

ROOT = Path(__file__).resolve().parents[1]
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
            "Pytorch MLP + Sim",
        ),
    )
)
FOUNDATION = {"mantis2", "timesfm3", "chronos2", "tirex2"}


def write_json(path, value):
    """Write readable configuration and audit metadata."""
    Path(path).write_text(
        json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8"
    )


def seed42():
    """Use the notebook's reproducible initialization seed."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def settings(model, kind, source):
    """Load fixed settings and explicitly override non-long contexts to 30."""
    original_model = (
        "sklearn_mlp" if model == "sklearn_mlp_reconstruction" else model
    )
    if kind == "optimized":
        original = json.loads(
            (source / original_model / "optimized_parameters.json").read_text()
        )
    elif model.startswith("sklearn_mlp"):
        original = dict(
            context_days=30,
            hidden_sizes=[64 if model.endswith("reconstruction") else 32] * 3,
        )
    elif model.startswith("pytorch_mlp"):
        original = dict(
            context_days=30,
            hidden_sizes=[256] * 5,
            dropout=0.1,
            learning_rate=0.001,
            weight_decay=0.0001,
            batch_size=24,
            max_epochs=500,
            patience=40,
            reconstruction_weight=100 if model.endswith("_sim") else 10,
        )
        if model.endswith("_sim"):
            original["simulation_curves"] = 3000
    elif model == "arima":
        original = dict(context_days=30, order=[1, 1, 0])
    else:
        original = json.loads(
            (source / model / "baseline_parameters.json").read_text()
        )
    effective = copy.deepcopy(original)
    key = "fit_days" if model == "sird" else "context_days"
    if effective[key] not in (512, 1024):
        effective[key] = 30
    if model.startswith("sklearn_mlp"):
        effective["reconstruct_input"] = model.endswith("reconstruction")
    return original, effective


def build_data(cases):
    """Use the same final-data fold and input-only scalers as the notebooks."""
    data = preparar_dados_modelo(
        cases,
        normalizador=StandardScaler(),
        normalizar_por_janela=True,
        k=10,
        proporcao_treino=0.8,
        atraso=0,
        criar_validacao=True,
        indice_fold=3,
        h=30,
        l=30,
        visualize=False,
    )
    windows = data["janelas"]
    table = windows["tabela"]
    data["test_dates"] = list(
        pd.to_datetime(table.loc[table["Conjunto"].eq("teste"), "Início alvo"])
    )
    data["raw"] = {}
    for part in ("treino", "validacao", "teste"):
        scalers = windows[f"normalizadores_{part}"]
        data["raw"][part] = (
            undo_scaling(windows[f"X_{part}"], scalers),
            undo_scaling(windows[f"y_{part}"], scalers),
        )
    return data


def metrics(actual, predicted):
    """Use the notebook's sklearn metrics in original case-count units."""
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Invalid forecast array or mismatched targets.")
    return dict(
        mae=float(mean_absolute_error(actual, predicted)),
        mape=100
        * float(
            mean_absolute_percentage_error(
                actual,
                predicted,
            )
        ),
        zero_actuals=int((actual == 0).sum()),
    )


def long_frame(data, predicted):
    """Keep window IDs so repeated target dates retain notebook weighting."""
    actual = data["raw"]["teste"][1]
    rows = []
    for window, start in enumerate(data["test_dates"]):
        for lead in range(30):
            rows.append(
                dict(
                    window=window,
                    origin=start - pd.Timedelta(days=1),
                    date=start + pd.Timedelta(days=lead),
                    lead=lead + 1,
                    actual=float(actual[window, lead]),
                    prediction=float(predicted[window, lead]),
                )
            )
    return pd.DataFrame(rows)


def make_loaders(data, batch=24):
    """Match notebook dtype, target construction, and global RNG usage."""
    w = data["janelas"]
    arrays = {
        p: (
            np.asarray(w[f"X_{p}"], dtype=np.float32),
            np.asarray(w[f"y_{p}"], dtype=np.float32),
        )
        for p in ("treino", "validacao", "teste")
    }
    loaders = []
    for part, shuffle in [("treino", True), ("validacao", False)]:
        x, y = arrays[part]
        target = np.concatenate([x, y], axis=1)
        loaders.append(
            DataLoader(
                TensorDataset(torch.from_numpy(x), torch.from_numpy(target)),
                batch_size=batch,
                shuffle=shuffle,
                num_workers=0,
            )
        )
    return arrays, loaders[0], loaders[1]


def fit_torch(data, config, train_loader, val_loader, initial_rng):
    """Call the notebook's original model and training function directly."""
    torch.set_rng_state(initial_rng.clone())
    model = ForecastMLP(
        30, 60, tuple(config["hidden_sizes"]), config["dropout"]
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    criterion = ReconstructionForecastLoss(
        forecast_size=30,
        reconstruction_weight=config["reconstruction_weight"],
        forecast_weight=1.0,
    )
    model, history, loss = train_model(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        torch.device("cpu"),
        max_epochs=config["max_epochs"],
        patience=config["patience"],
        max_grad_norm=1.0,
        log_every=100,
    )
    model.eval()
    with torch.no_grad():
        x = np.asarray(data["janelas"]["X_teste"], dtype=np.float32)
        forecast = model(torch.from_numpy(x)).numpy()[:, -30:]
    predictions = undo_scaling(
        forecast,
        data["janelas"]["normalizadores_teste"],
    )
    return (
        predictions,
        model,
        dict(
            history=history,
            best_validation_loss=loss,
            epochs_run=len(history["train_loss"]),
        ),
    )


def torch_configurations(data, configs, output):
    """Replay baseline plain->augmented training before optimized fits."""
    seed42()
    arrays, loader, validation = make_loaders(data)
    plain_rng = torch.get_rng_state().clone()
    base = configs["pytorch_mlp"]["baseline"]
    result = {}
    pred, model, history = fit_torch(data, base, loader, validation, plain_rng)
    result["pytorch_mlp", "baseline"] = pred
    save_training(output, "pytorch_mlp", "baseline", model, history, plain_rng)
    # DataLoader iteration and model initialization advance the global RNG,
    # exactly as the sequential notebook cells do. Do not reseed here.
    sx, sy = arrays["treino"]
    augmented, synthetic_x, _ = augment_notebook_windows(sx, sy)
    sim_rng = torch.get_rng_state().clone()
    sim = configs["pytorch_mlp_sim"]["baseline"]
    pred, model, history = fit_torch(
        data,
        sim,
        augmented,
        validation,
        sim_rng,
    )
    history["synthetic_windows"] = len(synthetic_x)
    result["pytorch_mlp_sim", "baseline"] = pred
    save_training(
        output, "pytorch_mlp_sim", "baseline", model, history, sim_rng
    )
    for name, training, state in [
        ("pytorch_mlp", loader, plain_rng),
        ("pytorch_mlp_sim", augmented, sim_rng),
    ]:
        pred, model, history = fit_torch(
            data,
            configs[name]["optimized"],
            training,
            validation,
            state,
        )
        result[name, "optimized"] = pred
        save_training(output, name, "optimized", model, history, state)
    return result


def save_training(output, model_id, kind, model, history, rng):
    """Save weights, initialization RNG, and validation curves for audit."""
    folder = output / model_id
    folder.mkdir(exist_ok=True)
    torch.save(
        dict(state_dict=model.state_dict(), initial_rng=rng),
        folder / f"{kind}_weights.pt",
    )
    write_json(folder / f"{kind}_training.json", history)


def sklearn_configurations(data, configs):
    """Fit both notebook heads, reusing their initialization streams."""
    seed42()
    w = data["janelas"]
    x, y = w["X_treino"], w["y_treino"]
    result, initial = {}, {}
    for kind in ("baseline", "optimized"):
        for name in ("sklearn_mlp", "sklearn_mlp_reconstruction"):
            config = configs[name][kind]
            if kind == "baseline":
                initial[name] = np.random.get_state()
            else:
                np.random.set_state(initial[name])
                if config == configs[name]["baseline"]:
                    result[name, kind] = result[name, "baseline"].copy()
                    continue
            targets = (
                np.concatenate([x, y], axis=1)
                if config["reconstruct_input"]
                else y
            )
            model = MLPRegressor(
                hidden_layer_sizes=tuple(config["hidden_sizes"]),
                activation="tanh",
                solver="lbfgs",
                max_iter=3000,
            ).fit(x, targets)
            predicted = model.predict(w["X_teste"])[:, -30:]
            result[name, kind] = undo_scaling(
                predicted,
                w["normalizadores_teste"],
            )
    return result


def fit_cycle_sparse(name, data, config):
    """Fit once on training windows; pad/crop weekly architecture internals."""
    from src.forecast.models.cyclenet import CycleNet
    from src.forecast.models.sparsetsf import SparseTSF

    seed42()
    native = 35 if name == "sparsetsf" else 30
    kwargs = dict(
        period=7,
        model_type=config["model_type"],
        hidden_size=config.get("hidden_size", 64),
    )
    model = (
        SparseTSF(native, native, **kwargs)
        if name == "sparsetsf"
        else CycleNet(30, 30, use_revin=config["use_revin"], **kwargs)
    )

    def inputs(part):
        x, y = data["raw"][part]
        if config["log_transform"]:
            x, y = np.log1p(x), np.log1p(y)
        if native > 30:
            x = np.pad(x, ((0, 0), (native - 30, 0)), mode="edge")
        x = torch.from_numpy(x.astype("float32")[:, :, None])
        y = torch.from_numpy(y.astype("float32")[:, :, None])
        table = data["janelas"]["tabela"]
        dates = pd.to_datetime(
            table.loc[table.Conjunto.eq(part), "Início entrada"]
        )
        indices = ((dates - pd.Timestamp("1970-01-01")).dt.days % 7).to_numpy()
        return x, y, torch.tensor(indices, dtype=torch.long)

    x, y, index = inputs("treino")
    loader = DataLoader(
        TensorDataset(x, y, index),
        batch_size=config["batch_size"],
        shuffle=True,
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"]
    )
    losses = []
    for _ in range(config["epochs"]):
        total = 0.0
        model.train()
        for bx, by, bi in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(bx) if name == "sparsetsf" else model(bx, bi)
            loss = torch.nn.functional.mse_loss(prediction[:, :30], by)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss.")
            loss.backward()
            optimizer.step()
            total += loss.item() * len(bx)
        losses.append(total / len(x))
    model.eval()
    tx, _, ti = inputs("teste")
    with torch.no_grad():
        pred = model(tx) if name == "sparsetsf" else model(tx, ti)
        predicted = pred[:, :30, 0].numpy()
    if config["log_transform"]:
        predicted = np.expm1(predicted)
    return (
        np.maximum(predicted, 0),
        model,
        dict(
            train_loss=losses,
            training_windows=len(x),
            native_input=native,
            native_horizon=native,
        ),
    )


def padded_series(history, requested, native=None):
    """Left-pad using only the earliest available past observation."""
    real = history.tail(requested)
    native = native or requested
    values = np.pad(real.to_numpy(), (native - len(real), 0), mode="edge")
    index = pd.date_range(end=history.index[-1], periods=native, name="date")
    return pd.Series(values, index=index, name="active_cases"), dict(
        requested_input=requested,
        native_input=native,
        real_observations=len(real),
        left_padding=native - len(real),
    )


def point_predictions(name, data, config):
    """Use local fitting or frozen foundation models on each test input."""
    from src.forecast.models.sird import forecast_sird
    from src.forecast.models.chronos2 import (
        forecast_chronos2,
        load_chronos2_pipeline,
    )
    from src.forecast.models.mantis2 import (
        forecast_mantis2,
        load_mantis2_model,
    )
    from src.forecast.models.timesfm3 import (
        forecast_timesfm3,
        load_timesfm3_model,
    )
    from src.forecast.models.tirex2 import forecast_tirex2, load_tirex2_model

    loaders = dict(
        mantis2=load_mantis2_model,
        timesfm3=load_timesfm3_model,
        tirex2=load_tirex2_model,
        chronos2=load_chronos2_pipeline,
    )
    forecasters = dict(
        mantis2=forecast_mantis2,
        timesfm3=forecast_timesfm3,
        tirex2=forecast_tirex2,
        chronos2=forecast_chronos2,
    )
    model = (
        loaders[name](device="cpu", local_files_only=True)
        if name in FOUNDATION
        else None
    )
    predictions, metadata = [], []
    for i, start in enumerate(data["test_dates"]):
        history = data["dados"].loc[: start - pd.Timedelta(days=1)]
        if name == "sird":
            _, forecast, info = forecast_sird(
                history,
                population=PARANA_POPULATION,
                fit_days=30,
                horizon=30,
            )
            pred = forecast.infected.to_numpy()
        elif name == "arima":
            x = data["janelas"]["X_teste"][i]
            fitted = ARIMA(x, order=tuple(config["order"])).fit(
                method_kwargs={"maxiter": 500},
            )
            pred = undo_scaling(
                np.asarray(fitted.forecast(30)),
                data["janelas"]["normalizadores_teste"][i],
            )
            info = dict(
                converged=bool(fitted.mle_retvals.get("converged", True))
            )
        else:
            requested = config["context_days"]
            native = (
                max(56, ((requested + 6) // 7) * 7)
                if name == "mantis2"
                else requested
            )
            series, info = padded_series(
                history.active_cases, requested, native
            )
            options = dict(
                fit_days=native,
                horizon=35 if name == "mantis2" else 30,
                target="active_cases",
                device="cpu",
            )
            options["pipeline" if name == "chronos2" else "model"] = model
            _, forecast, meta = forecasters[name](series, **options)
            pred = forecast.active_cases.iloc[:30].to_numpy()
            info.update(meta)
        predictions.append(pred)
        metadata.append(dict(window=i, origin=str(history.index[-1]), **info))
    del model
    gc.collect()
    return np.stack(predictions), metadata


def reports(output):
    """Export the requested twelve-row comparison and grouped LaTeX."""
    rows = []
    for name in MODELS:
        row = {"Models": LABELS[name]}
        for kind, title in [
            ("baseline", "Baseline"),
            ("optimized", "Optuna Optimized"),
        ]:
            path = output / name / f"{kind}_predictions.csv"
            if path.exists():
                frame = pd.read_csv(path)
                value = metrics(
                    frame.actual.to_numpy(), frame.prediction.to_numpy()
                )
                row[f"{title} MAE"] = value["mae"]
                row[f"{title} MAPE (%)"] = value["mape"]
        if "Optuna Optimized MAPE (%)" in row:
            row["AVG Change (pp)"] = (
                row["Baseline MAPE (%)"] - row["Optuna Optimized MAPE (%)"]
            )
        rows.append(row)
    columns = [
        "Models",
        "Baseline MAE",
        "Baseline MAPE (%)",
        "Optuna Optimized MAE",
        "Optuna Optimized MAPE (%)",
        "AVG Change (pp)",
    ]
    frame = pd.DataFrame(rows).reindex(columns=columns)
    frame.to_csv(output / "comparison.csv", index=False)

    def fmt(value):
        return f"{value if abs(value)>=.005 else 0:.2f}"

    view = frame.map(
        lambda v: (
            fmt(v)
            if isinstance(v, float) and np.isfinite(v)
            else ("pending" if pd.isna(v) else v)
        )
    )
    text = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * 6) + " |",
    ]
    text += [
        "| " + " | ".join(row) + " |"
        for row in view.itertuples(index=False, name=None)
    ]
    note = (
        "Final revised archive; notebook fold 3; 80 overlapping 30-day "
        "test windows. Saved configurations reevaluated after input-length "
        "overrides; no new Optuna search. Change is MAPE percentage points. "
        "The sklearn reconstruction row reuses the forecast-only winner. "
        "Long contexts include explicitly recorded left-padding.\n"
    )
    (output / "comparison.md").write_text(
        "\n".join(text) + "\n\n" + note, encoding="utf-8"
    )
    tex = frame.copy()
    tex.columns = pd.MultiIndex.from_tuples(
        [
            ("Models", ""),
            ("Baseline", "MAE"),
            ("Baseline", "MAPE (%)"),
            ("Optuna Optimized", "MAE"),
            ("Optuna Optimized", "MAPE (%)"),
            ("AVG Change", "pp"),
        ]
    )
    (output / "comparison.tex").write_text(
        "% Requires \\usepackage{booktabs}. Saved settings reevaluated; no new search.\n"
        + tex.to_latex(
            index=False,
            float_format=fmt,
            na_rep="pending",
            escape=True,
            caption="Notebook-aligned active-case forecasting: "
            "baseline and previously selected configurations.",
            label="tab:notebook-comparison",
        ),
        encoding="utf-8",
    )
    return frame


def plots(data, output):
    """Show all twelve models on common first, middle, and last test windows."""
    for example in (0, 40, 79):
        start = data["test_dates"][example]
        observed = data["raw"]["teste"][0][example]
        actual = data["raw"]["teste"][1][example]
        past = pd.date_range(end=start - pd.Timedelta(days=1), periods=30)
        future = pd.date_range(start, periods=30)
        fig, axes = plt.subplots(4, 3, figsize=(16, 13), layout="constrained")
        for name, ax in zip(MODELS, axes.flat):
            ax.plot(
                past, observed, color="gray", label="Observed (last 30 days)"
            )
            ax.plot(future, actual, color="black", label="Actual future")
            for kind, label, color in [
                ("baseline", "Baseline", "tab:blue"),
                ("optimized", "Saved configuration", "tab:orange"),
            ]:
                p = output / name / f"{kind}_predictions.csv"
                if p.exists():
                    frame = pd.read_csv(p)
                    ax.plot(
                        future,
                        frame.loc[frame.window.eq(example), "prediction"],
                        label=label,
                        color=color,
                        linestyle="--" if kind == "optimized" else "-",
                    )
            ax.axvline(start, color="gray", linewidth=0.7)
            ax.set_title(LABELS[name], fontsize=10)
            ax.set_ylabel("Active cases")
            locator = mdates.AutoDateLocator(minticks=3, maxticks=5)
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4)
        fig.suptitle(
            f"Notebook test window {example}: last 30 observed + 30 forecast days; "
            f"forecast starts {start.date()}"
        )
        for suffix in ("png", "svg"):
            fig.savefig(
                output / f"forecast_example_{example}.{suffix}", dpi=180
            )
        fig.savefig(output / f"forecast_example_{example}_preview.png", dpi=90)
        plt.close(fig)


def plot_selected_overlay(output, example=40):
    """Combine all selected configurations on one common forecast axis."""
    output = Path(output)
    actuals = pd.read_csv(
        output / "actuals.csv", index_col=0, parse_dates=True
    )
    first = pd.read_csv(output / MODELS[0] / "optimized_predictions.csv")
    reference = first.loc[first.window.eq(example)].sort_values("lead")
    if len(reference) != 30:
        raise ValueError("Expected a complete 30-day forecast window.")
    dates = pd.to_datetime(reference.date)
    start = dates.iloc[0]
    observed = actuals.loc[
        : start - pd.Timedelta(days=1), "active_cases"
    ].tail(30)
    fig, ax = plt.subplots(figsize=(21, 9), layout="constrained")
    ax.plot(
        observed.index,
        observed,
        color="0.55",
        linewidth=2.3,
        label="Observed (last 30 days)",
    )
    ax.plot(
        dates,
        reference.actual,
        color="black",
        linewidth=2.8,
        label="Actual future",
        zorder=20,
    )
    colors = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 5]
    styles = ["-", "--", "-.", ":"]
    scores = []
    endpoints = []
    for i, name in enumerate(MODELS):
        frame = pd.read_csv(output / name / "optimized_predictions.csv")
        rows = frame.loc[frame.window.eq(example)].sort_values("lead")
        np.testing.assert_array_equal(rows.date, reference.date)
        np.testing.assert_allclose(rows.actual, reference.actual)
        color = plt.get_cmap("tab20")(colors[i])
        average_mape = metrics(
            frame.actual.to_numpy(), frame.prediction.to_numpy()
        )["mape"]
        scores.append((name, average_mape, color))
        endpoints.append(float(rows.prediction.iloc[-1]))
        ax.plot(
            dates,
            rows.prediction,
            label=LABELS[name],
            color=color,
            linestyle=styles[i % len(styles)],
            linewidth=1.8,
        )
    ax.axvline(start, color="0.5", linestyle=":", linewidth=1)
    ax.set(
        ylabel="Active cases",
        xlabel="Date",
    )
    ax.xaxis.label.set_fontsize(24)
    ax.yaxis.label.set_fontsize(24)
    ax.tick_params(axis="both", labelsize=22)
    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.grid(alpha=0.2)
    low, high = ax.get_ylim()
    ax.set_ylim(low - 0.15 * (high - low), high)
    end_x = mdates.date2num(dates.iloc[-1])
    best_name = min(scores, key=lambda item: item[1])[0]
    order = np.argsort(endpoints)
    ordered_y = np.asarray(endpoints)[order]
    separation = (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.078
    blocks = []
    for value in ordered_y - np.arange(len(order)) * separation:
        blocks.append([value, 1])
        while (
            len(blocks) > 1
            and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]
        ):
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    label_y = (
        np.concatenate(
            [np.full(count, total / count) for total, count in blocks]
        )
        + np.arange(len(order)) * separation
    )
    low, high = ax.get_ylim()
    inset = (high - low) * 0.045
    label_y += max(0, low + inset - label_y.min())
    label_y -= max(0, label_y.max() - (high - inset))
    for position, index in enumerate(order):
        name, value, color = scores[index]
        is_best = name == best_name
        ax.plot(
            end_x,
            endpoints[index],
            marker="o",
            markersize=3.5,
            color=color,
            zorder=25,
        )
        ax.annotate(
            f"{value:.2f}%" + ("  BEST" if is_best else ""),
            xy=(end_x, endpoints[index]),
            xytext=(end_x + 1.4, label_y[position]),
            xycoords="data",
            textcoords="data",
            ha="left",
            va="center",
            fontsize=22,
            fontweight="bold" if is_best else "normal",
            color="#12632b" if is_best else "0.15",
            bbox=dict(
                boxstyle="round,pad=0.18",
                edgecolor=color,
                facecolor="#edf8ed" if is_best else "white",
                linewidth=1.5 if is_best else 1.0,
                alpha=0.98,
            ),
            arrowprops=dict(arrowstyle="-", color=color, linewidth=1),
            zorder=30,
        )
    ax.text(
        0.01,
        0.02,
        "Endpoint boxes: average test MAPE (all 80 windows)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=18,
        color="0.35",
    )
    ax.set_xlim(
        observed.index[0] - pd.Timedelta(days=2),
        dates.iloc[-1] + pd.Timedelta(days=13),
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="outside lower center", ncol=4, fontsize=20
    )
    stem = output / f"selected_all_models_window_{example}"
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    fig.savefig(stem.with_suffix(".svg"))
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(
        output / f"selected_all_models_window_{example}_preview.png", dpi=90
    )
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument(
        "--configs", type=Path, default=ROOT / "output/active_30day_20261129"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    stamp = datetime.now(ZoneInfo("America/Sao_Paulo")).strftime(
        "%Y%m%d_%H%M%S"
    )
    output = (args.output or ROOT / "output" / f"notebook_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("Preparing the notebook fold from the final archive.", flush=True)
    data = build_data(args.cases)
    configs = {}
    for name in MODELS:
        folder = output / name
        folder.mkdir(exist_ok=True)
        configs[name] = {}
        for kind in ("baseline", "optimized"):
            original, effective = settings(name, kind, args.configs)
            configs[name][kind] = effective
            write_json(
                folder / f"{kind}_parameters.json",
                dict(
                    original=original,
                    effective=effective,
                    context_override=(
                        original.get(
                            "fit_days" if name == "sird" else "context_days"
                        )
                        != effective.get(
                            "fit_days" if name == "sird" else "context_days"
                        )
                    ),
                    source=(
                        str(args.configs)
                        if kind == "optimized"
                        else "notebook/defaults"
                    ),
                ),
            )
    parameter_rows = []
    for name in MODELS:
        for kind in ("baseline", "optimized"):
            original, effective = settings(name, kind, args.configs)
            parameter_rows.append(
                dict(
                    model=name,
                    configuration=kind,
                    original=json.dumps(original, sort_keys=True),
                    effective=json.dumps(effective, sort_keys=True),
                )
            )
    pd.DataFrame(parameter_rows).to_csv(output / "parameters.csv", index=False)
    write_json(
        output / "run.json",
        dict(
            protocol="notebook-fold3-v1",
            target="active_cases",
            forecast_days=30,
            seed=42,
            device="cpu",
            python=platform.python_version(),
            torch=torch.__version__,
            source_configs=str(args.configs.resolve()),
            optuna_search=False,
            cases=str(args.cases.resolve()),
            cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),
            split_counts={
                p: len(data["janelas"][f"X_{p}"])
                for p in ("treino", "validacao", "teste")
            },
            test_start=str(data["test_dates"][0]),
            test_end=str(data["test_dates"][-1] + pd.Timedelta(days=29)),
            note="Final revised data, not a reporting-date backtest. Historical "
            "16.73% notebook output is a reference, not a guaranteed score.",
        ),
    )
    data["dados"].to_csv(output / "actuals.csv")
    data["janelas"]["tabela"].to_csv(output / "window_dates.csv", index=False)
    failures = []
    with threadpool_limits(limits=1):
        print(
            "Training notebook sklearn baseline/configuration pairs.",
            flush=True,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            learned = sklearn_configurations(data, configs)
        write_json(
            output / "sklearn_warnings.json", [str(w.message) for w in caught]
        )
        print(
            "Training notebook PyTorch baseline pair, then saved settings.",
            flush=True,
        )
        learned.update(torch_configurations(data, configs, output))
        for name in MODELS:
            folder = output / name
            try:
                print("Evaluating", LABELS[name], flush=True)
                cache = {}
                for kind in ("baseline", "optimized"):
                    config = configs[name][kind]
                    key = json.dumps(config, sort_keys=True)
                    if key in cache:
                        pred = cache[key].copy()
                        meta = {"reused_identical_configuration": True}
                    elif (name, kind) in learned:
                        pred = learned[name, kind]
                        meta = {
                            "training": "one fit; frozen across test windows"
                        }
                    elif name in {"cyclenet", "sparsetsf"}:
                        pred, model, meta = fit_cycle_sparse(
                            name, data, config
                        )
                        torch.save(
                            model.state_dict(), folder / f"{kind}_weights.pt"
                        )
                    else:
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            pred, meta = point_predictions(name, data, config)
                        write_json(
                            folder / f"{kind}_warnings.json",
                            [str(w.message) for w in caught],
                        )
                    cache[key] = pred
                    frame = long_frame(data, pred)
                    frame.to_csv(
                        folder / f"{kind}_predictions.csv", index=False
                    )
                    write_json(
                        folder / f"{kind}_metrics.json",
                        metrics(data["raw"]["teste"][1], pred),
                    )
                    write_json(folder / f"{kind}_calls.json", meta)
                write_json(folder / "status.json", {"status": "complete"})
            except Exception as error:
                failures.append(name)
                write_json(
                    folder / "status.json",
                    dict(status="failed", error=repr(error)),
                )
                print("FAILED", name, repr(error), flush=True)
            reports(output)
    report = reports(output)
    plots(data, output)
    plot_selected_overlay(output)
    print(report.round(2).to_string(index=False), flush=True)
    print("Results:", output, flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
