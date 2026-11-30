"""Tables, paired uncertainty, diagnostics, and the publication figure."""

import json

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib import pyplot as plt

from src.forecast.benchmark_protocol import (
    LABELS,
    MODELS,
    SEEDS,
    STOCHASTIC,
    metrics,
    prediction_frame,
    write_json,
)


def load_frames(output, name, label):
    """Require a complete, paired set of seed predictions."""
    seeds = SEEDS if name in STOCHASTIC else (42,)
    frames = [
        pd.read_csv(
            output / name / "test" / label / f"{seed}_predictions.csv",
            parse_dates=["origin", "date"],
        )
        .sort_values(["origin", "lead"])
        .reset_index(drop=True)
        for seed in seeds
    ]
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(
            frames[0][["origin", "date", "lead", "actual"]],
            frame[["origin", "date", "lead", "actual"]],
        )
    return frames


def averaged_metrics(frames):
    """Average individual-run errors, rather than ensembling forecasts."""
    scores = [
        metrics(f.actual.to_numpy(), f.prediction.to_numpy()) for f in frames
    ]
    return {
        key: float(np.mean([score[key] for score in scores]))
        for key in scores[0]
    }


def ranked_latex(table):
    """Highlight each metric's top three distinct displayed scores."""
    rankings = {
        key: sorted(set(round(row[key], 2) for row in table))[:3]
        for key in ("mae", "mape_percent")
    }

    def cell(row, key):
        value = round(row[key], 2)
        text = f"{value:.2f}"
        rank = rankings[key].index(value) + 1 if value in rankings[key] else 4
        if rank in (1, 3):
            text = r"\underline{" + text + "}"
        if rank in (1, 2):
            text = r"\textbf{" + text + "}"
        return text

    lines = [
        r"% Requires \usepackage{booktabs}.",
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Retrospective active-case forecasting over 30 days. "
        r"Configurations selected by validation MAPE; stochastic scores "
        r"are averages over three seeds.}",
        r"\label{tab:chronological-benchmark}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Model & MAE & MAPE (\%) \\",
        r"\midrule",
    ]
    for row in table:
        lines.append(
            LABELS[row["model"]]
            + " & "
            + cell(row, "mae")
            + " & "
            + cell(row, "mape_percent")
            + r" \\"
        )
    return (
        "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table}"])
        + "\n"
    )


def origin_losses(frames, percentage=False):
    values = []
    for frame in frames:
        error = np.abs(frame.actual.to_numpy() - frame.prediction.to_numpy())
        if percentage:
            error = (
                error / np.maximum(np.abs(frame.actual.to_numpy()), 1) * 100
            )
        values.append(error.reshape(-1, 30).mean(axis=1))
    return np.mean(values, axis=0)


def block_intervals(selected, table):
    """Paired circular block bootstrap of 30 consecutive forecast origins."""
    reference = min(table, key=lambda row: row["mape_percent"])["model"]
    count = len(selected[reference][0]) // 30
    rng = np.random.default_rng(42)
    starts = rng.integers(count, size=(2000, (count + 29) // 30))
    indices = ((starts[:, :, None] + np.arange(30)) % count).reshape(2000, -1)
    indices = indices[:, :count]
    rows = []
    for name, frames in selected.items():
        for key, percentage in [("mae", False), ("mape_percent", True)]:
            delta = origin_losses(frames, percentage) - origin_losses(
                selected[reference], percentage
            )
            distribution = delta[indices].mean(axis=1)
            lower, upper = np.quantile(distribution, [0.025, 0.975])
            rows.append(
                dict(
                    model=name,
                    reference=reference,
                    metric=key,
                    mean_difference=float(delta.mean()),
                    lower=float(lower),
                    upper=float(upper),
                    samples=2000,
                    block_origins=30,
                    note="conditional on fitted seeds; reference chosen on test",
                )
            )
    return rows


def overlay(data, output, selected, table):
    """Plot a predetermined middle origin, seed 42, on a 21:9 vector figure."""
    first = selected[MODELS[0]][0]
    origins = first.origin.drop_duplicates().tolist()
    origin = origins[len(origins) // 2]
    future = first.loc[first.origin.eq(origin)]
    observed = data.daily.loc[:origin, "active_cases"].tail(30)
    figure, axis = plt.subplots(figsize=(21, 9), layout="constrained")
    figure.get_layout_engine().set(w_pad=0.2, h_pad=0.1)
    axis.plot(observed.index, observed, color="gray", label="Observed")
    axis.plot(
        future.date,
        future.actual,
        color="black",
        linewidth=2.5,
        label="Actual future",
    )
    scores = {row["model"]: row["mape_percent"] for row in table}
    best = min(scores, key=scores.get)
    endpoints = []
    for number, name in enumerate(MODELS):
        rows = selected[name][0].loc[lambda f: f.origin.eq(origin)]
        color = plt.get_cmap("tab20")(number)
        axis.plot(
            rows.date,
            rows.prediction,
            color=color,
            linewidth=2,
            label=LABELS[name],
        )
        endpoints.append((float(rows.prediction.iloc[-1]), name, color))
    low, high = axis.get_ylim()
    span = high - low
    low -= 0.15 * span
    axis.set_ylim(low, high)
    span = high - low
    endpoints.sort(key=lambda item: item[0])
    separation = span * 0.078
    # Pool adjacent violations to preserve order while separating boxes.
    blocks = []
    for rank, (value, _, _) in enumerate(endpoints):
        blocks.append([value - rank * separation, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            b, a = blocks.pop(), blocks.pop()
            count = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / count, count])
    bases = [value for value, count in blocks for _ in range(count)]
    positions = np.array(bases) + np.arange(len(endpoints)) * separation
    positions += max(0, low + 0.045 * span - positions[0])
    positions -= max(0, positions[-1] - high + 0.045 * span)
    end = future.date.iloc[-1]
    for (value, name, color), y in zip(endpoints, positions):
        axis.plot(end, value, "o", color=color, markersize=5)
        axis.annotate(
            f"{LABELS[name]}: {scores[name]:.2f}%"
            + (" BEST" if name == best else ""),
            xy=(end, value),
            xytext=(end + pd.Timedelta(days=1.4), y),
            fontsize=22,
            va="center",
            color="black",
            fontweight="bold" if name == best else "normal",
            bbox=dict(
                boxstyle="round,pad=0.18",
                edgecolor=color,
                facecolor="#e7f4e4" if name == best else "white",
            ),
            arrowprops=dict(arrowstyle="-", color=color),
        )
    axis.set_xlim(observed.index[0], end + pd.Timedelta(days=15))
    axis.set_xlabel("Date", fontsize=24)
    axis.set_ylabel("Active cases", fontsize=24)
    axis.tick_params(labelsize=22)
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axis.text(
        0.01,
        0.02,
        "Curves: seed 42. Boxes: full-test MAPE averaged over seeds.",
        transform=axis.transAxes,
        fontsize=18,
    )
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=18
    )
    figure.canvas.draw()
    with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        figure.savefig(output / "selected_forecasts_21x9.pdf")
        figure.savefig(output / "selected_forecasts_21x9.svg")
        figure.savefig(output / "selected_forecasts_21x9.png", dpi=120)
    plt.close(figure)
    write_json(
        output / "figure.json",
        dict(
            origin=str(origin),
            seed=42,
            aspect_ratio="21:9",
            title=None,
            note="Vector PDF; include at width=190mm for A4 text width.",
        ),
    )


def report(data, output):
    """Publish only complete, paired results after validation selection."""
    table, supplementary, seed_scores, horizon_rows, origin_rows = (
        [],
        [],
        [],
        [],
        [],
    )
    sensitivity, selected, reference = [], {}, None
    cutoff = data.daily.index[-1] - pd.Timedelta(days=14)
    for name in MODELS:
        selection = json.loads((output / name / "selection.json").read_text())
        for label in ("baseline", "optimized"):
            frames = load_frames(output, name, label)
            for frame in frames:
                keys = frame[["origin", "date", "lead", "actual"]]
                if reference is None:
                    reference = keys
                pd.testing.assert_frame_equal(reference, keys)
                seed_scores.append(
                    dict(
                        model=name,
                        configuration=label,
                        seed=int(frame.seed.iloc[0]),
                        **metrics(
                            frame.actual.to_numpy(),
                            frame.prediction.to_numpy(),
                        ),
                    )
                )
                for lead, rows in frame.groupby("lead"):
                    horizon_rows.append(
                        dict(
                            model=name,
                            configuration=label,
                            seed=int(rows.seed.iloc[0]),
                            lead=int(lead),
                            **metrics(
                                rows.actual.to_numpy(),
                                rows.prediction.to_numpy(),
                            ),
                        )
                    )
                for origin, rows in frame.groupby("origin"):
                    origin_rows.append(
                        dict(
                            model=name,
                            configuration=label,
                            seed=int(rows.seed.iloc[0]),
                            origin=origin,
                            **metrics(
                                rows.actual.to_numpy(),
                                rows.prediction.to_numpy(),
                            ),
                        )
                    )
            summary = dict(
                model=name,
                configuration=label,
                context_days=selection["candidates"][label]["config"][
                    "context_days"
                ],
                selected=selection["selected"] == label,
                **averaged_metrics(frames),
            )
            summary["seed_mape_std"] = (
                float(
                    np.std(
                        [
                            metrics(
                                f.actual.to_numpy(), f.prediction.to_numpy()
                            )["mape_percent"]
                            for f in frames
                        ],
                        ddof=1,
                    )
                )
                if len(frames) > 1
                else 0.0
            )
            supplementary.append(summary)
            if summary["selected"]:
                selected[name] = frames
                table.append(summary)
                sensitivity.append(
                    dict(
                        model=name,
                        last_target_date=str(cutoff.date()),
                        **averaged_metrics(
                            [f.loc[f.date.le(cutoff)] for f in frames]
                        ),
                    )
                )
    pd.DataFrame(table).to_csv(output / "comparison.csv", index=False)
    (output / "comparison.tex").write_text(
        ranked_latex(table), encoding="utf-8"
    )
    for filename, rows in [
        ("baseline_vs_optimized", supplementary),
        ("seed_metrics", seed_scores),
        ("lead_metrics", horizon_rows),
        ("origin_metrics", origin_rows),
        ("tail_sensitivity", sensitivity),
        ("paired_intervals", block_intervals(selected, table)),
    ]:
        pd.DataFrame(rows).to_csv(output / f"{filename}.csv", index=False)
    diagnostics = []
    for name in ("persistence", "seasonal_naive_7"):
        predictions = []
        values = data.daily.active_cases.to_numpy()
        for start in data.positions("test"):
            predictions.append(
                np.repeat(values[start - 1], 30)
                if name == "persistence"
                else np.tile(values[start - 7 : start], 5)[:30]
            )
        frame = prediction_frame(data, "test", np.stack(predictions), 42)
        frame.to_csv(output / f"{name}_predictions.csv", index=False)
        diagnostics.append(dict(model=name, **averaged_metrics([frame])))
    pd.DataFrame(diagnostics).to_csv(output / "naive_metrics.csv", index=False)
    overlay(data, output, selected, table)
    write_json(
        output / "report.json",
        dict(
            models=len(table),
            test_origins=len(data.positions("test")),
            forecast_days=30,
            uncertainty="paired 30-origin circular blocks",
            caveats=[
                "Retrospective revised archive; dates were previously examined.",
                "Pretrained checkpoint training overlap is unknown.",
                "SIRD uses compartment counts; other models are univariate.",
                "Mantis uses weekly means expanded to daily levels.",
                "MAPE denominator is floored at one case; predictions clipped at zero.",
            ],
        ),
    )
