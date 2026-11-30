"""Summarize saved Optuna studies and compare them with a fixed-config run."""

import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HPO = ROOT / "reports" / "optuna" / "artifacts"
DEFAULT_BASELINE = ROOT / "output" / "model_comparison"
DEFAULT_OUTPUT = ROOT / "reports" / "optuna"


def _read_metrics(path):
    """Read one pooled metric row and drop its call count."""
    frame = pd.read_csv(path)
    frame = frame.drop(columns=[column for column in ("calls",)
                                if column in frame])
    return frame.iloc[0].to_dict()


def collect_studies(hpo_dir=DEFAULT_HPO):
    """Collect the best study per model from the artifacts directory.

    When several studies exist for one model (for example a retry after
    failed trials), prefer the one with no failures, then the most
    complete, then the most recent file.
    """
    rows = []
    for payload_path in sorted(Path(hpo_dir).glob("*/*/best_trial.json")):
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        folder = payload_path.parent
        row = {
            "model": payload["model"],
            "study_name": payload["study_name"],
            "inner_mae": payload["best_value_inner_mae"],
            "trials_complete": payload["trial_states"].get("COMPLETE", 0),
            "trials_failed": payload["trial_states"].get("FAIL", 0),
            "sampler": payload["sampler"],
            "seeds": len(payload["seeds"]),
            "search_space_version": payload["search_space_version"],
            "_folder": folder,
            "_mtime": payload_path.stat().st_mtime,
        }
        outer = folder / "outer_metrics_pooled.csv"
        if outer.is_file():
            row.update({f"outer_{key}": value
                        for key, value in _read_metrics(outer).items()})
        for name, value in payload["best_params"].items():
            row[f"param_{name}"] = value
        rows.append(row)
    if not rows:
        raise FileNotFoundError(f"No studies found under {hpo_dir}.")
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(
        ["model", "trials_failed", "trials_complete", "_mtime"],
        ascending=[True, True, False, False],
    ).drop_duplicates("model", keep="first")
    frame = frame.drop(columns=["_folder", "_mtime"])
    return frame.sort_values("inner_mae").reset_index(drop=True)


def collect_baseline(baseline_dir=DEFAULT_BASELINE):
    """Read the fixed-configuration comparison as a reference table."""
    metrics_path = Path(baseline_dir) / "metrics.csv"
    if not metrics_path.is_file():
        return pd.DataFrame(columns=["model", "baseline_mae",
                                     "baseline_rmse"])
    metrics = pd.read_csv(metrics_path)
    return metrics[["model", "mae", "rmse"]].rename(
        columns={"mae": "baseline_mae", "rmse": "baseline_rmse"}
    )


def compare(summary, baseline):
    """Attach baseline MAE and improvement for models present in both."""
    merged = summary.merge(baseline, on="model", how="left")
    merged["mae_improvement"] = (merged["baseline_mae"]
                                 - merged["outer_mae"])
    merged["mae_improvement_pct"] = (
        100 * merged["mae_improvement"] / merged["baseline_mae"]
    )
    return merged


def to_markdown(frame):
    """Render a compact Markdown table without extra dependencies."""
    columns = ["model", "inner_mae", "outer_mae", "outer_rmse",
               "baseline_mae", "mae_improvement_pct", "trials_complete",
               "trials_failed"]
    available = [column for column in columns if column in frame]
    view = frame[available].copy()
    for column in view.columns:
        if view[column].dtype.kind == "f":
            view[column] = view[column].round(3)
    header = "| " + " | ".join(available) + " |"
    divider = "| " + " | ".join("---" for _ in available) + " |"
    rows = ["| " + " | ".join(str(value) for value in record) + " |"
            for record in view.itertuples(index=False)]
    return "\n".join([header, divider, *rows])


def build_parser():
    """Define the summarization command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hpo", type=Path, default=DEFAULT_HPO)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser


def main(argv=None):
    """Write summary CSVs and a Markdown table, then print the table."""
    args = build_parser().parse_args(argv)
    summary = collect_studies(args.hpo)
    comparison = compare(summary, collect_baseline(args.baseline))
    args.output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output / "summary.csv", index=False)
    comparison.to_csv(args.output / "comparison.csv", index=False)
    table = to_markdown(comparison)
    (args.output / "comparison.md").write_text(table + "\n",
                                               encoding="utf-8")
    print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
