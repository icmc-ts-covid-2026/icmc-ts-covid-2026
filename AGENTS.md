# Repository Guidelines

## Project Structure & Module Organization

`main.py` delegates to `src/controls/app.py`, which handles CLI arguments and run outputs. `src/data/processing/` handles case and ICU inputs. `src/forecast/models/` holds SIRD and future models. `scripts/evaluate_models.py` runs rolling-origin comparisons, `scripts/tune_models.py` manages resumable Optuna studies, and `scripts/summarize_optuna.py` consolidates saved studies under `reports/optuna/`. Results load in `notebooks/5_model_comparison.ipynb` and `notebooks/6_optuna_tuning.ipynb`. `.devcontainer/` and `docker-compose.yml` provide JupyterLab; `.devcontainer/apptainer.def` builds the equivalent SIF. `scripts/run_optuna_{docker,slurm,apptainer}.sh` are cluster launchers and `scripts/run_jupyter_apptainer.sh` starts the Jupyter instance. `tests/` contains automated checks.

## Build, Test, and Development Commands

Use Python 3.11 or newer from the repository root. Install the locked CLI dependencies and create `.venv` with `uv sync`. Run project commands with `uv run` or an activated environment. Pip users can install `requirements.txt` instead.

- `python main.py process` exports daily case counts for Paraná residents.
- `python main.py forecast` processes cases and projects SIRD from the latest reporting date.
- `python main.py forecast --city 4106902 --population 1773718` runs the Curitiba example using its 2022 IBGE census population. City processing alone needs only `--city`.
- `python main.py forecast --model chronos2` runs zero-shot Chronos-2; `--model cyclenet` and `--model sparsetsf` fit the lightweight neural models on `new_cases`.
- `python main.py forecast --help` lists the input, cutoff, and model options.
- `python -m scripts.evaluate_models --help` lists rolling-origin comparison and timing options; `python -m scripts.tune_models --help` lists nested Optuna search options.
- `python -m scripts.compare_30day --output output/active_30day_experiment` reruns eleven matched active-case baselines and five MAPE-tuned configurations per model with 30 scored days. It preserves weekly model internals by generating 35 days and trimming, seeds searches from the archived summary, and resumes within the same experiment directory.
- `python -m scripts.compare_notebook` evaluates twelve notebook-aligned baselines and saved configurations without running Optuna. It uses final revised data, fold index 3, and identical 30-day test targets; shared data/training code lives in `notebook_protocol.py` and `notebook_training.py`. Do not replace this with reporting-date backtesting when comparing notebook metrics.
- `python -m scripts.benchmark_chronological --output output/chronological_v1 --stage tune` starts the new full-fold chronological search; `evaluate` requires all twelve sealed validation selections and `report` renders saved results. Forecasts are always 30 days; MLP/local-model contexts are 14/30/60, foundation contexts also include 512/1024. Do not launch this benchmark when the task only authorizes implementation or fixture tests.
- `python -m unittest discover -s tests` checks date rules, city filtering, SIRD conservation, neural adapters, and evaluation tables.
- `docker compose up --build jupyter` serves JupyterLab on port 8888; `scripts/run_optuna_docker.sh` runs containerized HPO and `scripts/run_optuna_slurm.sh` launches model-per-task SLURM arrays.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case`, concise function docstrings, and a 79-character line target. Preserve IBGE codes and official input column names. Put model-specific calculations in the model module and register its forecast function in `MODELS`.

## Testing Guidelines

Use small fixed fixtures in `test_*.py`. For pipeline changes, also run the CLI on the supplied snapshot and check totals, date coverage, and plots.

## Commit & Pull Request Guidelines

Use short, descriptive Portuguese commit subjects. In PRs, describe behavior changes, identify data snapshots and settings, and list validation. Link relevant issues and include plots when they change.

## Data & Configuration

Keep the SESA archive and optional ICU workbook under `data/`. Use `--cases` for a different local CSV or single-CSV ZIP. Each run saves CSVs, PNGs, and settings in a timestamped folder under `output/` using São Paulo time. The statewide ICU series sums reported SUS ICU beds and bed-days by month across hospitals. It covers all causes recorded in the workbook and stays separate from the SIRD fit. Archived case cutoffs may reflect revisions to earlier records.
