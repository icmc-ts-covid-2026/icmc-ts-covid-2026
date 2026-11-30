# COVID-19 Active-Case Forecasting — Paraná

30-day forecasting of COVID-19 **active cases** for Paraná, Brazil, comparing
compartmental, statistical, neural, and pretrained time-series models on a
common evaluation protocol.

**Authors:** Livia Lelis · Maria Brandão · Rodrigo Piva · Vitor Pereira Matias
— ICMC, Universidade de São Paulo

Repository: https://github.com/icmc-ts-covid-2026/icmc-ts-covid-2026

## Setup

Requires Python 3.11+ and [`uv`](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv sync
uv run python -m unittest discover -s tests
```

With pip instead: `python -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements.txt`.
PyTorch is included; Apple Silicon uses the MPS backend, NVIDIA uses CUDA.

## Data

The surveillance snapshot is included under `data/`:

| File | Use |
| --- | --- |
| `INFORME_EPIDEMIOLOGICO_21_11_2023_GERAL.zip` | SESA case snapshot (keep zipped). |
| `PROD_PARANA____Taxa_OcupaA_A_o.xlsx` | Monthly SUS ICU beds and bed-days (optional). |

Additional material is available on [Google Drive](https://drive.google.com/drive/u/0/folders/1aoG5--EIQHGM3qSzKyFmxYVaaU5UATpI).
Use `--cases PATH` for another CSV or single-CSV ZIP.

Records are converted to an estimated infection date (symptom onset and
diagnosis dates, 5-day diagnosis delay) and an estimated recovery date
(14-day window). Daily **active cases** are the target:

```
I(t) = cumulative_cases(t) − recovered(t) − deaths(t)
```

## Quick start

```sh
# Process statewide cases
uv run python main.py process

# Forecast with SIRD (state or city)
uv run python main.py forecast --city 4106902 --population 1773718

# Other models (zero-shot or trained)
uv run python main.py forecast --model chronos2
uv run python main.py forecast --model cyclenet  --device cuda
uv run python main.py forecast --model sparsetsf --device cuda
```

`--as-of YYYY-MM-DD` sets an earlier reporting cutoff; `--help` lists all
options. Each run writes a timestamped folder under `output/`.

## Models

| Model | Type |
| --- | --- |
| SIRD | Compartmental ODE, nonnegative least-squares fit |
| ARIMA | Autoregressive integrated moving average |
| sklearn / PyTorch MLP | Feed-forward, with an optional SIR-augmented variant |
| SparseTSF | Cross-period sparse linear forecaster |
| CycleNet | Residual cycle forecasting (learnable weekly cycles) |
| Mantis 2 | Weekly epidemic foundation model, adapted to daily |
| TimesFM-3 | Zero-shot decoder-only foundation model |
| Chronos-2 | Zero-shot encoder-only foundation model |
| TiRex-2 | Zero-shot recurrent foundation model |

Model implementations live in `src/forecast/models/`. Foundation weights are
pinned and cached under `.cache/`; the first run downloads them.

## Evaluation

```sh
# Chronological 30-day benchmark (tune, evaluate, report)
uv run python -m scripts.benchmark_chronological --output output/chronological_v1 --stage all

# Matched 30-day comparison on active cases
uv run python -m scripts.compare_30day --output output/active_30day_experiment

# Rolling-origin comparison of all models
uv run python -m scripts.evaluate_models --origins 6 --device cuda
```

The benchmark splits the calendar 64/16/20% into train/validation/test,
forecasts 30 days at daily origins, and tunes context lengths and model
hyperparameters with Optuna (validation-sealed before test). Inputs use an
input-only per-window standardizer; forecasts are clipped at zero. Metrics are
MAE, MAPE, and WAPE. `notebooks/5_model_comparison.ipynb` and
`notebooks/6_optuna_tuning.ipynb` load saved results.

Published tables and figures are under `reports/`.

## Containers

**Docker** (JupyterLab on port 8888, token `covid-parana`):

```sh
docker compose up --build jupyter
```

**Apptainer** (servers without Docker):

```sh
BUILD=1 DEVICE=cuda scripts/run_optuna_apptainer.sh
JUPYTER_TOKEN=covid-parana scripts/run_jupyter_apptainer.sh
```

**SLURM** (one model per array task):

```sh
sbatch scripts/run_optuna_slurm.sh
```

See the script headers for the tunable variables (`MODELS`, `TOTAL_TRIALS`,
`SEEDS`, `DEVICE`, `LOCAL_FILES_ONLY`).

## Report

The LaTeX report is in `latex/`:

```sh
cd latex && latexmk -pdf main.tex
```

## Repository layout

```
src/data/processing/   case and ICU loading
src/forecast/models/   model implementations
src/forecast/          benchmark protocol, engine, and reporting
scripts/               evaluation, tuning, and container launchers
notebooks/             exploratory notebooks
reports/               published tables and figures
latex/                 paper source
tests/                 unit and fixture tests
```

## Tests

```sh
uv run python -m unittest discover -s tests
```
