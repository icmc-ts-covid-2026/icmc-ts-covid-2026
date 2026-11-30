import argparse
import json
import re
from datetime import date, datetime
from pathlib import Path
from tempfile import mkdtemp
from zipfile import BadZipFile
from zoneinfo import ZoneInfo

import pandas as pd
from openpyxl.utils.exceptions import InvalidFileException

from src.controls.plots import save_series_plot
from src.data.processing.cases import process_cases
from src.data.processing.icu import DEFAULT_ICU_WORKBOOK
from src.forecast.models.chronos2 import DEFAULT_MODEL, forecast_chronos2
from src.forecast.models.cyclenet import forecast_cyclenet
from src.forecast.models.mantis2 import forecast_mantis2
from src.forecast.models.sird import forecast_sird
from src.forecast.models.sparsetsf import forecast_sparsetsf
from src.forecast.models.timesfm3 import forecast_timesfm3
from src.forecast.models.tirex2 import forecast_tirex2
from src.forecast.models.notebook_cli import (
    forecast_arima, forecast_pytorch_mlp, forecast_pytorch_mlp_sim,
    forecast_sklearn_mlp,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ROOT / "data" / "INFORME_EPIDEMIOLOGICO_21_11_2023_GERAL.zip"
ICU_WORKBOOK = DEFAULT_ICU_WORKBOOK
PARANA_POPULATION = 11_444_380  # IBGE 2022 Census
MODELS = {
    "sird": forecast_sird,
    "chronos2": forecast_chronos2,
    "cyclenet": forecast_cyclenet,
    "sparsetsf": forecast_sparsetsf,
    "tirex2": forecast_tirex2,
    "timesfm3": forecast_timesfm3,
    "mantis2": forecast_mantis2,
    "sklearn_mlp": forecast_sklearn_mlp,
    "pytorch_mlp": forecast_pytorch_mlp,
    "pytorch_mlp_sim": forecast_pytorch_mlp_sim,
    "arima": forecast_arima,
}
DEFAULT_FIT_DAYS = {
    "sird": 14, "chronos2": 512, "cyclenet": 56, "sparsetsf": 56,
    "tirex2": 512, "timesfm3": 512, "mantis2": 512,
    "sklearn_mlp": 30, "pytorch_mlp": 30,
    "pytorch_mlp_sim": 30, "arima": 30,
}


def build_parser():
    """Define the processing and forecast commands and their defaults."""
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--cases", type=Path, default=DEFAULT_CASES,
                        help="path to a SESA case CSV or single-CSV ZIP")
    shared.add_argument("--city", metavar="IBGE_CODE",
                        help="Paraná municipality code (default: statewide)")
    shared.add_argument("--as-of", type=date.fromisoformat,
                        metavar="YYYY-MM-DD",
                        help="case reporting cutoff (default: latest report)")
    shared.add_argument("--diagnosis-delay", type=int, default=5,
                        help="assumed days to diagnosis (default: 5)")
    shared.add_argument("--recovery-days", type=int, default=14,
                        help="assumed days to recovery (default: 14)")

    parser = argparse.ArgumentParser(description="Paraná COVID-19 pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("process", parents=[shared], help="process case data")
    forecast = commands.add_parser("forecast", parents=[shared],
                                   help="process cases and run a forecast")
    forecast.add_argument("--model", choices=MODELS, default="sird",
                          help="forecast model (default: sird)")
    forecast.add_argument("--population", type=int,
                          help="population (required for city SIRD forecasts)")
    forecast.add_argument("--fit-days", type=int,
                          help="context days (defaults: SIRD 14, Chronos-2 "
                               "512, CycleNet/SparseTSF 56)")
    forecast.add_argument("--horizon", type=int, default=14,
                          help="days to project (default: 14)")
    forecast.add_argument("--period", type=int, default=7,
                          help="CycleNet/SparseTSF period (default: 7)")
    forecast.add_argument("--model-type", choices=("linear", "mlp"),
                          default="linear", help="neural backbone")
    forecast.add_argument("--epochs", type=int, default=30,
                          help="training epochs (default: 30)")
    forecast.add_argument("--batch-size", type=int, default=64,
                          help="training batch size (default: 64)")
    forecast.add_argument("--learning-rate", type=float,
                          help="optimizer learning rate (model default)")
    forecast.add_argument("--raw-scale", action="store_true",
                          help="train on counts instead of log1p(counts)")
    forecast.add_argument("--seed", type=int, default=2024,
                          help="training random seed (default: 2024)")
    forecast.add_argument(
        "--device", help="torch device: cpu, cuda, or mps (default: auto)"
    )
    forecast.add_argument("--chronos-model", default=DEFAULT_MODEL,
                          help="Hugging Face Chronos-2 model ID")
    forecast.add_argument("--chronos-revision",
                          help="optional immutable model revision")
    forecast.add_argument("--local-files-only", action="store_true",
                          help="use cached Chronos-2 weights without network")
    return parser


def make_output_dir():
    """Create a unique run folder that sorts by São Paulo local time."""
    output = ROOT / "output"
    output.mkdir(exist_ok=True)
    stamp = datetime.now(ZoneInfo("America/Sao_Paulo"))
    return Path(mkdtemp(prefix=stamp.strftime("%Y-%m-%d_%H%M%S_%f_"),
                       dir=output))


def run(args):
    """Process inputs, run the model, and save results and plots."""
    include_icu = args.city is None and ICU_WORKBOOK.is_file()
    processed = process_cases(
        args.cases, city=args.city, as_of=args.as_of,
        diagnosis_delay=args.diagnosis_delay,
        recovery_days=args.recovery_days,
        icu_data=include_icu, icu_path=ICU_WORKBOOK,
    )
    daily, icu = processed if include_icu else (processed, None)
    forecast = None
    cutoff = str(daily.index[-1].date())
    scope = "Paraná" if args.city is None else f"Paraná · IBGE {args.city}"
    metadata = {
        "command": args.command, "city": args.city, "as_of": cutoff,
        "cases": str(args.cases.resolve()),
        "diagnosis_delay": args.diagnosis_delay,
        "recovery_days": args.recovery_days,
    }
    if args.command == "forecast":
        fit_days = (args.fit_days if args.fit_days is not None
                    else DEFAULT_FIT_DAYS[args.model])
        model_options = {}
        if args.model in {"cyclenet", "sparsetsf"}:
            model_options.update(
                period=args.period, model_type=args.model_type,
                log_transform=not args.raw_scale, epochs=args.epochs,
                batch_size=args.batch_size, device=args.device,
                seed=args.seed,
            )
            if args.learning_rate is not None:
                model_options["learning_rate"] = args.learning_rate
        elif args.model in {"sklearn_mlp", "pytorch_mlp", "pytorch_mlp_sim",
                            "arima"}:
            model_options.update(device=args.device, seed=args.seed)
            if args.model.startswith("pytorch_mlp"):
                model_options["epochs"] = args.epochs
        elif args.model == "chronos2":
            model_options.update(
                device=args.device, model_id=args.chronos_model,
                revision=args.chronos_revision,
                local_files_only=args.local_files_only,
            )
        elif args.model in {"tirex2", "timesfm3", "mantis2"}:
            model_options.update(
                device=args.device, local_files_only=args.local_files_only,
            )
        observed, forecast, parameters = MODELS[args.model](
            daily, population=args.population, fit_days=fit_days,
            horizon=args.horizon, **model_options,
        )
        metadata.update(model=args.model, population=args.population,
                        fit_days=fit_days, horizon=args.horizon)
        if args.model == "sird":
            metadata["fitted_rates"] = parameters
        else:
            metadata["parameters"] = parameters
    if icu is not None:
        metadata["icu_workbook"] = str(ICU_WORKBOOK)

    output = make_output_dir()
    daily.to_csv(output / "cases_daily.csv")
    case_labels = {"active_cases": "Active cases",
                   "new_cases": "New cases by estimated infection date"}
    save_series_plot(daily, case_labels, f"{scope} cases through {cutoff}",
                     output / "cases_daily.png")
    if forecast is not None:
        forecast.to_csv(output / "forecast.csv")
        labels = {column: column.capitalize() for column in observed.columns}
        title = f"{scope} {args.model.upper()} projection from {cutoff}"
        point_forecast = forecast[list(observed.columns)]
        save_series_plot(observed, labels, title, output / "forecast.png",
                         forecast=point_forecast)
    if icu is not None:
        icu.to_csv(output / "icu_monthly.csv")
        icu.index = pd.to_datetime(icu.index, format="%Y-%m")
        save_series_plot(icu, {"icu_beds": "Reported SUS ICU beds",
                              "icu_bed_days": "Reported ICU bed-days"},
                         "Paraná monthly ICU activity and capacity",
                         output / "icu_monthly.png")
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n",
                                    encoding="utf-8")
    return output


def main(argv=None):
    """Validate CLI arguments and report the completed run folder."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.city is not None and not re.fullmatch(r"41[0-9]{5}", args.city):
        parser.error("--city must be a seven-digit Paraná IBGE code.")
    if args.diagnosis_delay < 0 or args.recovery_days < 1:
        parser.error("Use --diagnosis-delay >= 0 and --recovery-days >= 1.")
    if args.command == "forecast":
        if args.model == "sird":
            if args.population is None:
                if args.city is not None:
                    parser.error("City SIRD forecasts require --population.")
                args.population = PARANA_POPULATION
            if args.population < 1:
                parser.error("Use a positive --population.")
            fit_days = (args.fit_days if args.fit_days is not None else 14)
            if fit_days < 3:
                parser.error("SIRD requires at least 3 --fit-days.")
        if args.fit_days is not None and args.fit_days < 1:
            parser.error("Use positive --fit-days.")
        if args.horizon < 1:
            parser.error("Use a positive --horizon.")
    try:
        output = run(args)
    except (OSError, ValueError, RuntimeError, BadZipFile,
            InvalidFileException) as error:
        parser.error(str(error))
    print(f"Saved run to {output}")
    return 0
