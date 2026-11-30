from pathlib import Path

import pandas as pd

from src.data.processing.icu import DEFAULT_ICU_WORKBOOK, process_icu_monthly


CITY = "IBGE_RES_PR"
STATE = "UF_RESIDENCIA"
SYMPTOMS = "DATA_INICIO_SINTOMAS"
DIAGNOSIS = "DATA_DIAGNOSTICO"
CASE_REPORT = "DATA_CONFIRMACAO_DIVULGACAO"
RECOVERY_REPORT = "DATA_RECUPERADO_DIVULGACAO"
DEATH = "DATA_OBITO"
DEATH_REPORT = "DATA_OBITO_DIVULGACAO"
DATE_COLUMNS = (SYMPTOMS, DIAGNOSIS, CASE_REPORT, RECOVERY_REPORT,
                DEATH, DEATH_REPORT)
REPORT_COLUMNS = [CASE_REPORT, RECOVERY_REPORT, DEATH_REPORT]
EVENT_TOTALS = {
    "new_cases": "total_cases",
    "new_recoveries": "total_recovered",
    "new_deaths": "total_deaths",
}


def recalculate_event_dates(records, diagnosis_delay, recovery_days,
                            as_of=None):
    """Estimate infection and recovery dates using the original rules."""
    symptoms = records[SYMPTOMS]
    diagnosis = records[DIAGNOSIS]
    recovered = records[RECOVERY_REPORT]
    death = records[DEATH]
    if as_of is not None:
        recovered = recovered.where(recovered.le(as_of))
        death = death.where(records[DEATH_REPORT].le(as_of))

    delay = pd.Timedelta(days=diagnosis_delay)
    diagnostic_gap = (diagnosis - symptoms).dt.days
    infection = symptoms.where(
        diagnostic_gap.ge(0) & diagnostic_gap.lt(diagnosis_delay),
        diagnosis - delay,
    )
    infection = infection.mask(death.lt(diagnosis), death - delay)

    estimated_recovery = infection + pd.Timedelta(days=recovery_days)
    recovery = recovered.where(
        recovered.ge(infection) & recovered.ge(diagnosis)
        & recovered.lt(estimated_recovery),
        estimated_recovery,
    ).mask(death.notna())
    return pd.DataFrame({"new_cases": infection, "new_recoveries": recovery,
                         "new_deaths": death})


def process_cases(path, *, city=None, as_of=None, diagnosis_delay=5,
                  recovery_days=14, icu_data: bool = False, icu_path=None):
    """Build daily cases, optionally returning (daily, icu_monthly).

    ICU data covers statewide, all-cause monthly beds and bed-days, not
    daily COVID patients. It stays separate and does not change active
    cases. Use icu_path to override the default workbook location.
    as_of limits case reporting only; ICU keeps its own monthly coverage.
    """
    if not isinstance(icu_data, bool):
        raise ValueError("icu_data must be a boolean.")
    if icu_data and city is not None:
        raise ValueError("ICU data is statewide and cannot be city-filtered.")
    if diagnosis_delay < 0 or recovery_days < 1:
        raise ValueError("Diagnosis delay must be >= 0 and recovery days >= 1.")
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".zip"}:
        raise ValueError("The case data must be a CSV or a ZIP with one CSV.")
    cutoff = pd.Timestamp(as_of) if as_of is not None else None
    latest_report = pd.NaT
    counts = pd.DataFrame()

    # Aggregate each chunk before reading more of the case archive.
    with pd.read_csv(
        path, sep=";", encoding="utf-8-sig",
        compression="zip" if suffix == ".zip" else None,
        usecols=[CITY, STATE, *DATE_COLUMNS], dtype="string",
        chunksize=250_000,
    ) as chunks:
        for records in chunks:
            for column in REPORT_COLUMNS:
                records[column] = pd.to_datetime(
                    records[column], format="%Y-%m-%d"
                )
            newest = records[REPORT_COLUMNS].max().max()
            if pd.isna(latest_report) or newest > latest_report:
                latest_report = newest

            selected = records[STATE].eq("PR")
            if city is not None:
                selected &= records[CITY].eq(str(city))
            records = records.loc[selected].copy()
            if cutoff is not None:
                records = records.loc[records[CASE_REPORT].le(cutoff)].copy()
            if records.empty:
                continue
            for column in (SYMPTOMS, DIAGNOSIS, DEATH):
                records[column] = pd.to_datetime(
                    records[column], format="%Y-%m-%d"
                )
            if records[[CASE_REPORT, DIAGNOSIS]].isna().any().any():
                raise ValueError("Missing case diagnosis or disclosure dates.")

            events = recalculate_event_dates(
                records, diagnosis_delay, recovery_days, cutoff
            )
            chunk_counts = events.apply(pd.Series.value_counts)
            counts = counts.add(chunk_counts, fill_value=0)

    if pd.isna(latest_report):
        raise ValueError("The case data has no reporting dates.")
    if cutoff is not None and cutoff > latest_report:
        raise ValueError(f"Cutoff cannot be after {latest_report.date()}.")
    cutoff = latest_report if cutoff is None else cutoff
    first_case = counts.index.min() if not counts.empty else pd.NaT
    if pd.isna(first_case) or first_case > cutoff:
        scope = "Paraná" if city is None else f"city {city}"
        raise ValueError(f"No case records for {scope} by {cutoff.date()}.")

    dates = pd.date_range(first_case, cutoff, name="date")
    daily = counts.reindex(index=dates, columns=EVENT_TOTALS)
    daily = daily.fillna(0).astype("int64")
    for event, total in EVENT_TOTALS.items():
        daily[total] = daily[event].cumsum()
    daily["active_cases"] = (daily["total_cases"] - daily["total_recovered"]
                             - daily["total_deaths"])
    if icu_data:
        workbook = DEFAULT_ICU_WORKBOOK if icu_path is None else icu_path
        return daily, process_icu_monthly(workbook)
    return daily
