import re
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


MONTHS = {name: number for number, name in enumerate(
    "Jan Fev Mar Abr Mai Jun Jul Ago Set Out Nov Dez".split(), start=1
)}
DEFAULT_ICU_WORKBOOK = (
    Path(__file__).resolve().parents[3]
    / "data" / "PROD_PARANA____Taxa_OcupaA_A_o.xlsx"
)


def process_icu_monthly(path):
    """Sum ICU beds and ICU bed-days per month across CNES hospitals."""
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if "Diarias UTI" not in workbook.sheetnames:
            raise ValueError("The ICU workbook needs a 'Diarias UTI' sheet.")
        rows = list(workbook["Diarias UTI"].values)
    finally:
        workbook.close()

    if len(rows) < 15:
        raise ValueError("The ICU sheet is missing its monthly data table.")

    hospitals = {}
    for row in rows[14:]:
        code = str(row[0]).strip()
        if not re.fullmatch(r"[0-9]{1,7}", code):
            continue
        code = code.zfill(7)
        if code in hospitals:
            raise ValueError(f"Duplicate CNES hospital code {code}.")
        hospitals[code] = row
    if not hospitals:
        raise ValueError("The ICU sheet has no CNES hospital rows.")

    monthly = []
    for column, label in enumerate(rows[12][2:], start=2):
        match = re.fullmatch(r"(\d{4})/([A-Za-z]{3})", str(label))
        if not match:
            continue
        year, month = match.groups()
        headers = rows[13][column:column + 2]
        if month not in MONTHS or headers != ("Diarias UTI", "LEITOS_SUS"):
            raise ValueError(f"Unexpected ICU columns for {label}.")

        days = beds = 0
        for code, row in hospitals.items():
            bed_days, bed_count = row[column:column + 2]
            if any(type(value) is not int or value < 0
                   for value in (bed_days, bed_count)):
                raise ValueError(f"Invalid ICU counts for {code} in {label}.")
            days += bed_days
            beds += bed_count
        monthly.append((f"{year}-{MONTHS[month]:02d}", beds, days))

    if not monthly or len({row[0] for row in monthly}) != len(monthly):
        raise ValueError("The ICU sheet must contain unique months.")
    return pd.DataFrame(sorted(monthly), columns=[
        "month", "icu_beds", "icu_bed_days",
    ]).set_index("month")
