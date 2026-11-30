import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from openpyxl import Workbook
from pandas.testing import assert_frame_equal

from src.controls.app import build_parser, run
from src.data.processing.cases import process_cases
from src.data.processing.icu import DEFAULT_ICU_WORKBOOK


class ProcessCasesIcuTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.cases = self.root / "cases.csv"
        pd.DataFrame([
            {
                "IBGE_RES_PR": "4106902", "UF_RESIDENCIA": "PR",
                "DATA_INICIO_SINTOMAS": "2020-01-01",
                "DATA_DIAGNOSTICO": "2020-01-02",
                "DATA_CONFIRMACAO_DIVULGACAO": "2020-01-03",
                "DATA_RECUPERADO_DIVULGACAO": "2020-01-10",
                "DATA_OBITO": None, "DATA_OBITO_DIVULGACAO": None,
            },
            {
                "IBGE_RES_PR": "4113700", "UF_RESIDENCIA": "PR",
                "DATA_INICIO_SINTOMAS": "2020-02-01",
                "DATA_DIAGNOSTICO": "2020-02-02",
                "DATA_CONFIRMACAO_DIVULGACAO": "2020-02-03",
                "DATA_RECUPERADO_DIVULGACAO": "2020-02-10",
                "DATA_OBITO": None, "DATA_OBITO_DIVULGACAO": None,
            },
        ]).to_csv(self.cases, sep=";", index=False)

        self.icu = self.root / "icu.xlsx"
        workbook = Workbook()
        sheet = workbook.active
        sheet.title = "Diarias UTI"
        sheet.cell(13, 3, "2020/Jan")
        sheet.cell(13, 6, "2020/Fev")
        for column in (3, 6):
            sheet.cell(14, column, "Diarias UTI")
            sheet.cell(14, column + 1, "LEITOS_SUS")
        sheet.append(["0000001", "Hospital A", 31, 2, None, 58, 3])
        sheet.append(["0000002", "Hospital B", 62, 3, None, 29, 1])
        workbook.save(self.icu)
        workbook.close()

    def test_default_returns_daily_cases_without_loading_icu(self):
        with patch("src.data.processing.cases.process_icu_monthly") as load:
            daily = process_cases(self.cases)
            explicit = process_cases(self.cases, icu_data=False)
        load.assert_not_called()
        assert_frame_equal(daily, explicit)
        self.assertIsInstance(daily, pd.DataFrame)
        self.assertEqual(daily.index[0], pd.Timestamp("2020-01-01"))
        self.assertEqual(daily.index[-1], pd.Timestamp("2020-02-10"))
        self.assertEqual(daily["new_cases"].sum(), 2)
        self.assertEqual(daily.loc["2020-01-03", "active_cases"], 1)

    def test_optional_icu_keeps_cases_and_monthly_units_unchanged(self):
        baseline = process_cases(self.cases)
        daily, icu = process_cases(
            self.cases, icu_data=True, icu_path=self.icu,
        )
        assert_frame_equal(daily, baseline)
        expected = pd.DataFrame({
            "icu_beds": [5, 4], "icu_bed_days": [93, 87],
        }, index=pd.Index(["2020-01", "2020-02"], name="month"))
        assert_frame_equal(icu, expected)
        self.assertNotIn("icu_beds", daily.columns)

    def test_default_workbook_and_case_cutoff(self):
        with patch(
            "src.data.processing.cases.process_icu_monthly",
            return_value=pd.DataFrame(),
        ) as load:
            daily, _ = process_cases(
                self.cases, icu_data=True, as_of="2020-01-05",
            )
        load.assert_called_once_with(DEFAULT_ICU_WORKBOOK)
        self.assertEqual(daily.index[-1], pd.Timestamp("2020-01-05"))
        self.assertEqual(daily["new_cases"].sum(), 1)

    def test_boolean_flag_is_required(self):
        for invalid in (None, 0, 1, "False", "True"):
            with self.subTest(flag=invalid):
                with self.assertRaisesRegex(ValueError, "boolean"):
                    process_cases(self.cases, icu_data=invalid)

    def test_statewide_icu_cannot_be_used_for_city_cases(self):
        with self.assertRaisesRegex(ValueError, "statewide"):
            process_cases(self.cases, city="4106902", icu_data=True)
        daily = process_cases(self.cases, city="4106902")
        self.assertEqual(daily["new_cases"].sum(), 1)

    def test_requested_missing_workbook_is_reported(self):
        with self.assertRaises(FileNotFoundError):
            process_cases(
                self.cases, icu_data=True, icu_path=self.root / "missing.xlsx",
            )

    def test_cli_keeps_icu_export_separate_and_optional(self):
        for city, workbook, include_icu in (
            (None, self.icu, True),
            (None, self.root / "missing.xlsx", False),
            ("4106902", self.icu, False),
        ):
            with self.subTest(city=city, workbook=workbook):
                destination = self.root / f"run_{city}_{include_icu}"
                destination.mkdir()
                argv = ["process", "--cases", str(self.cases)]
                if city is not None:
                    argv.extend(["--city", city])
                args = build_parser().parse_args(argv)
                with (
                    patch("src.controls.app.ICU_WORKBOOK", workbook),
                    patch("src.controls.app.make_output_dir",
                          return_value=destination),
                    patch("src.controls.app.save_series_plot"),
                ):
                    output = run(args)
                self.assertTrue((output / "cases_daily.csv").is_file())
                self.assertEqual(
                    (output / "icu_monthly.csv").is_file(), include_icu,
                )


if __name__ == "__main__":
    unittest.main()
