"""Check notebook scaling against fixed chronological windows."""

from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def load_notebook_functions():
    path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "data"
        / "processing"
        / "notebook_protocol.py"
    )
    namespace = {}
    exec(
        compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace
    )
    return namespace


class WindowScalingTests(unittest.TestCase):
    def setUp(self):
        self.ns = load_notebook_functions()
        self.series = pd.Series(
            np.arange(1, 61, dtype=float) ** 2,
            index=pd.date_range("2022-01-01", periods=60),
        )

    def prepare(
        self,
        scaler,
        local=True,
        validation=True,
        delay=0,
        series=None,
        h=4,
        l=3,
    ):
        series = self.series if series is None else series
        self.ns["process_cases"] = lambda *args, **kwargs: pd.DataFrame(
            {
                "active_cases": series,
            }
        )
        return self.ns["preparar_dados_modelo"](
            "fixture",
            normalizador=scaler,
            normalizar_por_janela=local,
            k=1,
            indice_fold=0,
            h=h,
            l=l,
            criar_validacao=validation,
            atraso=delay,
        )

    def test_local_fit_uses_only_each_input_and_round_trips(self):
        for scaler in (MinMaxScaler(), StandardScaler()):
            with self.subTest(scaler=type(scaler).__name__):
                result = self.prepare(scaler)
                windows = result["janelas"]
                self.assertIsNone(windows["normalizador"])
                for subset in ("treino", "validacao", "teste"):
                    rows = (
                        windows["tabela"]
                        .query("Conjunto == @subset")
                        .reset_index(drop=True)
                    )
                    scales = windows[f"normalizadores_{subset}"]
                    self.assertEqual(len(rows), len(scales))
                    for i, row in rows.iterrows():
                        # First four columns contain the date boundaries.
                        raw_x = self.series.loc[row.iloc[1] : row.iloc[2]]
                        raw_y = self.series.loc[row.iloc[3] : row.iloc[4]]
                        expected = clone(scaler).fit(
                            raw_x.to_numpy().reshape(-1, 1)
                        )
                        for key, raw in (("X", raw_x), ("y", raw_y)):
                            np.testing.assert_allclose(
                                windows[f"{key}_{subset}"][i],
                                expected.transform(
                                    raw.to_numpy().reshape(-1, 1)
                                ).ravel(),
                            )
                    for key in ("X", "y"):
                        restored = self.ns["undo_scaling"](
                            windows[f"{key}_{subset}"], scales
                        )
                        for i, row in rows.iterrows():
                            start, end = (1, 2) if key == "X" else (3, 4)
                            np.testing.assert_allclose(
                                restored[i],
                                self.series.loc[
                                    row.iloc[start] : row.iloc[end]
                                ],
                            )
                self.assertFalse(hasattr(scaler, "n_features_in_"))

    def test_future_changes_do_not_change_input_scale(self):
        for scaler in (MinMaxScaler(), StandardScaler()):
            original = self.prepare(scaler, validation=False)["janelas"]
            changed = self.series.copy()
            changed.iloc[48:] *= 1000
            updated = self.prepare(scaler, validation=False, series=changed)[
                "janelas"
            ]
            np.testing.assert_allclose(
                original["X_teste"][0], updated["X_teste"][0]
            )
            np.testing.assert_allclose(
                original["normalizadores_teste"][0].scale_,
                updated["normalizadores_teste"][0].scale_,
            )
            self.assertFalse(
                np.allclose(original["y_teste"][0], updated["y_teste"][0])
            )

    def test_global_default_keeps_training_fold_scale(self):
        for scaler in (MinMaxScaler(), StandardScaler()):
            windows = self.prepare(scaler, local=False, validation=False)[
                "janelas"
            ]
            expected = clone(scaler).fit(
                self.series.iloc[:48].to_numpy().reshape(-1, 1)
            )
            np.testing.assert_allclose(
                windows["normalizador"].scale_, expected.scale_
            )
            np.testing.assert_allclose(
                windows["X_treino"][0],
                expected.transform(
                    self.series.iloc[:4].to_numpy().reshape(-1, 1)
                ).ravel(),
            )

    def test_constant_inputs_empty_windows_and_gaps(self):
        for scaler in (MinMaxScaler(), StandardScaler()):
            windows = self.prepare(scaler, series=self.series * 0 + 7)[
                "janelas"
            ]
            for subset in ("treino", "validacao", "teste"):
                self.assertTrue(np.isfinite(windows[f"X_{subset}"]).all())
                np.testing.assert_allclose(windows[f"y_{subset}"], 0)
            windows = self.prepare(scaler, h=60)["janelas"]
            self.assertEqual(windows["X_teste"].shape, (0, 60))
            self.assertEqual(windows["normalizadores_teste"], [])
            self.assertEqual(
                self.ns["undo_scaling"](windows["y_teste"], []).shape, (0, 3)
            )
            windows = self.prepare(scaler, delay=2)["janelas"]
            for _, row in windows["tabela"].iterrows():
                self.assertEqual((row.iloc[4] - row.iloc[1]).days, 6)

    def test_flag_requires_boolean(self):
        with self.assertRaisesRegex(ValueError, "normalizar_por_janela"):
            self.prepare(MinMaxScaler(), local="True")


if __name__ == "__main__":
    unittest.main()
