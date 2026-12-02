# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 3
Soubor  : tests/test_predator_prey_gate.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Úlohy cvičení 3 vlastním integrátorem: vyžadují doplněné kroky v integrators.py
    (cvičení 1 a 2) i pravé strany modelů v predator_prey/model.py. Model dravec–kořist:
    Eulerova metoda, RK2 a RK4 se porovnávají s během původních skriptů MATLAB v Octave
    (tests/data/octave_cv03_dravec_korist.npz, octave_cv03_parametry.npz), stejný
    algoritmus i krok, relativně 1e-12. Trojdruhový model (Simulink, bez exportu, D40):
    proti přesnému řešení (tests/data/reference_cv03_three_species.npz) a řád konvergence
    metod.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from predator_prey.config import (ModelConfig, SweepConfig, ThreeSpeciesConfig, VariantAConfig,
                                  VariantBConfig)
from predator_prey.solver import (make_lv_rhs, make_three_species_rhs, simulate, sweep_model,
                                  sweep_values, three_species_initial)

try:
    import integrators as _gate
    _GATE_ERROR: str | None = None
except Exception as exc:  # syntaktická chyba, NameError … ve studentově souboru
    _gate = None
    _line = getattr(exc, "lineno", None)
    _GATE_ERROR = type(exc).__name__ + (f", řádek {_line}" if _line else "")

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

THREE = ThreeSpeciesConfig(variants=["a", "b"], a=0.005, b=0.2, d=5e-4, e=0.3, s=0.1,
                           P0=100.0, Q0=10.0, t_end=500.0, method="rk4", h=0.01)
VAR_A = VariantAConfig(R=30.0, T0=1000.0)
VAR_B = VariantBConfig(c=100.0, K=1500.0, T0=1000.0)
SWEEP = ("r", "s", "a", "b", "P0", "Q0")


@pytest.fixture
def gate() -> ModuleType:
    """Vrátí modul integrators; nejde-li načíst, ukončí test chybou s českou hláškou."""
    if _gate is None:
        pytest.fail(f"Soubor integrators.py nelze načíst ({_GATE_ERROR}).", pytrace=False)
    return _gate


def model_from(ref: dict[str, np.ndarray]) -> ModelConfig:
    """Vrátí parametry modelu uložené v referenci z Octave."""
    return ModelConfig(**{k: float(ref[k]) for k in ("P0", "Q0", "r", "a", "b", "s")})


class TestOctaveLotkaVolterra:
    """Stejný algoritmus i krok jako MATLAB, rozdíl jen zaokrouhlovací."""

    @student_task
    @pytest.mark.parametrize("method, p_key, q_key", [
        ("euler", "P", "Q"), ("rk2", "P2", "Q2"), ("rk4", "P4", "Q4"),
        ("euler", "P_1", "Q_1"), ("rk2", "P2_1", "Q2_1")])
    def test_dravec_korist(self, gate, octave_lv, method, p_key, q_key) -> None:
        # mbe_cv03_dravec_korist_2026.m (deltaT = 0,1, tmax = 200; buňka „alternativne“
        # a první buňka, klíče *_1); kritérium WP-3.3 max. relativní rozdíl 1e-12.
        o = octave_lv
        m = model_from(o)
        t, y = simulate(gate.FixedStepIntegrator(method), make_lv_rhs(m), [m.P0, m.Q0],
                        float(o["tmax"]), float(o["deltaT"]))
        np.testing.assert_allclose(t, o["t_disk"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y[:, 0], o[p_key], rtol=1e-12, atol=0)
        np.testing.assert_allclose(y[:, 1], o[q_key], rtol=1e-12, atol=0)

    @student_task
    @pytest.mark.parametrize("parameter", SWEEP)
    def test_parametry(self, gate, octave_lv, octave_parametry, parameter) -> None:
        # mbe_cv03_dravec_korist_parametry_2026.m: RK2, h = 0,01, tmax = 200, první
        # a poslední hodnota veličiny (ostatní podle verify_cv03.py, všech 60 běhů);
        # porovnání v časech 0, 1, …, 200 (každý 100. krok), relativně 1e-12.
        o = octave_parametry
        values = o[f"values_{parameter}"]
        for i in (0, len(values) - 1):
            m = sweep_model(model_from(octave_lv), parameter, float(values[i]))
            t, y = simulate(gate.FixedStepIntegrator("rk2"), make_lv_rhs(m), [m.P0, m.Q0],
                            float(o["tmax"]), float(o["h"]))
            np.testing.assert_allclose(t[::100], o["t"], rtol=0, atol=1e-9)
            np.testing.assert_allclose(y[::100, 0], o[f"P_{parameter}"][i], rtol=1e-12, atol=0)
            np.testing.assert_allclose(y[::100, 1], o[f"Q_{parameter}"][i], rtol=1e-12, atol=0)


class TestSweepValues:
    @pytest.mark.parametrize("parameter, start, stop", [
        ("r", 0.05, 0.5), ("s", 0.05, 0.5), ("a", 0.01, 0.2), ("b", 0.05, 0.5),
        ("P0", 50.0, 500.0), ("Q0", 10.0, 100.0)])
    def test_like_linspace_in_octave(self, octave_parametry, parameter, start, stop) -> None:
        # Hodnoty veličin jako linspace v MATLABu (Octave); rozdíl nejvýše zaokrouhlení.
        sw = SweepConfig(parameter=parameter, start=start, stop=stop, count=10, method="rk2",
                         h=0.01)
        np.testing.assert_allclose(sweep_values(sw), octave_parametry[f"values_{parameter}"],
                                   rtol=1e-15, atol=0)


class TestThreeSpeciesWithGate:
    """Trojdruhový model (Simulink): bez exportu, proti přesnému řešení [bez reference]."""

    @student_task
    @pytest.mark.parametrize("variant", ["a", "b"])
    def test_rk4_against_exact(self, gate, three_species_reference, variant) -> None:
        # RK4, h = 0,01 (MaxStep Simulinku), t ≤ 500: největší odchylka od přesného řešení
        # (solve_ivp, rtol 2,3e-14) je 4,7e-11 (a) a 6,1e-11 (b), na úrovni zaokrouhlovacích
        # chyb (verify_cv03.py); tolerance 1e-9.
        ref = three_species_reference
        f = make_three_species_rhs(THREE, variant, VAR_A, VAR_B)
        y0 = three_species_initial(THREE, variant, VAR_A, VAR_B)
        t, y = simulate(gate.FixedStepIntegrator("rk4"), f, y0, 500.0, 0.01)
        idx = np.rint(t / 0.5).astype(int)
        on_ref = np.abs(t - 0.5 * idx) < 1e-9  # časy na mřížce reference 0:0,5:500
        assert on_ref.sum() == 1001
        assert np.max(np.abs(y[on_ref] - ref[f"y_{variant}_1000"][idx[on_ref]])) < 1e-9

    @student_task
    @pytest.mark.parametrize("method, steps, order", [
        ("euler", (0.02, 0.01), 1.0), ("rk2", (0.1, 0.05), 2.0), ("rk4", (0.5, 0.25), 4.0)])
    @pytest.mark.parametrize("variant", ["a", "b"])
    def test_convergence_order(self, gate, three_species_reference, variant, method, steps,
                               order) -> None:
        # Chyba v t = 100 pro dva kroky: pozorovaný řád Euler 1,00 a 1,01, RK2 2,02 a 2,00,
        # RK4 3,98 a 4,00 (varianta a, b; verify_cv03.py); tolerance ±0,15.
        exact = three_species_reference[f"y_{variant}_1000"][200]  # t = 100
        f = make_three_species_rhs(THREE, variant, VAR_A, VAR_B)
        y0 = three_species_initial(THREE, variant, VAR_A, VAR_B)
        errs = []
        for h in steps:
            _, y = simulate(gate.FixedStepIntegrator(method), f, y0, 100.0, h)
            errs.append(np.max(np.abs(y[-1] - exact)))
        assert math.log2(errs[0] / errs[1]) == pytest.approx(order, abs=0.15)
