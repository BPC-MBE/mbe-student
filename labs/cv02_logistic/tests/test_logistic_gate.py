# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
Soubor  : tests/test_logistic_gate.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Úlohy cvičení 2 vlastním integrátorem: vyžadují doplněné kroky v integrators.py
    i pravou stranu logistického modelu (a proměnnou kapacitu) v logistic/model.py.
    Konstantní kapacita: výsledek Eulerovy metody, RK2 a RK4 se porovnává s během
    původních skriptů MATLAB v Octave (tests/data/octave_cv02_*.npz), stejný algoritmus
    i krok, relativně 1e-12. Proměnná kapacita K(t): spojitý model (D37) proti přesnému
    řešení (tests/data/reference_cv02_variable_capacity.npz) a řád konvergence metod.
    Testy samotných kroků RK2 a RK4 jsou v tests/test_integrators.py.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from logistic.config import CapacityConfig, ModelConfig
from logistic.solver import make_rhs, simulate

try:
    import integrators as _gate
    _GATE_ERROR: str | None = None
except Exception as exc:  # syntaktická chyba, NameError … ve studentově souboru
    _gate = None
    _line = getattr(exc, "lineno", None)
    _GATE_ERROR = type(exc).__name__ + (f", řádek {_line}" if _line else "")

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

MODEL = ModelConfig(P0=0.1, r=1.0, K=1.0)                      # zadání s. 18, MATLAB
CAPACITY = CapacityConfig(amplitude=0.5, frequency=0.5, bias=1.0)  # zadání s. 18 g


@pytest.fixture
def gate() -> ModuleType:
    """Vrátí modul integrators; nejde-li načíst, ukončí test chybou s českou hláškou."""
    if _gate is None:
        pytest.fail(f"Soubor integrators.py nelze načíst ({_GATE_ERROR}).", pytrace=False)
    return _gate


def model_from(ref: dict[str, np.ndarray]) -> ModelConfig:
    """Vrátí parametry modelu uložené v referenci z Octave."""
    return ModelConfig(P0=float(ref["P0"]), r=float(ref["r"]), K=float(ref["K"]))


class TestOctaveConstantCapacity:
    """Konstantní K: stejný algoritmus i krok jako MATLAB, rozdíl jen zaokrouhlovací."""

    @student_task
    @pytest.mark.parametrize("method, key", [("euler", "P"), ("rk2", "P2"), ("rk4", "P4")])
    def test_srovnani(self, gate, octave_srovnani, method, key) -> None:
        # mbe_cv02_srovnani_numerickych_metod_2026.m (deltaT = 0,2, tmax = 10);
        # kritérium WP-3.2 max. relativní rozdíl 1e-12.
        r = octave_srovnani
        t, p = simulate(gate.FixedStepIntegrator(method), make_rhs(model_from(r)),
                        float(r["P0"]), float(r["tmax"]), float(r["deltaT"]))
        np.testing.assert_allclose(t, r["t_disk"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(p, r[key], rtol=1e-12, atol=0)

    @student_task
    @pytest.mark.parametrize("method, key", [("euler", "P_const"), ("rk2", "P2_const")])
    def test_logisticky(self, gate, octave_logisticky, method, key) -> None:
        # mbe_cv02_logisticky_2026.m, první část (deltaT = 0,1, K = 1); tolerance jako výše.
        r = octave_logisticky
        t, p = simulate(gate.FixedStepIntegrator(method), make_rhs(model_from(r)),
                        float(r["P0"]), float(r["tmax"]), float(r["deltaT"]))
        np.testing.assert_allclose(t, r["t_disk"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(p, r[key], rtol=1e-12, atol=0)


class TestVariableCapacityWithGate:
    """Proměnná kapacita K(t) jako spojitý model (D37): K se vyhodnotí v čase volání f."""

    @student_task
    @pytest.mark.parametrize("method, tol", [("euler", 0.04), ("rk2", 2e-3), ("rk4", 1e-5)])
    def test_against_exact(self, gate, variable_reference, method, tol) -> None:
        # h = 0,1 jako mbe_cv02_logisticky_2026.m; největší odchylka od přesného řešení
        # (solve_ivp, rtol 1e-13) je Euler 2,9e-2, RK2 1,5e-3, RK4 5,7e-6
        # (verify_cv02.py); tolerance s rezervou do dalšího řádu velikosti chyby.
        ref = variable_reference
        t, p = simulate(gate.FixedStepIntegrator(method), make_rhs(MODEL, CAPACITY),
                        MODEL.P0, 10.0, 0.1)
        idx = np.rint(t / 0.01).astype(int)  # časy i·0,1 jsou na mřížce reference 0:0,01:10
        np.testing.assert_allclose(ref["t"][idx], t, rtol=0, atol=1e-9)
        assert np.max(np.abs(p - ref["P"][idx])) < tol

    @student_task
    @pytest.mark.parametrize("method, order", [("euler", 1.0), ("rk2", 2.0), ("rk4", 4.0)])
    def test_convergence_order(self, gate, variable_reference, method, order) -> None:
        # Chyba v t = 10 pro h = 0,025 a 0,0125: pozorovaný řád Euler 1,01, RK2 1,97,
        # RK4 4,10 (verify_cv02.py). Kapacita vyhodnocená v jiném čase, než metoda
        # potřebuje (např. K(t + h) jako MATLAB), sníží řád RK2 a RK4 na 1; tolerance ±0,15.
        exact = float(variable_reference["P"][-1])
        errs = []
        for h in (0.025, 0.0125):
            _, p = simulate(gate.FixedStepIntegrator(method), make_rhs(MODEL, CAPACITY),
                            MODEL.P0, 10.0, h)
            errs.append(abs(p[-1] - exact))
        assert math.log2(errs[0] / errs[1]) == pytest.approx(order, abs=0.15)
