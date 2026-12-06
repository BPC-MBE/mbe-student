# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 5
Soubor  : tests/test_pharmacokinetics_gate.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Úlohy cvičení 5 vlastním integrátorem: vyžadují doplněné kroky v integrators.py
    (cvičení 1 a 2) i pravé strany a přívod v pharmacokinetics/model.py. Modely jsou
    v originálu jen v Simulinku (bez exportu); reference je analytické řešení
    (tests/data/reference_cv05.npz) [bez reference]. Testuje se opakovaná infúze léčiva
    Meronem metodou RK4 s krokem 0,01 h integrovaná po úsecích, řád konvergence po úsecích
    a bez dělení na úseky (ztráta řádu na skocích přívodu) a model sval → plazma.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from pharmacokinetics.model import dosing_rate, im_rhs, one_compartment_rhs
from pharmacokinetics.solver import dosing_schedule, exact_piecewise, integrate, own_solver

try:
    import integrators as _gate
    _GATE_ERROR: str | None = None
except Exception as exc:  # syntaktická chyba, NameError … ve studentově souboru
    _gate = None
    _line = getattr(exc, "lineno", None)
    _GATE_ERROR = type(exc).__name__ + (f", řádek {_line}" if _line else "")

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")


@pytest.fixture
def gate() -> ModuleType:
    """Vrátí modul integrators; nejde-li načíst, ukončí test chybou s českou hláškou."""
    if _gate is None:
        pytest.fail(f"Soubor integrators.py nelze načíst ({_GATE_ERROR}).", pytrace=False)
    return _gate


def at_times(t: np.ndarray, y: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Vrátí řádky y v časech ``times``, které leží na mřížce t."""
    index = np.searchsorted(t, times - 1e-9)
    np.testing.assert_allclose(t[index], times, rtol=0, atol=1e-9)
    return y[index]


def repeated_infusion(gate: ModuleType, method: str, h: float, split: bool, ke: float,
                      rate: float, t_end: float) -> float:
    """Největší odchylka opakované infúze (0,5 h á 8 h) od přesného řešení po úsecích."""
    edges, rates = dosing_schedule(t_end, 0.5, 8.0, rate)
    t, y = integrate(own_solver(gate.FixedStepIntegrator(method), h),
                     lambda tt, yy, u: one_compartment_rhs(tt, yy, u, ke),
                     lambda tt: float(dosing_rate(tt, rate, 0.5, 8.0)), np.zeros(1), edges,
                     t_end, split)
    return float(np.max(np.abs(np.asarray(y)[:, 0] - exact_piecewise(t, edges, rates, 0.0,
                                                                     ke))))


class TestRepeatedInfusion:
    @student_task
    def test_meronem_rk4(self, gate, reference) -> None:
        # Meronem 1 g á 8 h (Vd = 20 l, ke = 0,615 h^-1, u = 100 mg/(l·h)), RK4, h = 0,01 h,
        # po úsecích: největší odchylka 4,4e-10 mg/l (verify_cv05.py); tolerance 5e-9 mg/l.
        _, ke, rate = (float(v) for v in reference["meronem_params"])
        edges, _ = dosing_schedule(56.0, 0.5, 8.0, rate)
        t, y = integrate(own_solver(gate.FixedStepIntegrator("rk4"), 0.01),
                         lambda tt, yy, u: one_compartment_rhs(tt, yy, u, ke),
                         lambda tt: float(dosing_rate(tt, rate, 0.5, 8.0)), np.zeros(1),
                         edges, 56.0, True)
        c = at_times(t, np.asarray(y)[:, 0], reference["t_meronem"])
        np.testing.assert_allclose(c, reference["c_meronem"], rtol=0, atol=5e-9)

    @student_task
    @pytest.mark.parametrize("method, order", [("euler", 1), ("rk2", 2), ("rk4", 4)])
    def test_order_with_split(self, gate, method, order) -> None:
        # Po úsecích je pravá strana v každém úseku hladká a metoda má svůj řád
        # (base.yaml: ke = 1 h^-1, u = 1; h = 0,03 a 0,015 h; Euler 1,00, RK4 4,00).
        errors = [repeated_infusion(gate, method, h, True, 1.0, 1.0, 24.0)
                  for h in (0.03, 0.015)]
        assert math.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.15)

    @student_task
    def test_no_split_loses_order(self, gate) -> None:
        # Bez dělení na úseky (h = 0,015 a 0,0075 h nedělí 0,5 h) leží skok přívodu uvnitř
        # kroku a RK4 má jen 1. řád: odchylka 4,0e-3 a 2,0e-3 mg/l proti 1,3e-10 mg/l
        # po úsecích (verify_cv05.py).
        errors = [repeated_infusion(gate, "rk4", h, False, 1.0, 1.0, 24.0)
                  for h in (0.015, 0.0075)]
        assert math.log2(errors[0] / errors[1]) == pytest.approx(1.0, abs=0.2)
        assert errors[0] > 1e5 * repeated_infusion(gate, "rk4", 0.015, True, 1.0, 1.0, 24.0)


class TestIntramuscular:
    @student_task
    def test_rk4_against_bateman(self, gate, reference) -> None:
        # Penicilin G, hodnoty Simulinku (k12 = 3,776, ke = 0,76 h^-1, c_sv(0) = 35,71
        # m.j./ml), RK4, h = 0,01 h: největší odchylka 2,9e-7 m.j./ml (verify_cv05.py);
        # tolerance 3e-6 m.j./ml.
        c0 = 1e6 / (1000 * 28.0)
        t, y = gate.FixedStepIntegrator("rk4").solve(
            lambda tt, yy: im_rhs(tt, yy, 3.776, 0.76), (0.0, 8.0), np.array([c0, 0.0]), 0.01)
        y = at_times(t, np.asarray(y), reference["t_bateman"])
        np.testing.assert_allclose(y[:, 0], reference["c_muscle"], rtol=0, atol=3e-6)
        np.testing.assert_allclose(y[:, 1], reference["c_bateman"], rtol=0, atol=3e-6)

    @student_task
    @pytest.mark.parametrize("method, order", [("euler", 1), ("rk2", 2), ("rk4", 4)])
    def test_order(self, gate, reference, method, order) -> None:
        # h = 0,01 a 0,005 h: řád 1,014 (Euler), 2,021 (RK2), 4,023 (RK4); odchylka od
        # celého řádu nejvýš 0,023, tolerance 0,15 (probe_blas.py).
        c0 = 1e6 / (1000 * 28.0)
        errors = []
        for h in (0.01, 0.005):
            t, y = gate.FixedStepIntegrator(method).solve(
                lambda tt, yy: im_rhs(tt, yy, 3.776, 0.76), (0.0, 8.0), np.array([c0, 0.0]),
                h)
            y = at_times(t, np.asarray(y), reference["t_bateman"])
            errors.append(float(np.max(np.abs(y[:, 1] - reference["c_bateman"]))))
        assert math.log2(errors[0] / errors[1]) == pytest.approx(order, abs=0.15)
