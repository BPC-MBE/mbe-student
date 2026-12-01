# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
Soubor  : tests/test_integrators.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy continuity gate (integrators.py): kroky Rungeových-Kuttových metod 2. a 4. řádu
    (úkoly cvičení 2). Eulerovu metodu, časovou mřížku a smyčku FixedStepIntegrator
    testuje cvičení 1. Testy používají rovnice, které ve cvičení 2 nejsou studentským
    úkolem: x' = 0,1·x z přednášky 3, x' = −2·t·x (řešení exp(−t²)), y' = t·y a soustavu
    se závislostí na čase; očekávané hodnoty jsou spočtené ručně (Taylorův rozvoj, přednáška 3)
    a ověřené přesnou aritmetikou ve skriptu docs/wp_log/WP-3.2/verify_cv02.py.
    Srovnání s Octave na logistickém modelu je v tests/test_logistic_gate.py. Modul
    integrators se načítá ve fixture: nefunkční soubor (např. se syntaktickou chybou)
    shodí jen tyto testy, ne sběr ostatních testů.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from conftest import DummyIntegrator

try:
    import integrators as _gate
    _GATE_ERROR: str | None = None
except Exception as exc:  # syntaktická chyba, NameError … ve studentově souboru
    _gate = None
    _line = getattr(exc, "lineno", None)
    _GATE_ERROR = type(exc).__name__ + (f", řádek {_line}" if _line else "")

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

METHODS = ("rk2", "rk4")


@pytest.fixture
def gate() -> ModuleType:
    """Vrátí modul integrators; nejde-li načíst, ukončí test chybou s českou hláškou."""
    if _gate is None:
        pytest.fail(f"Soubor integrators.py nelze načíst ({_GATE_ERROR}).", pytrace=False)
    return _gate


def growth(t: float, x: np.ndarray) -> np.ndarray:
    """Rovnice x' = 0,1·x z přednášky 3 (s. 23), x(0) = 5."""
    return 0.1 * x


def gaussian(t: float, x: np.ndarray) -> np.ndarray:
    """Rovnice x' = −2·t·x s řešením x(t) = exp(−t²) pro x(0) = 1 (pravá strana závisí na t)."""
    return -2.0 * t * x


def time_scaled(t: float, y: np.ndarray) -> np.ndarray:
    """Rovnice y' = t·y: čas i stav v jednom členu; vyhodnocení v jiném čase mění výsledek."""
    return t * y


def mixed(t: float, y: np.ndarray) -> np.ndarray:
    """Soustava y1' = t, y2' = −2·y2: první složka závisí jen na čase, druhá jen na stavu."""
    return np.array([t, -2.0 * y[1]])


class TestRK2Step:
    @student_task
    def test_one_step(self, gate) -> None:
        # x' = 0,1·x, x = 5, h = 1: RK2 dává 5·(1 + z + z²/2), z = h·0,1, tedy 5,525.
        # Několik operací v plovoucí čárce: atol 1e-12.
        y = gate.rk2_step(growth, 0.0, np.array([5.0]), 1.0)
        np.testing.assert_allclose(y, [5.525], rtol=0, atol=1e-12)

    @student_task
    def test_vector_state_and_time(self, gate) -> None:
        # y1' = t z t = 2 s krokem 0,5: střední bod t + h/2 dává přesný přírůstek 1,125;
        # y2' = −2·y2 z 3: 3·(1 − 1 + 1/2) = 1,5. Výsledek (2,125; 1,5), atol 1e-12.
        y = gate.rk2_step(mixed, 2.0, np.array([1.0, 3.0]), 0.5)
        assert y.shape == (2,)
        np.testing.assert_allclose(y, [2.125, 1.5], rtol=0, atol=1e-12)

    @student_task
    def test_time_and_state_together(self, gate) -> None:
        # y' = t·y z t = 1, y = 2, h = 0,5: k1 = 0,5·(1·2) = 1, k2 = 0,5·(1,25·2,5) = 1,5625,
        # výsledek 3,5625 (přesně ve dvojkové soustavě). Odhalí k1 v jiném čase než t i jinou
        # metodu 2. řádu (Heunova metoda dává 3,625); atol 1e-12.
        y = gate.rk2_step(time_scaled, 1.0, np.array([2.0]), 0.5)
        np.testing.assert_allclose(y, [3.5625], rtol=0, atol=1e-12)

    @student_task
    def test_constant_rhs_like_euler(self, gate) -> None:
        # Pro konstantní f(t, y) = c je výsledek y + h·c (assert-hint úkolu); atol 1e-12.
        y = gate.rk2_step(lambda t, y: np.array([-1.5]), 4.0, np.array([2.0]), 0.4)
        np.testing.assert_allclose(y, [1.4], rtol=0, atol=1e-12)

    @student_task
    def test_lecture3_example(self, gate) -> None:
        # Přednáška 3, s. 23: x' = 0,1·x, x(0) = 5, h = 1, t = 15 → RK2 22,3565
        # (zdroj zaokrouhluje na 4 desetinná místa, odtud tolerance 5e-5).
        _, y = gate.FixedStepIntegrator("rk2").solve(growth, (0.0, 15.0), np.array([5.0]), 1.0)
        assert y[-1, 0] == pytest.approx(22.3565, abs=5e-5)


class TestRK4Step:
    @student_task
    def test_one_step(self, gate) -> None:
        # x' = 0,1·x, x = 5, h = 1: RK4 dává 5·(1 + z + z²/2 + z³/6 + z⁴/24), z = 0,1,
        # tedy 5,525854166666667; atol 1e-12.
        y = gate.rk4_step(growth, 0.0, np.array([5.0]), 1.0)
        np.testing.assert_allclose(y, [5.525854166666667], rtol=0, atol=1e-12)

    @student_task
    def test_vector_state_and_time(self, gate) -> None:
        # y1' = t z t = 2 s krokem 0,5: přírůstek (2,5² − 2²)/2 = 1,125 (RK4 je pro polynom
        # v t přesná); y2' = −2·y2 z 3: 3·(1 − 1 + 1/2 − 1/6 + 1/24) = 1,125; atol 1e-12.
        y = gate.rk4_step(mixed, 2.0, np.array([1.0, 3.0]), 0.5)
        assert y.shape == (2,)
        np.testing.assert_allclose(y, [2.125, 1.125], rtol=0, atol=1e-12)

    @student_task
    def test_time_and_state_together(self, gate) -> None:
        # y' = t·y z t = 1, y = 2, h = 0,5: k1 = 1, k2 = 1,5625, k3 = 0,5·(1,25·2,78125)
        # = 1,73828125, k4 = 0,5·(1,5·3,73828125) = 2,8037109375; výsledek 22943/6144
        # = 3,7342122395833335 (zlomky, verify_cv02.py). Odhalí k1 až k4 v jiném čase
        # i k4 z jiného mezikroku; atol 1e-12.
        y = gate.rk4_step(time_scaled, 1.0, np.array([2.0]), 0.5)
        np.testing.assert_allclose(y, [3.7342122395833335], rtol=0, atol=1e-12)

    @student_task
    def test_constant_rhs_like_euler(self, gate) -> None:
        # Váhy 1/6 + 1/3 + 1/3 + 1/6 = 1: pro konstantní f je výsledek y + h·c; atol 1e-12.
        y = gate.rk4_step(lambda t, y: np.array([-1.5]), 4.0, np.array([2.0]), 0.4)
        np.testing.assert_allclose(y, [1.4], rtol=0, atol=1e-12)

    @student_task
    def test_lecture3_example(self, gate) -> None:
        # Přednáška 3, s. 23: x' = 0,1·x, x(0) = 5, h = 1, t = 15 → RK4 22,4084
        # (4 desetinná místa, tolerance 5e-5).
        _, y = gate.FixedStepIntegrator("rk4").solve(growth, (0.0, 15.0), np.array([5.0]), 1.0)
        assert y[-1, 0] == pytest.approx(22.4084, abs=5e-5)


class TestRungeKuttaSolve:
    @student_task
    @pytest.mark.parametrize("method, order", [("rk2", 2.0), ("rk4", 4.0)])
    def test_convergence_order(self, gate, method, order) -> None:
        # x' = −2·t·x na [0; 2], přesně exp(−4). Poloviční krok zmenší chybu 2^p krát.
        # Pozorovaný řád pro h = 0,05 / 0,025 (RK2 2,09, RK4 4,10) se od p liší o vyšší
        # členy chyby; tolerance ±0,15. Špatný čas v k2 až k4 sníží řád na 1.
        errs = []
        for h in (0.05, 0.025):
            _, y = gate.FixedStepIntegrator(method).solve(gaussian, (0.0, 2.0),
                                                          np.array([1.0]), h)
            errs.append(abs(y[-1, 0] - math.exp(-4.0)))
        assert math.log2(errs[0] / errs[1]) == pytest.approx(order, abs=0.15)

    @student_task
    @pytest.mark.parametrize("method, values", [
        # 5·g(0,3)^n a nakonec ·g(0,1), g(z) = Taylorův polynom exp(z) 2. a 4. stupně
        ("rk2", [5.0, 6.725, 9.045125, 12.165693125, 13.443090903125]),
        ("rk4", [5.0, 6.7491875, 9.11030638203125, 12.297433190955108, 13.59076448750885]),
    ])
    def test_shortened_last_step(self, gate, method, values) -> None:
        # D37: konec 10 není násobkem h = 3; poslední krok má délku 1. Zaokrouhlení
        # v plovoucí čárce: atol 1e-12.
        t, y = gate.FixedStepIntegrator(method).solve(growth, (0.0, 10.0), np.array([5.0]), 3.0)
        np.testing.assert_allclose(t, [0.0, 3.0, 6.0, 9.0, 10.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y[:, 0], values, rtol=0, atol=1e-12)

    @student_task
    @pytest.mark.parametrize("method, tol", [("rk2", 5e-5), ("rk4", 5e-9)])
    def test_against_reference(self, gate, dummy_integrator, method, tol) -> None:
        # x' = −2·t·x, h = 0,01 proti DOP853 (rtol 1e-10): největší globální chyba RK2
        # je 1,0e-5, RK4 6,1e-10 (verify_cv02.py); tolerance pětkrát větší.
        args = (gaussian, (0.0, 2.0), np.array([1.0]), 0.01)
        t, y = gate.FixedStepIntegrator(method).solve(*args)
        t_ref, y_ref = dummy_integrator.solve(*args)
        np.testing.assert_allclose(t, t_ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y, y_ref, rtol=0, atol=tol)

    def test_dummy_integrator_has_same_interface(self) -> None:
        t, y = DummyIntegrator().solve(mixed, (0.0, 1.0), np.array([0.0, 1.0]), 0.3)
        assert t.shape == (5,) and y.shape == (5, 2)
