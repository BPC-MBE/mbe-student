# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 1
Soubor  : tests/test_integrators.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy continuity gate (integrators.py): krok Eulerovy metody (úkol cvičení 1),
    časová mřížka a smyčka FixedStepIntegrator. Kroky RK2 a RK4 testuje cvičení 2.
    Testy kroku používají rovnici x' = 0,1·x z přednášky 3, která ve cvičení 1 není
    studentským úkolem; tabulka ze s. 13 a srovnání s Octave používají studentovu funkci
    cooling_rhs. Modul integrators se načítá ve fixture: nefunkční soubor (např. se
    syntaktickou chybou) shodí jen tyto testy, ne sběr ostatních testů.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from conftest import DummyIntegrator, reference_grid
from cooling.model import cooling_rhs

try:
    import integrators as _gate
    _GATE_ERROR: str | None = None
except Exception as exc:  # syntaktická chyba, NameError … ve studentově souboru
    _gate = None
    _line = getattr(exc, "lineno", None)
    _GATE_ERROR = type(exc).__name__ + (f", řádek {_line}" if _line else "")

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

# Tabulka Eulerovy metody, prezentace cvičení 1, s. 13 (Δt = 1 h), zaokrouhleno na 4 místa.
TABLE_P13 = [100, 60, 40, 30, 25, 22.5, 21.25, 20.625, 20.3125, 20.1563]


@pytest.fixture
def gate() -> ModuleType:
    """Vrátí modul integrators; nejde-li načíst, ukončí test chybou s českou hláškou."""
    if _gate is None:
        pytest.fail(f"Soubor integrators.py nelze načíst ({_GATE_ERROR}).", pytrace=False)
    return _gate


def growth(t: float, x: np.ndarray) -> np.ndarray:
    """Rovnice x' = 0,1·x z přednášky 3 (s. 23), x(0) = 5."""
    return 0.1 * x


def cooling(t: float, y: np.ndarray) -> np.ndarray:
    """Model ochlazování s hodnotami zadání (k = 0,5 h^-1, τp = 20 °C), studentova funkce."""
    return cooling_rhs(t, y, 0.5, 20.0)


class TestEulerStep:
    @student_task
    def test_one_step(self, gate) -> None:
        # Hodnoty jsou přesné na zaokrouhlení v plovoucí čárce (jedna operace): atol 1e-12.
        y = gate.euler_step(growth, 0.0, np.array([5.0]), 1.0)
        np.testing.assert_allclose(y, [5.5], rtol=0, atol=1e-12)

    @student_task
    def test_vector_state_and_time(self, gate) -> None:
        # Stav s více složkami a pravá strana závislá na čase; tolerance jako výše.
        f = lambda t, y: np.array([t, -2.0 * y[1]])  # noqa: E731
        y = gate.euler_step(f, 2.0, np.array([1.0, 3.0]), 0.5)
        assert y.shape == (2,)
        np.testing.assert_allclose(y, [2.0, 0.0], rtol=0, atol=1e-12)

    @student_task
    def test_lecture3_example(self, gate) -> None:
        # Přednáška 3, s. 23: x' = 0,1·x, x(0) = 5, h = 1, t = 15 → Euler 20,8862
        # (zdroj zaokrouhluje na 4 desetinná místa, odtud tolerance 5e-5).
        _, y = gate.FixedStepIntegrator("euler").solve(growth, (0.0, 15.0), np.array([5.0]), 1.0)
        assert y[-1, 0] == pytest.approx(20.8862, abs=5e-5)

    @student_task
    def test_first_order_convergence(self, gate) -> None:
        # Eulerova metoda je 1. řádu: poloviční krok zhruba polovičí chybu v t = 15.
        # Pozorovaný řád se od 1 liší o vyšší členy chyby; tolerance ±0,15.
        exact = 5.0 * math.exp(1.5)
        errs = []
        for h in (0.1, 0.05, 0.025):
            _, y = gate.FixedStepIntegrator("euler").solve(growth, (0.0, 15.0),
                                                           np.array([5.0]), h)
            errs.append(abs(y[-1, 0] - exact))
        assert math.log2(errs[1] / errs[2]) == pytest.approx(1.0, abs=0.15)

    @student_task
    def test_shortened_last_step(self, gate) -> None:
        # D37: konec 10 není násobkem h = 3; poslední krok má délku 1.
        # Hodnoty: 5 → 6,5 → 8,45 → 10,985 → 12,0835; zaokrouhlení v plovoucí čárce, atol 1e-12.
        t, y = gate.FixedStepIntegrator("euler").solve(growth, (0.0, 10.0), np.array([5.0]), 3.0)
        np.testing.assert_allclose(t, [0.0, 3.0, 6.0, 9.0, 10.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y[:, 0], [5.0, 6.5, 8.45, 10.985, 12.0835], rtol=0, atol=1e-12)

    @student_task
    def test_against_reference(self, gate, dummy_integrator) -> None:
        # Euler s h = 0,001 proti DOP853 (rtol 1e-10): globální chyba Eulera pro x' = λ·x
        # je přibližně h·λ²·t·x(t)/2 ≈ 1,7e-3 (λ = 0,1, t = 15, x ≈ 22,4); tolerance 5e-3.
        args = (growth, (0.0, 15.0), np.array([5.0]), 0.001)
        t, y = gate.FixedStepIntegrator("euler").solve(*args)
        t_ref, y_ref = dummy_integrator.solve(*args)
        np.testing.assert_allclose(t, t_ref, rtol=0, atol=1e-12)
        np.testing.assert_allclose(y, y_ref, rtol=0, atol=5e-3)


class TestCoolingWithGate:
    """Úloha cvičení 1 vlastním integrátorem: vyžaduje euler_step i cooling_rhs."""

    @student_task
    def test_table_page_13(self, gate) -> None:
        # Tabulka s. 13 (Δt = 1 h); tolerance 5e-5 pokrývá zaokrouhlení zdroje na 4 místa.
        t, y = gate.FixedStepIntegrator("euler").solve(cooling, (0.0, 9.0),
                                                       np.array([100.0]), 1.0)
        np.testing.assert_array_equal(t, np.arange(10.0))
        np.testing.assert_allclose(y[:, 0], TABLE_P13, rtol=0, atol=5e-5 + 1e-12)

    @student_task
    def test_matches_octave(self, gate, octave_ref) -> None:
        # mbe_cv01_symb_euler_2026.m v Octave (deltaT = 0,1 h, tmax = 10 h): stejný algoritmus
        # i krok, rozdíl jen zaokrouhlovací; kritérium WP-3.1 max. relativní rozdíl 1e-12.
        r = octave_ref
        t, y = gate.FixedStepIntegrator("euler").solve(
            lambda tt, yy: cooling_rhs(tt, yy, float(r["k"]), float(r["Tp"])),
            (0.0, float(r["tmax"])), np.array([float(r["T0"])]), float(r["deltaT"]))
        np.testing.assert_allclose(t, r["t_disk"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y[:, 0], r["T"], rtol=1e-12, atol=0)


class TestTimeGrid:
    def test_multiple_of_step(self, gate) -> None:
        t = gate.time_grid((0.0, 10.0), 0.1)
        assert len(t) == 101
        np.testing.assert_array_equal(t, 0.1 * np.arange(101))  # t0 + i·h (STYLE §3.3)

    def test_rounding_is_not_a_step(self, gate) -> None:
        # 0,3 / 0,1 = 2,9999999999999996 v plovoucí čárce: tři celé kroky, ne čtyři.
        # Poslední čas 3·0,1 se od 0,3 liší o zaokrouhlení (jednotky 1e-17): atol 1e-15.
        t = gate.time_grid((0.0, 0.3), 0.1)
        assert len(t) == 4
        assert t[-1] == pytest.approx(0.3, abs=1e-15)

    def test_not_a_multiple(self, gate) -> None:
        # Časy i·0,3 se od desetinných hodnot liší o zaokrouhlení: atol 1e-15.
        np.testing.assert_allclose(gate.time_grid((0.0, 1.0), 0.3), [0.0, 0.3, 0.6, 0.9, 1.0],
                                   rtol=0, atol=1e-15)

    def test_step_longer_than_interval(self, gate) -> None:
        np.testing.assert_array_equal(gate.time_grid((2.0, 3.0), 5.0), [2.0, 3.0])

    @pytest.mark.parametrize("t_span, h", [((0.0, 1.0), 0.0), ((0.0, 1.0), -0.1),
                                           ((1.0, 1.0), 0.1), ((0.0, math.inf), 0.1),
                                           ((0.0, 1.0), math.nan)])
    def test_invalid(self, gate, t_span, h) -> None:
        with pytest.raises(ValueError):
            gate.time_grid(t_span, h)

    @pytest.mark.parametrize("t_span, h", [((0.0, 10.0), 0.1), ((0.0, 10.0), 3.0),
                                           ((0.0, 0.3), 0.1), ((1.5, 7.0), 0.7),
                                           ((0.0, 3650.0), 0.1), ((0.0, 1.0), 2.0)])
    def test_same_grid_as_dummy_integrator(self, gate, t_span, h) -> None:
        # DummyIntegrator (tests/conftest.py) má vlastní kopii algoritmu mřížky.
        np.testing.assert_array_equal(gate.time_grid(t_span, h), reference_grid(t_span, h))


class TestFixedStepIntegrator:
    def test_step_sizes(self, gate, monkeypatch) -> None:
        # Smyčka předá metodě kroky přesně h a jen poslední krok zkrácený
        # (0,1 = 1 − 3·0,3 až na zaokrouhlení: atol 1e-15).
        calls: list[tuple[float, float]] = []

        def fake_step(f, t, y, h):
            calls.append((t, h))
            return y

        monkeypatch.setitem(gate.STEPS, "euler", fake_step)
        t, y = gate.FixedStepIntegrator("euler").solve(growth, (0.0, 1.0), np.array([1.0]), 0.3)
        assert [h for _, h in calls[:-1]] == [0.3, 0.3, 0.3]
        assert calls[-1][1] == pytest.approx(0.1, abs=1e-15)
        assert [c[0] for c in calls] == pytest.approx([0.0, 0.3, 0.6, 0.9], abs=1e-15)
        assert y.shape == (5, 1)

    def test_full_steps_are_exactly_h(self, gate) -> None:
        t = gate.time_grid((0.0, 10.0), 0.1)
        hs = gate.step_sizes(t, 0.1)
        assert len(hs) == 100 and np.all(hs == 0.1)

    def test_unknown_method(self, gate) -> None:
        with pytest.raises(ValueError):
            gate.FixedStepIntegrator("rk45")

    def test_methods(self, gate) -> None:
        assert set(gate.STEPS) == {"euler", "rk2", "rk4"}

    def test_dummy_integrator_has_same_interface(self) -> None:
        t, y = DummyIntegrator().solve(growth, (0.0, 1.0), np.array([5.0]), 0.3)
        assert t.shape == (5,) and y.shape == (5, 1)
