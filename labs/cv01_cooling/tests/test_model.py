# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 1
Soubor  : tests/test_model.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy úloh cvičení 1: pravá strana modelu, analytické a symbolické řešení,
    simulace a referenční řešení. Výsledky se porovnávají s uloženými čísly z běhu
    původního skriptu MATLAB v Octave (tests/data/octave_cv01_symb_euler.npz) a s hodnotami
    zadání. Simulace používá DummyIntegrator, testy proto nezávisí na stavu souboru
    integrators.py (continuity gate).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from cooling.config import ModelConfig, ReferenceConfig
from cooling.model import (K, T, TAU0, TAU_P, analytical_solution, cooling_rhs,
                           symbolic_solution, symbolic_to_function)
from cooling.solver import simulate, simulate_reference

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

MODEL = ModelConfig(tau0=100.0, tau_p=20.0, k=0.5)  # prezentace cvičení 1, s. 9


def octave_at(octave_ref: dict[str, np.ndarray], t: np.ndarray) -> np.ndarray:
    """Vrátí analytické řešení z Octave (T_ana na mřížce 0,01 h) v časech t, které jsou
    násobky 0,01 h (výběr bodu, bez interpolace)."""
    idx = np.rint(np.asarray(t) / 0.01).astype(int)
    np.testing.assert_allclose(octave_ref["t_ana"][idx], t, rtol=0, atol=1e-9)
    return octave_ref["T_ana"][idx]


class TestCoolingRhs:
    @student_task
    def test_value(self) -> None:
        # Hodnota v čase 0 pro τ(0) = 100 °C, k = 0,5 h^-1, τp = 20 °C: −40 °C/h (Euler
        # s Δt = 1 h dává τ1 = 60 °C, s. 13). Jedna operace v plovoucí čárce: atol 1e-12.
        np.testing.assert_allclose(cooling_rhs(0.0, np.array([100.0]), 0.5, 20.0), [-40.0],
                                   rtol=0, atol=1e-12)

    @student_task
    def test_equilibrium(self) -> None:
        # V rovnovážném stavu τ = τp je derivace přesně nulová.
        np.testing.assert_array_equal(cooling_rhs(3.0, np.array([20.0]), 0.5, 20.0), [0.0])

    @student_task
    def test_shape(self) -> None:
        assert cooling_rhs(0.0, np.array([50.0]), 0.5, 20.0).shape == (1,)


class TestAnalyticalSolution:
    @student_task
    def test_initial_and_limit(self) -> None:
        # τ(0) = 100 °C; pro t → ∞ se teplota blíží τp = 20 °C (v t = 200 h na 1e-12).
        tau = analytical_solution(np.array([0.0, 200.0]), 100.0, 20.0, 0.5)
        np.testing.assert_allclose(tau, [100.0, 20.0], rtol=0, atol=1e-12)

    @student_task
    def test_matches_octave(self, octave_ref) -> None:
        # T_ana z mbe_cv01_symb_euler_2026.m (Octave), 1001 bodů; rozdíl jen zaokrouhlovací
        # (funkce exp), tolerance 1e-12 relativně.
        r = octave_ref
        tau = analytical_solution(r["t_ana"], float(r["T0"]), float(r["Tp"]), float(r["k"]))
        np.testing.assert_allclose(tau, r["T_ana"], rtol=1e-12, atol=0)


class TestSymbolicSolution:
    @student_task
    def test_symbols_and_initial_condition(self) -> None:
        # Výraz závisí na symbolech modulu a v čase 0 dává počáteční podmínku (symbolicky).
        expr = symbolic_solution()
        assert expr.free_symbols == {T, K, TAU0, TAU_P}
        assert sp.simplify(expr.subs(T, 0) - TAU0) == 0

    @student_task
    def test_matches_octave(self, octave_ref) -> None:
        # Vyčíslení (obdoba matlabFunction) proti T_ana z Octave: tolerance 1e-12 relativně.
        r = octave_ref
        f = symbolic_to_function(symbolic_solution())
        tau = f(r["t_ana"], float(r["T0"]), float(r["Tp"]), float(r["k"]))
        np.testing.assert_allclose(tau, r["T_ana"], rtol=1e-12, atol=0)


class TestSimulation:
    @student_task
    def test_matches_octave_analytical(self, dummy_integrator, octave_ref) -> None:
        # DummyIntegrator (DOP853, rtol 1e-10, atol 1e-12): odchylka od přesného řešení
        # je řádově 1e-9 °C při τ ≤ 100 °C; tolerance 1e-7 °C.
        t, tau = simulate(dummy_integrator, MODEL, 10.0, 0.1)
        assert len(t) == 101
        np.testing.assert_allclose(tau, octave_at(octave_ref, t), rtol=0, atol=1e-7)

    @student_task
    def test_end_not_multiple_of_step(self, dummy_integrator, octave_ref) -> None:
        # D37: krok 3 h, konec 10 h; výsledek je k dispozici i v čase 10 h. Časy i·3 se od
        # celých čísel liší o zaokrouhlení (atol 1e-12); tolerance hodnot jako výše.
        t, tau = simulate(dummy_integrator, MODEL, 10.0, 3.0)
        np.testing.assert_allclose(t, [0.0, 3.0, 6.0, 9.0, 10.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(tau, octave_at(octave_ref, t), rtol=0, atol=1e-7)


class TestHeating:
    """τ(0) < τp: mimo předpoklad zadání (s. 9), výpočet ale musí fungovat (ohřev)."""

    @student_task
    def test_rhs_sign(self) -> None:
        # Těleso chladnější než okolí (τ = 10 °C, τp = 20 °C): derivace je kladná, 5 °C/h;
        # jedna operace v plovoucí čárce, atol 1e-12.
        np.testing.assert_allclose(cooling_rhs(0.0, np.array([10.0]), 0.5, 20.0), [5.0],
                                   rtol=0, atol=1e-12)

    @student_task
    def test_temperature_rises_to_ambient(self, dummy_integrator) -> None:
        # τ(0) = 10 °C, τp = 20 °C, k = 0,5 h^-1: τ roste monotónně k τp a nepřekročí ji.
        # Hodnota v t = 10 h je 19,932621 °C (analytické řešení na 6 míst, ověřeno
        # verify_cv01.py); DummyIntegrator má chybu řádově 1e-9 °C, tolerance 1e-6 °C.
        model = ModelConfig(tau0=10.0, tau_p=20.0, k=0.5)
        t, tau = simulate(dummy_integrator, model, 10.0, 0.1)
        assert tau[0] == 10.0
        assert np.all(np.diff(tau) > 0) and np.all(tau < 20.0)
        assert tau[-1] == pytest.approx(19.932621, abs=1e-6)


class TestReference:
    @student_task
    def test_solve_ivp_high_accuracy(self, octave_ref) -> None:
        # solve_ivp (DOP853, rtol 1e-10, atol 1e-12) proti T_ana z Octave; tolerance
        # 1e-8 relativně odpovídá rtol 1e-10 s rezervou na kumulaci chyby.
        t = 0.1 * np.arange(101)
        ref = ReferenceConfig(method="DOP853", rtol=1e-10, atol=1e-12)
        t_out, tau = simulate_reference(MODEL, t, ref)
        np.testing.assert_array_equal(t_out, t)
        np.testing.assert_allclose(tau, octave_at(octave_ref, t), rtol=1e-8, atol=0)

    @student_task
    def test_default_tolerance_like_ode45(self, octave_ref) -> None:
        # Výchozí tolerance ode45 (rtol 1e-3, atol 1e-6), výstup 4 body na krok řešiče.
        # Max. odchylka od analytického řešení ve výstupních bodech: solve_ivp 2,0e-2 °C
        # (29 bodů), ode45 v Octave 3,7e-4 °C (61 bodů). Analytické řešení se v bodech
        # řešiče lineárně interpoluje z T_ana (krok 0,01 h, chyba interpolace ≤ 2,5e-4 °C).
        # Tolerance 0,1 °C.
        r = octave_ref
        ref = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6)
        t, tau = simulate_reference(MODEL, None, ref, t_end=10.0)
        assert t[0] == 0.0 and t[-1] == 10.0
        np.testing.assert_allclose(tau, np.interp(t, r["t_ana"], r["T_ana"]), rtol=0, atol=0.1)
        np.testing.assert_allclose(r["y_ode45"], np.interp(r["t_ode45"], r["t_ana"], r["T_ana"]),
                                   rtol=0, atol=0.1)


class TestDummyIntegrator:
    def test_matches_lecture3_example(self, dummy_integrator) -> None:
        # Přednáška 3, s. 23: x' = 0,1·x, x(0) = 5, t = 15 → analytické řešení 22,4084
        # (4 desetinná místa, tolerance 5e-5); DummyIntegrator má rtol 1e-10.
        t, y = dummy_integrator.solve(lambda t, x: 0.1 * x, (0.0, 15.0), np.array([5.0]), 1.0)
        assert t[-1] == 15.0
        assert y[-1, 0] == pytest.approx(22.4084, abs=5e-5)
