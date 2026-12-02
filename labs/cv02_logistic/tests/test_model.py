# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
Soubor  : tests/test_model.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy úloh cvičení 2: pravá strana logistického modelu, proměnná kapacita K(t),
    analytické a symbolické řešení, rovnovážné stavy a stabilita, simulace a referenční
    řešení. Výsledky se porovnávají s uloženými čísly z běhu původních skriptů MATLAB
    v Octave (tests/data/octave_cv02_*.npz), s přesným řešením modelu s K(t)
    (tests/data/reference_cv02_variable_capacity.npz) a s hodnotami zadání. Simulace
    používá DummyIntegrator, testy proto nezávisí na stavu souboru integrators.py
    (continuity gate).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from logistic.config import CapacityConfig, ModelConfig, ReferenceConfig
from logistic.model import (SYM_K, SYM_P, SYM_P0, SYM_R, SYM_T, analytical_solution,
                            capacity, classify_stability, equilibria, logistic_rhs,
                            symbolic_solution, symbolic_to_function)
from logistic.solver import make_rhs, simulate, simulate_reference

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

MODEL = ModelConfig(P0=0.1, r=1.0, K=1.0)                          # zadání s. 18, MATLAB
CAPACITY = CapacityConfig(amplitude=0.5, frequency=0.5, bias=1.0)  # zadání s. 18 g
PRECISE = ReferenceConfig(method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.0)


# Analytické řešení K/((K/P0 − 1)·e^(−r·t) + 1) pro r ≠ 1 a K ≠ 1 (varianty r a K z modelu
# v Simulinku, experiment_rate_* a experiment_capacity_*), vyčíslené ze vzorce s 30 platnými
# číslicemi (mpmath, docs/wp_log/WP-3.2/verify_cv02.py, kontrola také v Octave). Body s r ≠ K
# odhalí záměnu r a K; poslední bod má P0 > K (populace klesá ke kapacitě).
OTHER_PARAMETERS = [  # (P0, r, K, t, P(t))
    (0.1, 2.0, 2.0, 1.0, 0.56000912433014783),
    (0.3, 5.0, 5.0, 0.5, 2.1872282119574054),
    (0.1, 2.0, 5.0, 1.0, 0.65518529747749889),
    (0.1, 2.0, 5.0, 3.0, 4.4584783207350527),
    (0.3, 5.0, 2.0, 0.5, 1.3650495073726521),
    (3.0, 0.5, 2.0, 2.0, 2.2795308443889587),
]


def on_grid(ref_t: np.ndarray, ref_y: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Vrátí hodnoty reference (mřížka 0,01 roku) v časech t, které jsou násobky 0,01
    (výběr bodu, bez interpolace)."""
    idx = np.rint(np.asarray(t) / 0.01).astype(int)
    np.testing.assert_allclose(ref_t[idx], t, rtol=0, atol=1e-9)
    return ref_y[idx]


class TestLogisticRhs:
    @student_task
    def test_value(self) -> None:
        # P = 0,1, r = 1, K = 1: dP/dt = 0,09 (Euler s Δt = 0,1 dává P1 = 0,109, Octave).
        # Dvě až tři operace v plovoucí čárce: atol 1e-12.
        np.testing.assert_allclose(logistic_rhs(0.0, np.array([0.1]), 1.0, 1.0), [0.09],
                                   rtol=0, atol=1e-12)

    @student_task
    def test_other_parameters(self) -> None:
        # P = 3, r = 0,5, K = 2: 0,5·3·(1 − 1,5) = −0,75 (nad kapacitou populace klesá).
        np.testing.assert_allclose(logistic_rhs(1.0, np.array([3.0]), 0.5, 2.0), [-0.75],
                                   rtol=0, atol=1e-12)

    @student_task
    def test_equilibria(self) -> None:
        # Rovnovážné stavy P = 0 a P = K (s. 13): derivace je přesně nulová.
        np.testing.assert_array_equal(logistic_rhs(0.0, np.array([0.0]), 1.0, 1.0), [0.0])
        np.testing.assert_array_equal(logistic_rhs(2.0, np.array([4.0]), 3.0, 4.0), [0.0])

    @student_task
    def test_shape(self) -> None:
        assert logistic_rhs(0.0, np.array([0.5]), 1.0, 1.0).shape == (1,)


class TestCapacity:
    @student_task
    def test_values(self) -> None:
        # K(t) = 0,5·sin(π·t) + 1: K(0) = 1, K(0,5) = 1,5 (maximum), K(1,5) = 0,5 (minimum),
        # K(1) = 1 až na zaokrouhlení sin(π) ≈ 1,2e-16; atol 1e-12.
        k = capacity(np.array([0.0, 0.5, 1.0, 1.5]), 0.5, 0.5, 1.0)
        np.testing.assert_allclose(k, [1.0, 1.5, 1.0, 0.5], rtol=0, atol=1e-12)

    @student_task
    def test_scalar_and_parameters(self) -> None:
        # Číslo na vstupu; amplituda 2, frekvence 0,25, střední hodnota 3: K(1) = 2·sin(π/2) + 3.
        assert float(capacity(1.0, 2.0, 0.25, 3.0)) == pytest.approx(5.0, abs=1e-12)

    @student_task
    def test_matches_octave(self, octave_logisticky) -> None:
        # K2 = 0,5·sin(2π·0,5·t_disk) + 1 z mbe_cv02_logisticky_2026.m (101 bodů); rozdíl
        # jen zaokrouhlovací (funkce sin), atol 1e-12.
        r = octave_logisticky
        np.testing.assert_allclose(capacity(r["t_disk"], 0.5, 0.5, 1.0), r["K2"],
                                   rtol=0, atol=1e-12)


class TestAnalyticalSolution:
    @student_task
    def test_initial_and_limit(self) -> None:
        # P(0) = P0 = 0,1; pro t → ∞ se populace blíží K = 1 (v t = 100 let na 1e-12).
        p = analytical_solution(np.array([0.0, 100.0]), 0.1, 1.0, 1.0)
        np.testing.assert_allclose(p, [0.1, 1.0], rtol=0, atol=1e-12)

    @student_task
    @pytest.mark.parametrize("fixture", ["octave_srovnani", "octave_logisticky"])
    def test_matches_octave(self, request, fixture) -> None:
        # P_ana z obou skriptů MATLAB (Octave), 1001 bodů; rozdíl jen zaokrouhlovací
        # (funkce exp, pořadí operací), tolerance 1e-12 relativně.
        r = request.getfixturevalue(fixture)
        p = analytical_solution(r["t_ana"], float(r["P0"]), float(r["r"]), float(r["K"]))
        np.testing.assert_allclose(p, r["P_ana"], rtol=1e-12, atol=0)

    @student_task
    @pytest.mark.parametrize("P0, r, K, t, expected", OTHER_PARAMETERS)
    def test_other_parameters(self, P0, r, K, t, expected) -> None:
        # r ≠ 1, K ≠ 1 a r ≠ K: odhalí řešení, které r nebo K zaměňuje za 1 nebo navzájem
        # (s výchozími hodnotami r = K = 1 to nejde). Rozdíl jen zaokrouhlovací:
        # tolerance 1e-12 relativně.
        p = analytical_solution(np.array([t]), P0, r, K)
        np.testing.assert_allclose(p, [expected], rtol=1e-12, atol=0)

    @student_task
    def test_above_capacity(self) -> None:
        # P0 = 1,6 > K = 1 (počáteční podmínka v Simulinku): populace klesá ke K.
        # Hodnota v t = 2 roky: 1/((1/1,6 − 1)·e^(−2) + 1) = 1,053464 (verify_cv02.py); atol 1e-6.
        p = analytical_solution(np.linspace(0.0, 10.0, 101), 1.6, 1.0, 1.0)
        assert np.all(np.diff(p) < 0) and np.all(p > 1.0)
        assert p[20] == pytest.approx(1.053464, abs=1e-6)


class TestSymbolicSolution:
    @student_task
    def test_symbols_and_initial_condition(self) -> None:
        # Výraz závisí na symbolech modulu a v čase 0 dává počáteční podmínku (symbolicky).
        expr = symbolic_solution()
        assert expr.free_symbols == {SYM_T, SYM_R, SYM_K, SYM_P0}
        assert sp.simplify(expr.subs(SYM_T, 0) - SYM_P0) == 0

    @student_task
    def test_matches_octave(self, octave_srovnani) -> None:
        # Vyčíslení upraveného výrazu (simplify, obdoba matlabFunction) proti P_ana
        # z Octave: tolerance 1e-12 relativně.
        r = octave_srovnani
        f = symbolic_to_function(sp.simplify(symbolic_solution()))
        p = f(r["t_ana"], float(r["P0"]), float(r["r"]), float(r["K"]))
        np.testing.assert_allclose(p, r["P_ana"], rtol=1e-12, atol=0)

    @student_task
    @pytest.mark.parametrize("P0, r, K, t, expected", OTHER_PARAMETERS)
    def test_other_parameters(self, P0, r, K, t, expected) -> None:
        # Jako u analytického řešení: r ≠ 1, K ≠ 1, r ≠ K, tolerance 1e-12 relativně.
        f = symbolic_to_function(sp.simplify(symbolic_solution()))
        np.testing.assert_allclose(f(np.array([t]), P0, r, K), [expected], rtol=1e-12, atol=0)


class TestEquilibria:
    @student_task
    def test_logistic(self) -> None:
        # Prezentace s. 13 a 15: P* = 0 (S = r) a P* = K (S = −r).
        result = equilibria(SYM_R * SYM_P * (1 - SYM_P / SYM_K))
        got = {sp.simplify(p): sp.simplify(s) for p, s in result}
        assert got == {0: SYM_R, SYM_K: -SYM_R}

    @student_task
    def test_malthus(self) -> None:
        # Prezentace s. 9: jediný rovnovážný stav P* = 0, S = r.
        result = equilibria(SYM_R * SYM_P)
        assert [(sp.simplify(p), sp.simplify(s)) for p, s in result] == [(0, SYM_R)]

    @student_task
    def test_other_model(self) -> None:
        # Model, který ve cvičení není: dP/dt = P·(2 − P)·(P − 1) má stavy 0, 1, 2;
        # derivace pravé strany v nich je −2, 1, −2 (stabilní, nestabilní, stabilní).
        result = equilibria(SYM_P * (2 - SYM_P) * (SYM_P - 1))
        got = {int(p): int(s) for p, s in result}
        assert got == {0: -2, 1: 1, 2: -2}

    def test_classify(self) -> None:
        # Tabulka s. 14: znaménko + nestabilní, − stabilní, 0 na mezi stability.
        assert classify_stability(1.0) == "nestabilní"
        assert classify_stability(-0.5) == "stabilní"
        assert classify_stability(0.0) == "na mezi stability"


class TestSimulation:
    @student_task
    def test_constant_capacity(self, dummy_integrator, octave_srovnani) -> None:
        # DummyIntegrator (DOP853, rtol 1e-10, atol 1e-12) proti analytickému řešení
        # z Octave: odchylka řádově 1e-10 při P ≤ 1; tolerance 1e-8.
        r = octave_srovnani
        t, p = simulate(dummy_integrator, make_rhs(MODEL), MODEL.P0, 10.0, 0.2)
        assert len(t) == 51
        np.testing.assert_allclose(p, on_grid(r["t_ana"], r["P_ana"], t), rtol=0, atol=1e-8)

    @student_task
    def test_end_not_multiple_of_step(self, dummy_integrator, octave_srovnani) -> None:
        # D37: krok 3 roky, konec 10 let; výsledek je k dispozici i v čase 10 let.
        # Časy i·3 se od celých čísel liší o zaokrouhlení (atol 1e-12); hodnoty jako výše.
        r = octave_srovnani
        t, p = simulate(dummy_integrator, make_rhs(MODEL), MODEL.P0, 10.0, 3.0)
        np.testing.assert_allclose(t, [0.0, 3.0, 6.0, 9.0, 10.0], rtol=0, atol=1e-12)
        np.testing.assert_allclose(p, on_grid(r["t_ana"], r["P_ana"], t), rtol=0, atol=1e-8)

    @student_task
    def test_variable_capacity(self, dummy_integrator, variable_reference) -> None:
        # K(t) se vyhodnocuje v čase volání pravé strany (spojitý model, D37).
        # DummyIntegrator (rtol 1e-10) proti přesnému řešení (rtol 1e-13): tolerance 1e-8.
        ref = variable_reference
        t, p = simulate(dummy_integrator, make_rhs(MODEL, CAPACITY), MODEL.P0, 10.0, 0.1)
        assert len(t) == 101
        np.testing.assert_allclose(p, on_grid(ref["t"], ref["P"], t), rtol=0, atol=1e-8)


class TestReference:
    @student_task
    def test_solve_ivp_high_accuracy(self, octave_srovnani) -> None:
        # solve_ivp (DOP853, rtol 1e-10, atol 1e-12) proti P_ana z Octave; tolerance
        # 1e-8 relativně odpovídá rtol 1e-10 s rezervou na kumulaci chyby.
        r = octave_srovnani
        t = r["t_disk"]
        t_out, p = simulate_reference(make_rhs(MODEL), MODEL.P0, t, PRECISE)
        np.testing.assert_array_equal(t_out, t)
        np.testing.assert_allclose(p, on_grid(r["t_ana"], r["P_ana"], t), rtol=1e-8, atol=0)

    @student_task
    def test_default_tolerance_like_ode45(self, octave_srovnani) -> None:
        # Výchozí tolerance ode45 (rtol 1e-3, atol 1e-6), výstup 4 body na krok řešiče.
        # Max. odchylka od analytického řešení ve výstupních bodech: solve_ivp 3,3e-4
        # (37 bodů), ode45 v Octave 4,0e-5 (61 bodů); analytické řešení v bodech řešiče
        # lineárně interpolované z P_ana (krok 0,01, chyba interpolace ≤ 3e-6).
        # Tolerance 2e-3.
        r = octave_srovnani
        ref = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.0)
        t, p = simulate_reference(make_rhs(MODEL), MODEL.P0, None, ref, t_end=10.0)
        assert t[0] == 0.0 and t[-1] == 10.0
        np.testing.assert_allclose(p, np.interp(t, r["t_ana"], r["P_ana"]), rtol=0, atol=2e-3)
        np.testing.assert_allclose(r["y_ode45"], np.interp(r["t_ode45"], r["t_ana"], r["P_ana"]),
                                   rtol=0, atol=2e-3)

    @student_task
    def test_max_step_like_simulink(self, variable_reference) -> None:
        # Proměnná kapacita: s tolerancí ode45 a bez omezení kroku se solve_ivp od přesného
        # řešení liší až o 5,4e-2; s MaxStep 0,01 jako Simulink řádově o 1e-11
        # (verify_cv02.py: 6,8e-12). Tolerance 1e-6.
        ref = variable_reference
        cfg = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.01)
        t, p = simulate_reference(make_rhs(MODEL, CAPACITY), MODEL.P0, ref["t"], cfg)
        np.testing.assert_allclose(p, ref["P"], rtol=0, atol=1e-6)


class TestDummyIntegrator:
    def test_matches_lecture3_example(self, dummy_integrator) -> None:
        # Přednáška 3, s. 23: x' = 0,1·x, x(0) = 5, t = 15 → analytické řešení 22,4084
        # (4 desetinná místa, tolerance 5e-5); DummyIntegrator má rtol 1e-10.
        t, y = dummy_integrator.solve(lambda t, x: 0.1 * x, (0.0, 15.0), np.array([5.0]), 1.0)
        assert t[-1] == 15.0
        assert y[-1, 0] == pytest.approx(22.4084, abs=5e-5)
