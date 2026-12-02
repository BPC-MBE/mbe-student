# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 3
Soubor  : tests/test_model.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy úloh cvičení 3 v predator_prey/model.py: pravá strana modelu dravec–kořist
    a trojdruhového modelu, rovnovážné stavy, Jacobiho matice, vlastní čísla a stabilita,
    simulace a referenční řešení. Pravé strany se porovnávají s ručně vyčíslenými hodnotami
    pro různé hodnoty parametrů (ověřené přesnou aritmetikou ve skriptu
    docs/wp_log/WP-3.3/verify_cv03.py) a s během původního skriptu MATLAB v Octave
    (tests/data/octave_cv03_dravec_korist.npz); trojdruhový model s přesným řešením
    (tests/data/reference_cv03_three_species.npz). Simulace používá DummyIntegrator, testy
    proto nezávisí na stavu souboru integrators.py (continuity gate).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp

from predator_prey.config import ModelConfig, ReferenceConfig, ThreeSpeciesConfig
from predator_prey.config import VariantAConfig, VariantBConfig
from predator_prey.model import (SYM_P, SYM_Q, SYM_T, SYM_a, SYM_b, SYM_r, SYM_s,
                                 classify_stability, eigenvalues, equilibria, jacobian,
                                 lotka_volterra_rhs, lotka_volterra_symbolic,
                                 three_species_rhs, three_species_symbolic)
from predator_prey.solver import (make_lv_rhs, make_three_species_rhs, simulate,
                                  simulate_reference, three_species_initial)

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

MODEL = ModelConfig(P0=100.0, Q0=10.0, r=0.4, a=0.03, b=0.1, s=0.1)  # zadání s. 13
THREE = ThreeSpeciesConfig(variants=["a", "b"], a=0.005, b=0.2, d=5e-4, e=0.3, s=0.1,
                           P0=100.0, Q0=10.0, t_end=500.0, method="rk4", h=0.01)
VAR_A = VariantAConfig(R=30.0, T0=1000.0)
VAR_B = VariantBConfig(c=100.0, K=1500.0, T0=1000.0)
PRECISE = ReferenceConfig(method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.0)

# Pravá strana modelu dravec–kořist vyčíslená ručně (y, r, a, b, s, [dP/dt, dQ/dt]).
# Druhý a třetí bod mají všechny parametry různé a různé od výchozích: odhalí záměnu
# r a s, a a b i vynechaný parametr.
LV_VALUES = [
    ([100.0, 10.0], 0.4, 0.03, 0.1, 0.1, [10.0, 2.0]),     # 40 − 30; 3 − 1
    ([50.0, 20.0], 0.5, 0.02, 0.3, 0.2, [5.0, 2.0]),       # 25 − 20; 6 − 4
    ([30.0, 5.0], 0.7, 0.04, 0.25, 0.15, [15.0, 0.75]),    # 21 − 6; 1,5 − 0,75
]

# Pravá strana trojdruhového modelu vyčíslená ručně
# (y, variant, a, b, d, e, s, R, c, K, [dT/dt, dP/dt, dQ/dt]).
THREE_VALUES = [
    # zadání s. 13: spásání d·T·P = 50; 30 − 50; 0,3·50 − 5; 1 − 1
    ([1000.0, 100.0, 10.0], "a", 0.005, 0.2, 5e-4, 0.3, 0.1, 30.0, 100.0, 1500.0,
     [-20.0, 10.0, 0.0]),
    # 100·(1 − 1000/1500) − 50 = −16,666…
    ([1000.0, 100.0, 10.0], "b", 0.005, 0.2, 5e-4, 0.3, 0.1, 30.0, 100.0, 1500.0,
     [100.0 / 3.0 - 50.0, 10.0, 0.0]),
    # jiné hodnoty všech parametrů: spásání 2e-4·800·50 = 8; 25 − 8; 0,4·8 − 10; 3 − 4
    ([800.0, 50.0, 20.0], "a", 0.01, 0.3, 2e-4, 0.4, 0.2, 25.0, 80.0, 1200.0,
     [17.0, -6.8, -1.0]),
    # 80·(1 − 800/1200) − 8 = 80/3 − 8
    ([800.0, 50.0, 20.0], "b", 0.01, 0.3, 2e-4, 0.4, 0.2, 25.0, 80.0, 1200.0,
     [80.0 / 3.0 - 8.0, -6.8, -1.0]),
]

# Model, který ve cvičení není (konkurence dvou druhů):
# dx/dt = x·(3 − x − 2y), dy/dt = y·(2 − x − y); rovnovážné stavy (0, 0), (0, 2), (3, 0),
# (1, 1); Jacobiho matice [[3 − 2x − 2y, −2x], [−y, 2 − x − 2y]].
X, Y = sp.symbols("x y")
COMPETITION = [X * (3 - X - 2 * Y), Y * (2 - X - Y)]


def as_set(result: list[dict], states: list[sp.Symbol]) -> set[tuple]:
    """Převede seznam rovnovážných stavů na množinu n-tic (pořadí stavů nehraje roli)."""
    return {tuple(sp.simplify(eq[s]) for s in states) for eq in result}


class TestLotkaVolterraRhs:
    @student_task
    @pytest.mark.parametrize("y, r, a, b, s, expected", LV_VALUES)
    def test_values(self, y, r, a, b, s, expected) -> None:
        # Několik operací v plovoucí čárce s čísly do 100: atol 1e-12.
        np.testing.assert_allclose(lotka_volterra_rhs(0.0, np.array(y), r, a, b, s),
                                   expected, rtol=0, atol=1e-12)

    @student_task
    def test_first_euler_step_octave(self, octave_lv) -> None:
        # První krok Eulerovy metody v Octave: [P1, Q1] = [P0, Q0] + Δt·f(P0, Q0);
        # rozdíl jen zaokrouhlovací, rtol 1e-14.
        o = octave_lv
        y0 = np.array([o["P0"], o["Q0"]])
        f = lotka_volterra_rhs(0.0, y0, float(o["r"]), float(o["a"]), float(o["b"]),
                               float(o["s"]))
        np.testing.assert_allclose(y0 + float(o["deltaT"]) * f, [o["P"][1], o["Q"][1]],
                                   rtol=1e-14, atol=0)

    @student_task
    def test_equilibrium(self) -> None:
        # V rovnovážném stavu P = s/(a·b), Q = r/a jsou derivace nulové (s. 9).
        r, a, b, s = 0.5, 0.02, 0.3, 0.2
        f = lotka_volterra_rhs(0.0, np.array([s / (a * b), r / a]), r, a, b, s)
        np.testing.assert_allclose(f, [0.0, 0.0], rtol=0, atol=1e-12)

    @student_task
    def test_shape(self) -> None:
        assert lotka_volterra_rhs(0.0, np.array([1.0, 2.0]), 0.4, 0.03, 0.1, 0.1).shape == (2,)


class TestThreeSpeciesRhs:
    @student_task
    @pytest.mark.parametrize("y, variant, a, b, d, e, s, R, c, K, expected", THREE_VALUES)
    def test_values(self, y, variant, a, b, d, e, s, R, c, K, expected) -> None:
        # Čísla do 1000, několik operací: atol 1e-10.
        f = three_species_rhs(0.0, np.array(y), variant, a, b, d, e, s, R, c, K)
        np.testing.assert_allclose(f, expected, rtol=0, atol=1e-10)

    @student_task
    def test_equilibrium_variant_a(self) -> None:
        # Rovnovážný stav varianty a) (verify_cv03.py, sympy): T = R·a·b/(d·s) = 600,
        # P = s/(a·b) = 100, Q = R·b·e/s = 18; derivace nulové.
        f = three_species_rhs(0.0, np.array([600.0, 100.0, 18.0]), "a", 0.005, 0.2, 5e-4,
                              0.3, 0.1, 30.0, 100.0, 1500.0)
        np.testing.assert_allclose(f, [0.0, 0.0, 0.0], rtol=0, atol=1e-10)

    @student_task
    def test_shape(self) -> None:
        f = three_species_rhs(0.0, np.array([1.0, 2.0, 3.0]), "b", 0.005, 0.2, 5e-4, 0.3,
                              0.1, 30.0, 100.0, 1500.0)
        assert f.shape == (3,)


class TestEquilibria:
    @student_task
    def test_lotka_volterra(self) -> None:
        # Prezentace s. 9: P = 0, Q = 0 a P = s/(a·b), Q = r/a.
        result = equilibria(lotka_volterra_symbolic(), [SYM_P, SYM_Q])
        assert as_set(result, [SYM_P, SYM_Q]) == {(0, 0), (SYM_s / (SYM_a * SYM_b),
                                                           SYM_r / SYM_a)}

    @student_task
    def test_other_model(self) -> None:
        # Model konkurence (ve cvičení není): čtyři rovnovážné stavy.
        result = equilibria(COMPETITION, [X, Y])
        assert as_set(result, [X, Y]) == {(0, 0), (0, 2), (3, 0), (1, 1)}

    @student_task
    def test_three_species_variant_a(self) -> None:
        # Jediný rovnovážný stav; po dosazení parametrů zadání T = 600, P = 100, Q = 18
        # (hodnoty spočtené ručně v verify_cv03.py). Tolerance 1e-9 (dosazení floatů).
        states = [SYM_T, SYM_P, SYM_Q]
        result = equilibria(three_species_symbolic("a"), states)
        values = {sp.Symbol(n, positive=True): v for n, v in
                  (("a", 0.005), ("b", 0.2), ("d", 5e-4), ("e", 0.3), ("s", 0.1),
                   ("R", 30.0))}
        assert len(result) == 1
        got = [float(result[0][x].subs(values)) for x in states]
        np.testing.assert_allclose(got, [600.0, 100.0, 18.0], rtol=1e-9)


class TestJacobian:
    @student_task
    def test_lotka_volterra(self) -> None:
        # Prezentace s. 15: [[r − a·Q, −a·P], [a·b·Q, a·b·P − s]].
        j = jacobian(lotka_volterra_symbolic(), [SYM_P, SYM_Q])
        expected = sp.Matrix([[SYM_r - SYM_a * SYM_Q, -SYM_a * SYM_P],
                              [SYM_a * SYM_b * SYM_Q, SYM_a * SYM_b * SYM_P - SYM_s]])
        assert sp.simplify(j - expected) == sp.zeros(2, 2)

    @student_task
    def test_other_model(self) -> None:
        # Model konkurence: řádek i = derivace i-té rovnice (odhalí transponovanou matici).
        j = jacobian(COMPETITION, [X, Y])
        expected = sp.Matrix([[3 - 2 * X - 2 * Y, -2 * X], [-Y, 2 - X - 2 * Y]])
        assert sp.simplify(j - expected) == sp.zeros(2, 2)
        assert j.subs({X: 1, Y: 1}) == sp.Matrix([[-1, -2], [-1, -1]])

    @student_task
    def test_eigenvalues_at_equilibria(self) -> None:
        # Prezentace s. 15: v (0, 0) vlastní čísla r a −s, ve stavu (s/(ab), r/a) ±i·√(r·s).
        # r = 0,4, s = 0,1: 0,4 a −0,1; ±0,2i. Tolerance 1e-12 (numpy eigvals).
        lv = lotka_volterra_symbolic()
        j = jacobian(lv, [SYM_P, SYM_Q])
        values = {SYM_r: 0.4, SYM_a: 0.03, SYM_b: 0.1, SYM_s: 0.1}
        eigs0 = np.sort_complex(eigenvalues(j.subs({SYM_P: 0, SYM_Q: 0}), values))
        np.testing.assert_allclose(eigs0, [-0.1, 0.4], rtol=0, atol=1e-12)
        eq = {SYM_P: SYM_s / (SYM_a * SYM_b), SYM_Q: SYM_r / SYM_a}
        eigs1 = np.sort_complex(eigenvalues(j.subs(eq), values))
        np.testing.assert_allclose(eigs1, [-0.2j, 0.2j], rtol=0, atol=1e-12)


class TestStability:
    def test_classify(self) -> None:
        # Přednáška 5: stabilní (Re < 0), nestabilní (některé Re > 0), neutrální (ryze
        # imaginární); nulové vlastní číslo je na mezi stability.
        assert classify_stability(np.array([-1.0, -0.5 + 2j, -0.5 - 2j])) == "stabilní"
        assert classify_stability(np.array([0.4, -0.1])) == "nestabilní"
        assert classify_stability(np.array([0.2j, -0.2j])) == "neutrální"
        assert classify_stability(np.array([1e-18 + 0.2j, -1e-18 - 0.2j])) == "neutrální"
        assert classify_stability(np.array([0.0, -1.0])) == "na mezi stability"

    def test_eigenvalues_numeric(self) -> None:
        # Diagonální matice: vlastní čísla jsou prvky na diagonále po dosazení.
        m = sp.Matrix([[SYM_r, 0], [0, -SYM_s]])
        got = np.sort(eigenvalues(m, {SYM_r: 0.4, SYM_s: 0.1}).real)
        np.testing.assert_allclose(got, [-0.1, 0.4], rtol=0, atol=1e-15)


class TestSimulation:
    @student_task
    def test_lotka_volterra_against_octave_rk4(self, dummy_integrator, octave_lv) -> None:
        # DummyIntegrator (DOP853, rtol 1e-10) proti RK4 z Octave (Δt = 0,1, t ≤ 200):
        # RK4 se od přesného řešení liší nejvýše o 8,3e-6 (verify_cv03.py); tolerance 1e-4.
        o = octave_lv
        t, y = simulate(dummy_integrator, make_lv_rhs(MODEL), [100.0, 10.0], 200.0, 0.1)
        np.testing.assert_allclose(t, o["t_disk"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(y[:, 0], o["P4"], rtol=0, atol=1e-4)
        np.testing.assert_allclose(y[:, 1], o["Q4"], rtol=0, atol=1e-4)

    @student_task
    @pytest.mark.parametrize("variant, T0", [("a", 1000), ("b", 1000), ("a", 800), ("b", 200)])
    def test_three_species(self, dummy_integrator, three_species_reference, variant,
                           T0) -> None:
        # Výchozí hodnoty zadání (T(0) = 1000) i počáteční podmínky ze Simulinku (800, 200).
        # DummyIntegrator (rtol 1e-10) proti přesnému řešení (rtol 2,3e-14) na mřížce 0,5 roku:
        # hodnoty do 1500, tolerance 1e-6 relativně.
        ref = three_species_reference
        var_a, var_b = VariantAConfig(R=30.0, T0=T0), VariantBConfig(c=100.0, K=1500.0, T0=T0)
        f = make_three_species_rhs(THREE, variant, var_a, var_b)
        y0 = three_species_initial(THREE, variant, var_a, var_b)
        t, y = simulate(dummy_integrator, f, y0, 500.0, 0.5)
        np.testing.assert_allclose(t, ref["t"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, ref[f"y_{variant}_{T0}"], rtol=1e-6, atol=1e-8)


class TestReference:
    @student_task
    def test_solve_ivp_high_accuracy(self, octave_lv) -> None:
        # solve_ivp (DOP853, rtol 1e-10) proti RK4 z Octave (chyba RK4 ≤ 8,3e-6): atol 1e-4.
        o = octave_lv
        t, y = simulate_reference(make_lv_rhs(MODEL), [100.0, 10.0], o["t_disk"], PRECISE)
        np.testing.assert_array_equal(t, o["t_disk"])
        np.testing.assert_allclose(y, np.column_stack([o["P4"], o["Q4"]]), rtol=0, atol=1e-4)

    @student_task
    def test_default_tolerance_like_ode45(self, octave_lv) -> None:
        # Výchozí tolerance ode45 (rtol 1e-3, atol 1e-6), výstup 4 body na krok řešiče:
        # stejně jako ode45 v Octave se řešení během 200 let odchýlí od přesného (fázový
        # posun). Na prvních 20 letech je odchylka od RK4 v Octave pod 1 jedincem
        # (verify_cv03.py: solve_ivp 0,24, ode45 v Octave 0,094).
        o = octave_lv
        ref = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.0)
        t, y = simulate_reference(make_lv_rhs(MODEL), [100.0, 10.0], None, ref, t_end=200.0)
        assert t[0] == 0.0 and t[-1] == 200.0
        early = t <= 20.0
        for col, key in ((0, "P4"), (1, "Q4")):
            np.testing.assert_allclose(y[early, col], np.interp(t[early], o["t_disk"], o[key]),
                                       rtol=0, atol=1.0)

    @student_task
    def test_max_step_like_simulink(self, three_species_reference) -> None:
        # Trojdruhový model, varianta a): s MaxStep 0,01 jako Simulink se solve_ivp
        # s tolerancí ode45 od přesného řešení liší o 3,7e-11, bez omezení kroku o 2,0
        # (verify_cv03.py); tolerance 1e-6.
        ref = three_species_reference
        cfg = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.01)
        f = make_three_species_rhs(THREE, "a", VAR_A, VAR_B)
        y0 = three_species_initial(THREE, "a", VAR_A, VAR_B)
        _, y = simulate_reference(f, y0, ref["t"], cfg)
        np.testing.assert_allclose(y, ref["y_a_1000"], rtol=0, atol=1e-6)


class TestDummyIntegrator:
    def test_matches_lecture3_example(self, dummy_integrator) -> None:
        # Přednáška 3, s. 23: x' = 0,1·x, x(0) = 5, t = 15 → analytické řešení 22,4084
        # (4 desetinná místa, tolerance 5e-5); DummyIntegrator má rtol 1e-10.
        t, y = dummy_integrator.solve(lambda t, x: 0.1 * x, (0.0, 15.0), np.array([5.0]), 1.0)
        assert t[-1] == 15.0
        assert y[-1, 0] == pytest.approx(22.4084, abs=5e-5)

    def test_stops_on_blow_up(self, dummy_integrator) -> None:
        # y' = y², y(0) = 1 roste nade všechny meze v t = 1: DummyIntegrator se zastaví
        # na 10 000násobku počátečního stavu (jinak by chybná pravá strana studenta, např.
        # chybné znaménko, test zablokovala; mutační test WP-3.3).
        with pytest.raises(RuntimeError, match="přesáhlo"):
            dummy_integrator.solve(lambda t, y: y ** 2, (0.0, 2.0), np.array([1.0]), 0.1)
