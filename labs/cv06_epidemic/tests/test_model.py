# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 6
Soubor  : tests/test_model.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy úloh v epidemic/model.py: pravé strany modelů SIR, SIRS a SEIRS, rovnovážné
    stavy rovnice pro infekční skupinu (sympy), reprodukční čísla R0 a R_e(0) a sezónní
    přenos β(t). Hotové vztahy (první integrál modelu SIR, rovnovážné stavy, vlastní čísla)
    se porovnávají s referenčním řešením (tests/data/reference_cv06.npz) a s čísly
    ověřenými nezávisle (docs/wp_log/WP-3.6/verify_cv06.py).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import sympy as sp

from conftest import DummyIntegrator
from epidemic import model

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

R, A = 0.00218, 0.44           # zadání (base.yaml)
Y0 = np.array([762.0, 1.0, 0.0])


class TestSirRhs:
    @student_task
    def test_values(self) -> None:
        # r = 0,002, a = 0,5, S = 500, I = 10: r·S·I = 10, a·I = 5 (počítáno ručně).
        dy = model.sir_rhs(0.0, np.array([500.0, 10.0, 253.0]), 0.002, 0.5)
        np.testing.assert_allclose(dy, [-10.0, 5.0, 5.0], rtol=1e-12, atol=1e-12)

    @student_task
    def test_shape_and_conservation(self) -> None:
        y = np.array([700.0, 50.0, 13.0])
        dy = np.asarray(model.sir_rhs(3.0, y, R, A))
        assert dy.shape == y.shape
        assert float(np.sum(dy)) == pytest.approx(0.0, abs=1e-12)

    @student_task
    def test_against_reference(self, reference) -> None:
        # DummyIntegrator (DOP853, rtol 1e-10) se studentovou pravou stranou proti referenci
        # (DOP853, rtol 1e-13): odchylka řádu 1e-8 osob; tolerance 1e-6 osob.
        t, y = DummyIntegrator().solve(lambda t, y: model.sir_rhs(t, y, R, A), (0.0, 30.0),
                                       Y0, 0.1)
        np.testing.assert_allclose(t, reference["t_sir"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, reference["y_sir"], rtol=0, atol=1e-6)


class TestInfectionEquilibria:
    @student_task
    def test_solutions(self) -> None:
        S, I, r, a = sp.symbols("S I r a")
        found = model.infection_equilibria(S, I, r, a)
        assert isinstance(found, list) and all(isinstance(s, dict) for s in found)
        assert len(found) == 2
        assert any(set(s) == {I} and sp.simplify(s[I]) == 0 for s in found)
        assert any(set(s) == {S} and sp.simplify(s[S] - a / r) == 0 for s in found)

    @student_task
    def test_threshold_value(self) -> None:
        # Prahová hodnota a/r = 0,44/0,00218 = 201,8349 osob (zadání).
        S, I, r, a = sp.symbols("S I r a")
        found = model.infection_equilibria(S, I, r, a)
        values = [float(s[S].subs({r: R, a: A})) for s in found if S in s]
        assert values == [pytest.approx(201.83486238532, abs=1e-9)]


class TestReproductionNumbers:
    @student_task
    def test_assignment(self) -> None:
        # R0 = r·N/a = 0,00218·763/0,44 = 3,780318; R_e(0) = r·S(0)/a = 3,775364 (D79, O-a).
        basic, effective = model.reproduction_numbers(R, A, Y0)
        assert basic == pytest.approx(3.78031818181818, abs=1e-12)
        assert effective == pytest.approx(3.77536363636364, abs=1e-12)

    @student_task
    def test_all_susceptible_and_seirs(self) -> None:
        basic, effective = model.reproduction_numbers(0.002, 0.5, np.array([1000.0, 0.0, 0.0]))
        assert basic == pytest.approx(effective) == pytest.approx(4.0, abs=1e-12)
        # SEIRS (stav [S, E, I, R]): N = 763, a = 1/21: R0 = 34,93014, R_e(0) = 34,88436.
        basic, effective = model.reproduction_numbers(R, 1 / 21, [762.0, 0.0, 1.0, 0.0])
        assert basic == pytest.approx(34.930140, abs=1e-6)
        assert effective == pytest.approx(34.884360, abs=1e-6)

    @student_task
    @pytest.mark.parametrize("y0, expected", [([213.36, 1.0, 548.64], 1.0571018181818),
                                              ([190.5, 1.0, 571.5], 0.94384090909091),
                                              ([153.0, 1.0, 609.0], 0.75804545454545)])
    def test_experiments(self, y0, expected) -> None:
        # Experimenty herd_immunity_72, herd_immunity_75 a subthreshold (R(0) > 0): R_e(0)
        # klesne, R0 = 3,780318 se nezmění (N = S + I + R = 763 osob).
        basic, effective = model.reproduction_numbers(R, A, y0)
        assert effective == pytest.approx(expected, abs=1e-12)
        assert basic == pytest.approx(3.78031818181818, abs=1e-12)


class TestSirsRhs:
    @student_task
    def test_values(self) -> None:
        # r·S·I = 10, a·I = 5, b·R = 0,01·253 = 2,53 (počítáno ručně).
        dy = model.sirs_rhs(0.0, np.array([500.0, 10.0, 253.0]), 0.002, 0.5, 0.01)
        np.testing.assert_allclose(dy, [-7.47, 5.0, 2.47], rtol=0, atol=1e-12)

    @student_task
    def test_conservation(self) -> None:
        dy = np.asarray(model.sirs_rhs(0.0, np.array([300.0, 40.0, 423.0]), R, A, 1 / 90))
        assert dy.shape == (3,)
        assert float(np.sum(dy)) == pytest.approx(0.0, abs=1e-12)

    @student_task
    def test_against_reference(self, reference) -> None:
        # Deset let, výstup po 1 dni: odchylka od reference řádu 1e-7; tolerance 1e-5 osob.
        b = float(reference["b_sirs"])
        t, y = DummyIntegrator().solve(lambda t, y: model.sirs_rhs(t, y, R, A, b),
                                       (0.0, 3650.0), Y0, 1.0)
        np.testing.assert_allclose(y, reference["y_sirs"], rtol=0, atol=1e-5)


class TestSeasonalTransmission:
    @student_task
    def test_values(self) -> None:
        # Fáze π/2: β(t) = max(0; 0,00218 − 0,0028·cos(2πt/365)); v t = 0 saturace na 0,
        # v t = 182,5 maximum 0,00498, v t = 91,25 hodnota bias.
        args = (0.0028, 0.00218, 365.0, math.pi / 2)
        assert float(model.seasonal_transmission(0.0, *args)) == 0.0
        assert float(model.seasonal_transmission(182.5, *args)) == pytest.approx(0.00498,
                                                                                abs=1e-15)
        assert float(model.seasonal_transmission(91.25, *args)) == pytest.approx(0.00218,
                                                                                abs=1e-15)

    @student_task
    def test_array_periodic_nonnegative(self) -> None:
        args = (0.0028, 0.00218, 365.0, math.pi / 2)
        t = np.linspace(0.0, 365.0, 3651)
        beta = np.asarray(model.seasonal_transmission(t, *args))
        assert beta.shape == t.shape
        assert beta.min() == 0.0 and beta.max() == pytest.approx(0.00498, abs=1e-12)
        np.testing.assert_allclose(model.seasonal_transmission(t + 365.0, *args), beta,
                                   rtol=0, atol=1e-15)

    @student_task
    def test_zero_days(self) -> None:
        # Saturace: β = 0, je-li cos(2πt/T) ≥ bias/amplitude, tj. 365·arccos(0,7786)/π
        # = 78,82 dne v roce (D79, O-d). Vzorkováno po 0,001 dne; tolerance 0,01 dne.
        t = np.arange(0.0, 365.0, 0.001)
        beta = np.asarray(model.seasonal_transmission(t, 0.0028, 0.00218, 365.0, math.pi / 2))
        assert np.count_nonzero(beta == 0) * 0.001 == pytest.approx(78.8198, abs=0.01)

    @student_task
    def test_other_parameters(self) -> None:
        # Amplituda menší než posun: saturace se neuplatní, β(t) = bias − A·sin(2πt/T + φ).
        t = np.array([0.0, 2.5, 5.0, 7.5])
        beta = model.seasonal_transmission(t, 0.001, 0.002, 10.0, 0.0)
        np.testing.assert_allclose(beta, [0.002, 0.001, 0.002, 0.003], rtol=0, atol=1e-15)


class TestSeirsRhs:
    @student_task
    def test_values(self) -> None:
        # r·S·I = 10, g·E = 5, a·I = 5, b·R = 2,33 (počítáno ručně).
        dy = model.seirs_rhs(0.0, np.array([500.0, 20.0, 10.0, 233.0]), 0.002, 0.25, 0.5, 0.01)
        np.testing.assert_allclose(dy, [-7.67, 5.0, 0.0, 2.67], rtol=0, atol=1e-12)

    @student_task
    def test_exposed_do_not_infect(self) -> None:
        # Bez nakažených (I = 0) se nikdo nenakazí, i když je E > 0.
        dy = np.asarray(model.seirs_rhs(0.0, np.array([500.0, 50.0, 0.0, 213.0]), 0.002, 0.25,
                                        0.5, 0.0))
        np.testing.assert_allclose(dy, [0.0, -12.5, 12.5, 0.0], rtol=0, atol=1e-12)
        assert float(np.sum(dy)) == pytest.approx(0.0, abs=1e-12)

    @student_task
    def test_against_reference(self, reference) -> None:
        g, a, b = (float(reference[k]) for k in ("g_seirs", "a_seirs", "b_seirs"))
        t, y = DummyIntegrator().solve(lambda t, y: model.seirs_rhs(t, y, R, g, a, b),
                                       (0.0, 365.0), reference["y0_seirs"], 0.1)
        np.testing.assert_allclose(y, reference["y_seirs"], rtol=0, atol=1e-5)


class TestFirstIntegral:
    """Hotové vztahy z prvního integrálu modelu SIR (nejsou úkolem)."""

    def test_phase_curve_on_reference(self, reference) -> None:
        # Na referenční trajektorii platí I = I(S) (první integrál); odchylka 3e-11 osob.
        y = reference["y_sir"]
        np.testing.assert_allclose(model.sir_phase_curve(y[:, 0], R, A, Y0), y[:, 1], rtol=0,
                                   atol=1e-8)

    def test_peak(self, reference) -> None:
        # I_max = 293,0282 osob při S = a/r = 201,8349 (verify_cv06.py); maximum reference
        # na mřížce 0,1 dne je nejvýš o 0,1 osoby menší (vzorkování).
        s_peak, i_peak = model.sir_peak(R, A, Y0)
        assert s_peak == pytest.approx(201.834862385, abs=1e-8)
        assert i_peak == pytest.approx(293.02818787, abs=1e-7)
        assert 0 <= i_peak - reference["y_sir"][:, 1].max() < 0.1
        assert model.sir_peak(R, A, np.array([150.0, 1.0, 612.0])) == (150.0, 1.0)

    def test_final_size(self, reference) -> None:
        # S∞ = 19,112068 osob (verify_cv06.py; přesné řešení do 300 dní se liší o méně než
        # 1e-6). Reference v t = 30 dne (I = 0,0445 osoby) leží nad S∞ o 0,0047 osoby.
        s_inf = model.sir_final_size(R, A, Y0)
        assert s_inf == pytest.approx(19.1120683275, abs=1e-9)
        assert reference["y_sir"][-1, 0] - s_inf == pytest.approx(0.00465, abs=1e-4)
        assert model.sir_final_size(R, A, np.array([500.0, 0.0, 263.0])) == 500.0
        # Pod prahem (S(0) = 153 < a/r) proběhne jen malá ztráta: S∞ = 149,9909 osob.
        assert model.sir_final_size(R, A, np.array([153.0, 1.0, 609.0])) == pytest.approx(
            149.990916, abs=1e-5)


class TestEquilibria:
    def test_sirs(self, reference) -> None:
        # S* = 201,8349, I* = 13,8218, R* = 547,3433 (D79, O-j); reference v t = 3650 dní
        # se liší o 4e-12 osob.
        eq = model.sirs_equilibrium(R, A, float(reference["b_sirs"]), 763.0)
        np.testing.assert_allclose(eq, [201.8348624, 13.8218014, 547.3433362], rtol=0,
                                   atol=1e-6)
        np.testing.assert_allclose(eq, reference["y_sirs"][-1], rtol=0, atol=1e-8)

    def test_seirs(self, reference) -> None:
        # Reference v t = 365 dní se od rovnováhy liší o 6,8e-7 osob (doznívající kmity).
        g, a, b = (float(reference[k]) for k in ("g_seirs", "a_seirs", "b_seirs"))
        eq = model.seirs_equilibrium(R, g, a, b, 763.0)
        assert float(np.sum(eq)) == pytest.approx(763.0, abs=1e-10)
        np.testing.assert_allclose(eq, reference["y_seirs"][-1], rtol=0, atol=5e-6)

    def test_eigenvalues(self) -> None:
        # λ = −0,020621 ± 0,114749i den⁻¹, perioda 2π/|Im λ| = 54,76 dne (verify_cv06.py).
        lam = np.sort_complex(model.sirs_eigenvalues(R, A, 1 / 90, 763.0))
        np.testing.assert_allclose(lam, [-0.02062132 - 0.11474941j,
                                         -0.02062132 + 0.11474941j], rtol=0, atol=1e-8)
        assert 2 * math.pi / lam[1].imag == pytest.approx(54.7557, abs=1e-3)
