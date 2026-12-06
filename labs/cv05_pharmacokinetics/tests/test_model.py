# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 5
Soubor  : tests/test_model.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy úloh cvičení 5 v pharmacokinetics/model.py: pravá strana jednokompartmentového
    modelu, analytická řešení po nitrožilní injekci a při infúzi, rychlostní konstanta
    eliminace z clearance a biologický poločas, přívod při opakované infúzi, plocha pod
    křivkou po intervalech, pravá strana modelu sval → plazma, Batemanova rovnice a čas
    maxima a odhad parametrů (rozšiřující úkol). Funkce se porovnávají s ručně vyčíslenými
    hodnotami (ověřené ve skriptu docs/wp_log/WP-3.5/verify_cv05.py) a s analytickým řešením
    v přesné aritmetice (tests/data/reference_cv05.npz, mpmath). Simulace používá
    DummyIntegrator, testy proto nezávisí na stavu souboru integrators.py (continuity gate).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import numpy as np
import pytest

from pharmacokinetics.model import (auc_intervals, bateman_concentration,
                                    bolus_concentration, dosing_rate, elimination_constant,
                                    fit_parameters, half_life, im_rhs,
                                    infusion_concentration, one_compartment_rhs, peak_time)
from pharmacokinetics.solver import dosing_schedule, exact_piecewise

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

# Penicilin G, model v Simulinku: c0 = 1e6/(0,35·80·1000) m.j./ml, k12 = 3,776, ke = 0,76.
C0_PEN, K12_PEN, KE_PEN = 1e6 / (0.35 * 80 * 1000), 3.776, 0.76
# Tabulka zadání (varianta C2, D80): středy rozmezí 0,5/1/4/6/8 h.
TABLE_T = np.array([0.5, 1.0, 4.0, 6.0, 8.0])
TABLE_MID = (np.array([20, 18, 1.5, 0.2, 0.05]) + np.array([28, 24, 3, 0.6, 0.07])) / 2


class TestOneCompartmentRhs:
    @student_task
    def test_values(self) -> None:
        # dc/dt = u − ke·c = 1,5 − 0,4·2 = 0,7 (ručně).
        out = one_compartment_rhs(0.0, np.array([2.0]), 1.5, 0.4)
        assert np.shape(out) == (1,)
        np.testing.assert_allclose(out, [0.7], rtol=1e-14)

    @student_task
    def test_steady_state(self) -> None:
        # V ustáleném stavu c = u/ke je derivace nulová (zaokrouhlení double).
        np.testing.assert_allclose(one_compartment_rhs(3.0, np.array([100 / 0.615]), 100.0,
                                                       0.615), [0.0], atol=1e-12)

    @student_task
    @pytest.mark.parametrize("u, c0, key", [(0.0, 1.0, "bolus"), (1.0, 0.0, "infusion")])
    def test_simulation(self, dummy_integrator, reference, u, c0, key) -> None:
        # Simulink „Bolus“ a „Infuse“ (ke = 1): DummyIntegrator (DOP853, rtol 1e-10) proti
        # analytickému řešení v mpmath; tolerance 1e-9 mg/l (tolerance integrátoru).
        t, y = dummy_integrator.solve(lambda tt, yy: one_compartment_rhs(tt, yy, u, 1.0),
                                      (0.0, 10.0), np.array([c0]), 0.5)
        np.testing.assert_allclose(t, reference["t_basic"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(y[:, 0], reference[key], rtol=0, atol=1e-9)


class TestAnalytic:
    @student_task
    def test_bolus(self, reference) -> None:
        # c(t) = e^(−t) proti mpmath; tolerance 1e-13 (zaokrouhlení double).
        np.testing.assert_allclose(bolus_concentration(reference["t_basic"], 1.0, 1.0),
                                   reference["bolus"], rtol=1e-13, atol=0)
        # c(1) = 1/e = 0,367879 (s. 18, normované hodnoty).
        assert float(bolus_concentration(1.0, 1.0, 1.0)) == pytest.approx(0.36787944117144233,
                                                                         rel=1e-14)

    @student_task
    def test_bolus_parameters(self) -> None:
        # c0 = 3, ke = 0,5: c(2) = 3·e^(−1) = 1,1036383235143269 (ručně).
        assert float(bolus_concentration(2.0, 3.0, 0.5)) == pytest.approx(1.1036383235143269,
                                                                         rel=1e-14)

    @student_task
    def test_infusion(self, reference) -> None:
        # c(t) = 1 − e^(−t); c(1) = 0,632121; tolerance 1e-13.
        np.testing.assert_allclose(infusion_concentration(reference["t_basic"], 1.0, 1.0),
                                   reference["infusion"], rtol=1e-13, atol=1e-15)
        assert float(infusion_concentration(1.0, 1.0, 1.0)) == pytest.approx(
            0.6321205588285577, rel=1e-14)

    @student_task
    def test_infusion_parameters(self) -> None:
        # u = 100, ke = 0,615 (Meronem): u/ke·(1 − e^(−0,615·0,5)) = 43,04343617 mg/l
        # na konci první infúze (verify_cv05.py, mpmath).
        assert float(infusion_concentration(0.5, 100.0, 0.615)) == pytest.approx(
            43.04343617, rel=1e-9)


class TestElimination:
    @student_task
    def test_elimination_constant(self) -> None:
        # Meronem: CL = 205 ml/min = 12,3 l/h, Vd = 20 l: ke = 0,615 h^-1 (anotace Simulinku).
        assert elimination_constant(205.0, 20.0) == pytest.approx(0.615, rel=1e-14)
        # CL = 1000/60 ml/min = 1 l/h, Vd = 1 l: ke = 1 h^-1.
        assert elimination_constant(1000.0 / 60.0, 1.0) == pytest.approx(1.0, rel=1e-14)

    @student_task
    def test_half_life(self) -> None:
        # t½ = ln 2/ke: ke = 0,615 → 1,1270686 h; ke = 1 → 0,6931472 h (verify_cv05.py).
        # Tolerance 1e-3 připouští ln 2 ≐ 0,693 ze slidu s. 11 a z README (relativně 2,1e-4).
        assert half_life(0.615) == pytest.approx(1.1270685862763339, rel=1e-3)
        assert half_life(1.0) == pytest.approx(0.6931471805599453, rel=1e-3)


class TestDosingRate:
    @student_task
    def test_edges(self) -> None:
        # Pulse Generator: amplituda během [kτ, kτ + t_inf), jinak 0 (t_inf 0,5 h, τ 8 h).
        t = np.array([0.0, 0.25, 0.49, 0.5, 7.99, 8.0, 8.49, 8.5, 16.2, 55.9])
        expected = [100, 100, 100, 0, 0, 100, 100, 0, 100, 0]
        np.testing.assert_array_equal(np.asarray(dosing_rate(t, 100.0, 0.5, 8.0)), expected)

    @student_task
    def test_scalar(self) -> None:
        assert float(dosing_rate(24.1, 2.0, 0.5, 8.0)) == 2.0
        assert float(dosing_rate(3.0, 2.0, 0.5, 8.0)) == 0.0

    @student_task
    def test_dose_per_interval(self) -> None:
        # Integrál přívodu přes interval je u·t_inf = 100·0,5 = 50 (jedna dávka/Vd);
        # obdélníková metoda na mřížce 1e-4 h, chyba nejvýš 1e-4·100.
        t = np.arange(0.0, 8.0, 1e-4)
        assert float(np.sum(dosing_rate(t, 100.0, 0.5, 8.0)) * 1e-4) == pytest.approx(
            50.0, abs=1e-2)


class TestAucIntervals:
    @student_task
    def test_constant(self) -> None:
        # Pro c = 1 je každá AUC_k = τ; neúplný poslední interval (20 h, τ = 8 h) se vynechá.
        t = np.linspace(0.0, 20.0, 2001)
        np.testing.assert_allclose(auc_intervals(t, np.ones_like(t), 8.0), [8.0, 8.0],
                                   rtol=1e-12)

    @student_task
    def test_linear(self) -> None:
        # c = t: AUC na [0, 2] = 2, na [2, 4] = 6 (lichoběžníková metoda je přesná).
        t = np.linspace(0.0, 4.0, 41)
        np.testing.assert_allclose(auc_intervals(t, t, 2.0), [2.0, 6.0], rtol=1e-12)

    @student_task
    def test_meronem(self, reference) -> None:
        # Přesné řešení na mřížce h = 0,01 h (jako vlastní integrátor), lichoběžníková metoda:
        # odchylka od AUC v mpmath nejvýš 2,2e-6 mg·h/l (verify_cv05.py); tolerance 1e-4.
        # Součet 0–56 h = 568,4058 (Display v Simulinku), interval v ustáleném stavu 81,3008.
        vd, ke, u = reference["meronem_params"]
        edges, rates = dosing_schedule(56.0, 0.5, 8.0, u)
        t = np.linspace(0.0, 56.0, 5601)
        c = exact_piecewise(t, edges, rates, 0.0, ke)
        areas = auc_intervals(t, c, 8.0)
        np.testing.assert_allclose(areas, reference["auc_meronem"], rtol=0, atol=1e-4)
        assert float(np.sum(areas)) == pytest.approx(568.4058, abs=1e-3)


class TestImRhs:
    @student_task
    def test_values(self) -> None:
        # dc_sv/dt = −3·10 = −30, dc_pl/dt = 30 − 0,5·2 = 29 (ručně).
        out = im_rhs(0.0, np.array([10.0, 2.0]), 3.0, 0.5)
        assert np.shape(out) == (2,)
        np.testing.assert_allclose(out, [-30.0, 29.0], rtol=1e-14)

    @student_task
    def test_simulation(self, dummy_integrator, reference) -> None:
        # Hodnoty Simulinku (k12 = 3,776, ke = 0,76) proti Batemanově rovnici v mpmath;
        # tolerance 1e-8 m.j./ml (DOP853, rtol 1e-10).
        t, y = dummy_integrator.solve(lambda tt, yy: im_rhs(tt, yy, K12_PEN, KE_PEN),
                                      (0.0, 8.0), np.array([C0_PEN, 0.0]), 0.1)
        np.testing.assert_allclose(y[:, 0], reference["c_muscle"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(y[:, 1], reference["c_bateman"], rtol=0, atol=1e-8)


class TestBateman:
    @student_task
    def test_simulink_values(self, reference) -> None:
        # Batemanova rovnice proti mpmath (t = 0:0,1:8 h); tolerance 1e-12 (double).
        np.testing.assert_allclose(
            bateman_concentration(reference["t_bateman"], C0_PEN, K12_PEN, KE_PEN),
            reference["c_bateman"], rtol=1e-12, atol=1e-13)
        # V čase 8 h 0,10231 m.j./ml: upravenou tabulku (0,05–0,07, D80) nesplní.
        assert float(bateman_concentration(8.0, C0_PEN, K12_PEN, KE_PEN)) == pytest.approx(
            0.10231332, rel=1e-7)

    @student_task
    def test_flip_flop(self) -> None:
        # Záměna k12 ↔ ke s dávkou c0·k12/ke dává stejnou křivku (flip-flop).
        t = np.linspace(0.0, 8.0, 17)
        np.testing.assert_allclose(
            bateman_concentration(t, C0_PEN * K12_PEN / KE_PEN, KE_PEN, K12_PEN),
            bateman_concentration(t, C0_PEN, K12_PEN, KE_PEN), rtol=1e-12, atol=1e-14)

    @student_task
    def test_equal_constants(self) -> None:
        # k12 = ke = 0,5: limitní tvar c0·k·t·e^(−k·t); c0 = 2, t = 1: e^(−0,5) = 0,60653066.
        assert float(bateman_concentration(1.0, 2.0, 0.5, 0.5)) == pytest.approx(
            0.6065306597126334, rel=1e-13)
        # Spojitost u limity: k12 = 0,5·(1 + 1e-6) se liší od limitního tvaru řádově o 1e-7.
        assert float(bateman_concentration(1.0, 2.0, 0.5 * (1 + 1e-6), 0.5)) == pytest.approx(
            0.6065306597126334, rel=1e-5)
        assert float(bateman_concentration(0.0, 2.0, 0.5, 0.5)) == 0.0

    @student_task
    def test_peak_time(self, reference) -> None:
        # Simulink: t_max = 0,531533 h = 31,892 min, c_max = 23,84527 m.j./ml (mpmath).
        t_max, c_max = reference["peak_penicillin_simulink"]
        assert peak_time(K12_PEN, KE_PEN) == pytest.approx(t_max, rel=1e-12)
        assert peak_time(KE_PEN, K12_PEN) == pytest.approx(t_max, rel=1e-12)
        assert float(bateman_concentration(peak_time(K12_PEN, KE_PEN), C0_PEN, K12_PEN,
                                           KE_PEN)) == pytest.approx(c_max, rel=1e-12)

    @student_task
    def test_peak_time_limit(self) -> None:
        # k12 = ke = k: t_max = 1/k.
        assert peak_time(0.8, 0.8) == pytest.approx(1.25, rel=1e-14)


class TestFitParameters:
    """Rozšiřující úkol: odhad parametrů Batemanovy rovnice (D46 b).

    Tolerance 1e-4: least_squares s výchozími tolerancemi (ftol, xtol, gtol 1e-8) se od
    řešení s tolerancemi 1e-12 liší relativně nejvýše o 2,4e-6 (verify_cv05.py).
    """

    @student_task
    def test_recovers_parameters(self, reference) -> None:
        # Data Batemanovy rovnice v mpmath (hodnoty Simulinku, t = 0,2:0,6:8 h): odhad vrátí
        # c0 = 35,714, k12 = 3,776, ke = 0,76.
        t, c = reference["t_bateman"][2::6], reference["c_bateman"][2::6]
        np.testing.assert_allclose(fit_parameters(t, c, (30.0, 2.0, 0.5)),
                                   [C0_PEN, K12_PEN, KE_PEN], rtol=1e-4)

    @student_task
    def test_penicillin_table(self, reference) -> None:
        # Středy tabulky C2 (D80), počáteční odhad base.yaml: c0 = 45,941, k12 = 2,0228,
        # ke = 0,89847 (make_reference.py, vlastní kritérium).
        np.testing.assert_allclose(fit_parameters(TABLE_T, TABLE_MID, (30.0, 2.0, 0.5)),
                                   reference["fit_penicillin"], rtol=1e-4)

    @student_task
    def test_flip_flop_branch(self, reference) -> None:
        # Jiný počáteční odhad najde druhou větev (k12 ↔ ke, c0·k12/ke): stejná křivka,
        # stejná AUC = c0/ke.
        c0, k12, ke = reference["fit_penicillin"]
        np.testing.assert_allclose(fit_parameters(TABLE_T, TABLE_MID, (35.0, 1.0, 1.5)),
                                   [c0 * k12 / ke, ke, k12], rtol=1e-4)

    @student_task
    def test_cefazolin(self, reference) -> None:
        # Vulmizolin 1 g i.m. (SPC 5.2): c0 = 93,328 μg/ml (V/F = 10,71 l), k12 = 2,3668,
        # ke = 0,34331.
        t = np.array([0.5, 1.0, 2.0, 4.0, 6.0, 8.0])
        c = np.array([60.1, 63.8, 54.3, 29.3, 13.2, 7.1])
        np.testing.assert_allclose(fit_parameters(t, c, (100.0, 2.0, 0.5)),
                                   reference["fit_cefazolin"], rtol=1e-4)
