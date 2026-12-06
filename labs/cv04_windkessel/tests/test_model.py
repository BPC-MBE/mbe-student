# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 4
Soubor  : tests/test_model.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy úloh cvičení 4 ve windkessel/model.py: průtok Q(t), pravé strany dvouprvkového
    a čtyřprvkového modelu, tlak v aortě tříprvkového a čtyřprvkového modelu, integrace
    průtoku na objem, tepový objem, průtok se zpětným tokem (rozšiřující úkol 7) a pravá strana
    dvoubuněčného modelu (rozšiřující úkol 8). Funkce se porovnávají s ručně vyčíslenými hodnotami
    pro různé hodnoty parametrů (ověřené přesnou aritmetikou ve skriptu
    docs/wp_log/WP-3.4/verify_cv04.py) a simulace s analytickým řešením
    (tests/data/reference_cv04.npz, mpmath). Simulace používá DummyIntegrator, testy proto
    nezávisí na stavu souboru integrators.py (continuity gate).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import numpy as np
import pytest

from windkessel.config import Wk2Config, Wk3Config, Wk4Config
from scipy.integrate import quad, solve_ivp

from windkessel.model import (cell2_rhs, cumulative_volume, flow_rate, flow_rate_backflow,
                              linear_response, regulated_amplitude, stroke_volume_analytic,
                              wk2_rhs, wk3_pressure, wk4_pressure, wk4_rhs)
from conftest import backflow_params, cell_params_from
from windkessel.config import CellularConfig
from windkessel.solver import MODELS, cell_params, model_params, simulate

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

# Parametry v jednotkách zadání: zadání (s. 10, 11, Simulink) a sada „alt“ s jinými,
# navzájem různými hodnotami všech parametrů a nenulovými počátečními podmínkami.
CONFIGS = {
    "wk2": Wk2Config(R=15.0, C=0.001, q_max=20.0, heart_rate=72.0, P0=0.0),
    "wk3": Wk3Config(R=17.0, C=0.001, R1=0.75, q_max=18.0, heart_rate=72.0, P0=0.0),
    "wk4": Wk4Config(R=17.0, C=0.001, R1=0.75, L=1 / 720, q_max=19.0, heart_rate=72.0,
                     P0=0.0, QL0=0.0),
    "alt2": Wk2Config(R=10.0, C=0.0015, q_max=24.0, heart_rate=90.0, P0=10.0),
    "alt3": Wk3Config(R=10.0, C=0.0015, R1=0.5, q_max=24.0, heart_rate=90.0, P0=10.0),
    "alt4": Wk4Config(R=10.0, C=0.0015, R1=0.5, L=1 / 1200, q_max=24.0, heart_rate=90.0,
                      P0=10.0, QL0=3.0),
}
# Klíč analytického řešení tlaku v aortě P pro každou sadu parametrů.
PRESSURE_KEYS = {"wk2": "P2_wk2", "wk3": "P3_wk3", "wk4": "P4_wk4",
                 "alt2": "P2_alt", "alt3": "P3_alt", "alt4": "P4_alt"}


class TestFlowRate:
    @student_task
    @pytest.mark.parametrize("t, q_max, heart_rate, expected", [
        (1 / 18, 0.4, 1.5, 0.2),      # 2π·1,5/18 = π/6, sin = 1/2
        (1 / 6, 0.4, 1.5, 0.4),       # π/2: maximum
        (0.5, 0.4, 1.5, 0.0),         # 3π/2: sinus −1, diastola
        (1 / 9, 0.3, 0.75, 0.15),     # 2π·0,75/9 = π/6
        (1.0 + 1 / 9, 0.3, 0.75, 0.0),  # 2π·0,75·10/9 = 5π/3 (+ 2π·0,75): diastola
        (4 / 3 + 1 / 9, 0.3, 0.75, 0.15),  # o jednu periodu 4/3 s později než 1/9 s
    ])
    def test_values(self, t, q_max, heart_rate, expected) -> None:
        # Hodnoty sinu v násobcích π/6 jsou přesné; zaokrouhlení argumentu: atol 1e-12.
        assert float(flow_rate(t, q_max, heart_rate)) == pytest.approx(expected, abs=1e-12)

    @student_task
    def test_array_and_shape(self) -> None:
        t = np.array([0.0, 1 / 18, 1 / 6, 0.5, 2 / 3 + 1 / 18])
        q = np.asarray(flow_rate(t, 0.4, 1.5))
        assert q.shape == t.shape
        np.testing.assert_allclose(q, [0.0, 0.2, 0.4, 0.0, 0.2], rtol=0, atol=1e-12)

    @student_task
    def test_against_reference(self, reference) -> None:
        # Q(t) analytického řešení (mpmath) pro obě sady parametrů, t = 0:0,01:10 s.
        for s in ("wk2", "alt"):
            q = flow_rate(reference["t"], float(reference[f"qm_{s}"]),
                          float(reference[f"hr_{s}"]))
            np.testing.assert_allclose(q, reference[f"Q_{s}"], rtol=0, atol=1e-12)


class TestFlowRateBackflow:
    """Rozšiřující úkol 7: průtok se zpětným tokem −Qb·sin(π·(τ − T/2)/d) na [T/2, T/2 + d).
    """

    @student_task
    @pytest.mark.parametrize("t, q_max, heart_rate, q_back, duration, expected", [
        (1 / 6, 0.4, 1.5, 0.1, 0.06, 0.4),            # systola: beze změny, maximum
        (1 / 18, 0.4, 1.5, 0.1, 0.06, 0.2),           # systola: sin(π/6)
        (1 / 3 + 0.015, 0.4, 1.5, 0.1, 0.06, -0.1 * 2 ** -0.5),  # π/4 zpětného toku
        (1 / 3 + 0.03, 0.4, 1.5, 0.1, 0.06, -0.1),    # polovina trvání: −Qb
        (1 / 3 + 0.07, 0.4, 1.5, 0.1, 0.06, 0.0),     # po skončení zpětného toku
        (0.5, 0.4, 1.5, 0.1, 0.06, 0.0),              # diastola
        (1.0 + 0.03, 0.4, 1.5, 0.1, 0.06, -0.1),      # o jednu periodu 2/3 s později
        (2 / 3 + 0.1 / 6, 0.3, 0.75, 0.2, 0.1, -0.1),  # T/2 = 2/3 s, sin(π/6)
        (2 / 3 + 0.05 + 4 / 3, 0.3, 0.75, 0.2, 0.1, -0.2),
    ])
    def test_values(self, t, q_max, heart_rate, q_back, duration, expected) -> None:
        got = float(flow_rate_backflow(t, q_max, heart_rate, q_back, duration))
        assert got == pytest.approx(expected, abs=1e-12)

    @student_task
    def test_array_and_shape(self) -> None:
        t = np.array([1 / 18, 1 / 3 + 0.03, 0.5, 2 / 3 + 1 / 18])
        q = np.asarray(flow_rate_backflow(t, 0.4, 1.5, 0.1, 0.06))
        assert q.shape == t.shape
        np.testing.assert_allclose(q, [0.2, -0.1, 0.0, 0.2], rtol=0, atol=1e-12)

    @student_task
    def test_against_reference(self, reference) -> None:
        # Průtok se zpětným tokem (mpmath, make_reference.py), sady bf3 a bfalt.
        for s in ("bf3", "bfalt"):
            q = flow_rate_backflow(reference["t"], *(float(reference[f"{k}_{s}"])
                                                     for k in ("qm", "hr", "qb", "d")))
            np.testing.assert_allclose(q, reference[f"Q_{s}"], rtol=0, atol=1e-12)

    @student_task
    @pytest.mark.parametrize("s", ["bf3", "bfalt"])
    def test_volumes(self, reference, s) -> None:
        # Regurgitovaný a čistý tepový objem proti referenci (mpmath): bf3 2,12 ml
        # a 77,46 ml; quad s body zlomů, tolerance rel 1e-9.
        qm, hr, qb, d = (float(reference[f"{k}_{s}"]) for k in ("qm", "hr", "qb", "d"))
        q = lambda t: float(flow_rate_backflow(t, qm, hr, qb, d))
        back, _ = quad(q, 0.5 / hr, 0.5 / hr + d)
        net, _ = quad(q, 0.0, 1 / hr, points=[0.5 / hr, 0.5 / hr + d])
        assert -back == pytest.approx(float(reference[f"VB_{s}"]), rel=1e-9)
        assert net == pytest.approx(float(reference[f"TO_{s}"]), rel=1e-9)


class TestWk2Rhs:
    @student_task
    @pytest.mark.parametrize("y, q, R, C, expected", [
        ([80.0], 0.3, 900.0, 0.001, [300.0 - 80.0 / 0.9]),     # 211,11…
        ([50.0], 0.2, 600.0, 0.002, [100.0 - 50.0 / 1.2]),     # 58,33…
        ([90.0], 0.0, 900.0, 0.001, [-100.0]),                 # diastola: −P/(R·C)
    ])
    def test_values(self, y, q, R, C, expected) -> None:
        # Několik operací s čísly do 1000: atol 1e-10.
        np.testing.assert_allclose(wk2_rhs(0.0, np.array(y), q, R, C), expected,
                                   rtol=0, atol=1e-10)

    @student_task
    def test_shape(self) -> None:
        assert wk2_rhs(0.0, np.array([1.0]), 0.1, 900.0, 0.001).shape == (1,)


class TestWk3Pressure:
    @student_task
    @pytest.mark.parametrize("p2, q, R1, expected", [
        ([70.0, 80.0, 90.0], [0.1, 0.0, 0.25], 45.0, [74.5, 80.0, 101.25]),
        ([60.0, 100.0], [0.4, 0.05], 30.0, [72.0, 101.5]),
    ])
    def test_values(self, p2, q, R1, expected) -> None:
        np.testing.assert_allclose(wk3_pressure(np.array(p2), np.array(q), R1), expected,
                                   rtol=0, atol=1e-12)


class TestWk4Rhs:
    @student_task
    @pytest.mark.parametrize("y, q, R, C, R1, L, expected", [
        # 300 − 80/1,02; R1/L = 9 s^-1, 9·(0,3 − 0,1)
        ([80.0, 0.1], 0.3, 1020.0, 0.001, 45.0, 5.0, [300.0 - 80.0 / 1.02, 1.8]),
        # 0,25/0,0015 − 50/0,9 = 111,11…; R1/L = 10 s^-1, 10·(0,25 − 0,4)
        ([50.0, 0.4], 0.25, 600.0, 0.0015, 30.0, 3.0, [0.25 / 0.0015 - 50.0 / 0.9, -1.5]),
    ])
    def test_values(self, y, q, R, C, R1, L, expected) -> None:
        np.testing.assert_allclose(wk4_rhs(0.0, np.array(y), q, R, C, R1, L), expected,
                                   rtol=0, atol=1e-10)

    @student_task
    def test_same_p2_equation_as_wk2(self) -> None:
        # Rovnice pro P2 je stejná jako u dvouprvkového modelu (s. 10, 11).
        f4 = wk4_rhs(0.0, np.array([75.0, 0.2]), 0.35, 700.0, 0.0012, 40.0, 4.0)
        f2 = wk2_rhs(0.0, np.array([75.0]), 0.35, 700.0, 0.0012)
        assert f4[0] == pytest.approx(f2[0], rel=1e-14)

    @student_task
    def test_shape(self) -> None:
        assert wk4_rhs(0.0, np.array([1.0, 0.1]), 0.1, 900.0, 0.001, 45.0, 5.0).shape == (2,)


class TestWk4Pressure:
    @student_task
    @pytest.mark.parametrize("p2, q_l, q, R1, expected", [
        ([80.0, 90.0], [0.1, 0.2], [0.3, 0.0], 45.0, [89.0, 81.0]),
        ([60.0, 70.0], [0.05, 0.3], [0.25, 0.1], 30.0, [66.0, 64.0]),
    ])
    def test_values(self, p2, q_l, q, R1, expected) -> None:
        got = wk4_pressure(np.array(p2), np.array(q_l), np.array(q), R1)
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)


class TestCumulativeVolume:
    @student_task
    def test_trapezoid_nonuniform(self) -> None:
        # Lichoběžníky: (1 − 0)·(2 + 4)/2 = 3, (3 − 1)·(4 + 4)/2 = 8, (4 − 3)·(4 + 0)/2 = 2.
        v = cumulative_volume(np.array([0.0, 1.0, 3.0, 4.0]), np.array([2.0, 4.0, 4.0, 0.0]))
        np.testing.assert_allclose(v, [0.0, 3.0, 11.0, 13.0], rtol=0, atol=1e-12)

    @student_task
    def test_constant_flow(self) -> None:
        t = np.linspace(2.0, 5.0, 31)
        np.testing.assert_allclose(cumulative_volume(t, np.full_like(t, 0.25)),
                                   0.25 * (t - 2.0), rtol=0, atol=1e-12)

    @student_task
    def test_against_reference(self, reference) -> None:
        # Objem V(t) = ∫Q dt (mpmath) na mřížce 0,01 s: chyba lichoběžníkové metody je
        # nejvýše 1,5e-4 l (verify_cv04.py); tolerance 5e-4 l (0,5 ml).
        t = reference["t"]
        for s in ("wk2", "alt"):
            v = cumulative_volume(t, reference[f"Q_{s}"])
            assert np.shape(v) == t.shape and v[0] == 0.0
            np.testing.assert_allclose(v, reference[f"V_{s}"], rtol=0, atol=5e-4)


class TestStrokeVolume:
    @student_task
    def test_assignment_values(self, reference) -> None:
        # Zadání 2WK: Qm = 20 l/min, TF = 72 min^-1 → TO = 88,42 ml (mpmath, integrál přes
        # jednu periodu, make_reference.py); totéž v jednotkách l/s a s^-1.
        assert stroke_volume_analytic(20.0, 72.0) == pytest.approx(float(reference["TO_wk2"]),
                                                                   rel=1e-12)
        assert stroke_volume_analytic(20.0 / 60, 1.2) == pytest.approx(
            float(reference["TO_wk2"]), rel=1e-12)
        assert round(stroke_volume_analytic(20.0, 72.0) * 1000, 2) == 88.42

    @student_task
    @pytest.mark.parametrize("s", ["wk3", "wk4", "alt"])
    def test_other_values(self, reference, s) -> None:
        # Jiné Qm a TF (alt: 0,4 l/s, 1,5 s^-1): odhalí záměnu Qm a TF i chybějící π.
        got = stroke_volume_analytic(float(reference[f"qm_{s}"]), float(reference[f"hr_{s}"]))
        assert got == pytest.approx(float(reference[f"TO_{s}"]), rel=1e-12)


class TestRegulatedAmplitude:
    """Zadání d (D74): amplituda Qm' pro stejný tepový objem po zvýšení TF."""

    @student_task
    @pytest.mark.parametrize("q_max, heart_rate, heart_rate_new, expected", [
        (20.0, 72.0, 100.0, 27.77777777777778),   # zadání: 27,78 l/min
        (18.0, 60.0, 90.0, 27.0),
        (0.4, 1.5, 1.0, 0.26666666666666666),    # snížení TF, jednotky l/s a s^-1
    ])
    def test_values(self, q_max, heart_rate, heart_rate_new, expected) -> None:
        got = regulated_amplitude(q_max, heart_rate, heart_rate_new)
        assert got == pytest.approx(expected, rel=1e-12)

    @student_task
    def test_keeps_stroke_volume(self, reference) -> None:
        # Tepový objem s Qm' a TF' (numerický integrál průtoku přes systolu) se rovná
        # tepovému objemu sady wk2 (mpmath, 88,42 ml).
        qm, hr = float(reference["qm_wk2"]), float(reference["hr_wk2"])
        for hr_new in (100 / 60, 2.0, 0.9):
            q_new = regulated_amplitude(qm, hr, hr_new)
            stroke, _ = quad(lambda t: q_new * np.sin(2 * np.pi * hr_new * t), 0.0, 0.5 / hr_new)
            assert stroke == pytest.approx(float(reference["TO_wk2"]), rel=1e-12)
        assert round(regulated_amplitude(20.0, 72.0, 100.0), 2) == 27.78


class TestLinearResponse:
    """Hotová funkce (analytické řešení) proti nezávislému výpočtu konvolucí v mpmath."""

    @pytest.mark.parametrize("s", ["wk2", "wk3", "wk4", "alt"])
    def test_p2(self, reference, s) -> None:
        # Dva různé analytické zápisy se shodují na 5e-13 (verify_cv04.py); atol 1e-9 mmHg.
        a = 1 / (float(reference[f"R_{s}"]) * float(reference[f"C_{s}"]))
        got = linear_response(reference["t"], a, 1 / float(reference[f"C_{s}"]),
                              float(reference[f"qm_{s}"]), float(reference[f"hr_{s}"]),
                              float(reference[f"P0_{s}"]))
        np.testing.assert_allclose(got, reference[f"P2_{s}"], rtol=0, atol=1e-9)

    @pytest.mark.parametrize("s", ["wk4", "alt"])
    def test_q_l(self, reference, s) -> None:
        rate = float(reference[f"R1_{s}"]) / float(reference[f"L_{s}"])
        got = linear_response(reference["t"], rate, rate, float(reference[f"qm_{s}"]),
                              float(reference[f"hr_{s}"]), float(reference[f"QL0_{s}"]))
        np.testing.assert_allclose(got, reference[f"QL_{s}"], rtol=0, atol=1e-12)


class TestModelParams:
    def test_conversion(self) -> None:
        # Převod jako zesílení v Simulinku: R·60, Qm/60, TF/60, L·3600.
        p = model_params(CONFIGS["alt4"])
        assert (p.R, p.C, p.R1) == pytest.approx((600.0, 0.0015, 30.0), rel=1e-15)
        assert (p.L, p.q_max, p.heart_rate) == pytest.approx((3.0, 0.4, 1.5), rel=1e-15)
        assert p.y0 == pytest.approx((10.0, 0.05), rel=1e-15)
        assert p.period == pytest.approx(2 / 3, rel=1e-15)

    def test_wk2_has_no_r1_or_inertance(self) -> None:
        p = model_params(CONFIGS["wk2"])
        assert (p.R1, p.L, p.y0) == (0.0, 0.0, (0.0,))


# Tolerance tlaku DummyIntegratoru proti přesnému řešení u modelů 2WK–4WK (i se zpětným
# tokem): změřené maximum přes jádra BLAS 8,5e-5 mmHg, rezerva přes 5× (CI běží na různých
# procesorech Intel a AMD).
SIM_ATOL = 5e-4


class TestSimulation:
    @student_task
    @pytest.mark.parametrize("name", list(CONFIGS))
    def test_pressure_against_analytical(self, dummy_integrator, reference, name) -> None:
        # DummyIntegrator (DOP853, rtol 1e-10) s krokem 0,01 s do 10 s proti analytickému
        # řešení. Odchylka vzniká na zlomech Q(t) (začátek a konec systoly); posloupnost
        # kroků DOP853 přes zlomy závisí na zaokrouhlení, a tedy na jádru BLAS. Změřeno přes
        # jádra OpenBLAS (výchozí, Zen, Haswell, Prescott, Sandybridge, SkylakeX, Nehalem):
        # nejvýše 1,7e-5 mmHg (2WK, Haswell/Zen); tolerance 5e-4 mmHg (rezerva 30×).
        model = "wk" + name[-1]
        p = model_params(CONFIGS[name])
        spec = MODELS[model]
        t, y = simulate(dummy_integrator, spec.make_rhs(p), np.array(p.y0), 10.0, 0.01)
        np.testing.assert_allclose(t, reference["t"], rtol=0, atol=1e-9)
        outputs = spec.outputs(t, y, p)
        np.testing.assert_allclose(outputs["P"], reference[PRESSURE_KEYS[name]], rtol=0,
                                   atol=SIM_ATOL)


class TestBackflowSimulation:
    @student_task
    @pytest.mark.parametrize("s, model, key", [("bf3", "wk3", "P3_bf3"), ("bf4", "wk4", "P4_bf4"),
                                               ("bfalt", "wk3", "P3_bfalt"),
                                               ("bfalt", "wk4", "P4_bfalt")])
    def test_pressure_against_reference(self, dummy_integrator, reference, s, model,
                                        key) -> None:
        # 3WK a 4WK se zpětným tokem, DummyIntegrator s krokem 0,01 s do 10 s proti
        # konvoluci v mpmath. Zlomů Q(t) je víc (i lalok zpětného toku), cesta kroků DOP853
        # závisí na jádru BLAS: nejvýše 8,5e-5 mmHg (bfalt 3WK, Prescott; výchozí jádro
        # 4,0e-6); tolerance 5e-4 mmHg (rezerva 5,9×).
        p = backflow_params(reference, s, model)
        spec = MODELS[model]
        t, y = simulate(dummy_integrator, spec.make_rhs(p), np.array(p.y0), 10.0, 0.01)
        outputs = spec.outputs(t, y, p)
        np.testing.assert_allclose(outputs["Q"], reference[f"Q_{s}"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(outputs["P"], reference[key], rtol=0, atol=SIM_ATOL)


class TestCell2Rhs:
    """Rozšiřující úkol 8 (D75): pravá strana dvoubuněčného modelu."""

    @student_task
    @pytest.mark.parametrize("y, q, C1, C2, R12, L, Rp, expected", [
        # dP1 = (0,5 − 0,2)/0,001 = 300; dQ12 = (100 − 90 − 25·0,2)/4 = 1,25;
        # dP2 = (0,2 − 90/900)/0,002 = 50
        ([100.0, 0.2, 90.0], 0.5, 0.001, 0.002, 25.0, 4.0, 900.0, [300.0, 1.25, 50.0]),
        # dP1 = 0,1/0,0005 = 200; dQ12 = (80 − 100 + 4)/2 = −8; dP2 = (−0,1 − 0,2)/0,0025 = −120
        ([80.0, -0.1, 100.0], 0.0, 0.0005, 0.0025, 40.0, 2.0, 500.0, [200.0, -8.0, -120.0]),
    ])
    def test_values(self, y, q, C1, C2, R12, L, Rp, expected) -> None:
        got = cell2_rhs(0.0, np.array(y), q, C1, C2, R12, L, Rp)
        assert np.shape(got) == (3,)
        np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)

    @student_task
    def test_steady_state(self) -> None:
        # Ustálený stav: Q = Q12 = P2/Rp, P1 = P2 + R12·Q12 → nulové derivace.
        q, R12, Rp = 0.1, 45.0, 975.0
        y = np.array([q * (R12 + Rp), q, q * Rp])
        np.testing.assert_allclose(cell2_rhs(1.0, y, q, 6e-4, 4e-4, R12, 5.0, Rp), 0.0,
                                   atol=1e-9)


class TestCellParams:
    def test_derived_from_wk4(self) -> None:
        # C1 = 0,6·C, C2 = 0,4·C, R12 = R1, Rp = R − R1, stejné L (D75), jednotky s.
        p = cell_params(CONFIGS["wk4"], CellularConfig(c1_fraction=0.6))
        assert (p.C1, p.C - p.C1) == pytest.approx((6e-4, 4e-4), rel=1e-12)
        assert (p.R1, p.R, p.L) == pytest.approx((45.0, 975.0, 5.0), rel=1e-12)
        assert (p.q_max, p.heart_rate) == pytest.approx((19 / 60, 1.2), rel=1e-12)
        assert p.y0 == (0.0, 0.0, 0.0)


MAX_LIMIT_RHS_CALLS = 500_000


class TestCellSimulation:
    @student_task
    @pytest.mark.parametrize("s", ["cell", "cellalt"])
    def test_against_reference(self, dummy_integrator, reference, s) -> None:
        # DummyIntegrator s krokem 0,01 s do 10 s proti řešení maticovou exponenciálou
        # (mpmath, make_reference.py): přes jádra BLAS (viz TestSimulation) odchylka tlaků
        # nejvýše 3,7e-7 mmHg a průtoku 1,9e-9 l/s (Prescott); tolerance 1e-5 mmHg
        # (rezerva 27×) a 1e-7 l/s (rezerva 53×).
        p = cell_params_from(reference, s)
        spec = MODELS["cell2"]
        t, y = simulate(dummy_integrator, spec.make_rhs(p), np.array(p.y0), 10.0, 0.01)
        out = spec.outputs(t, y, p)
        np.testing.assert_allclose(out["P1"], reference[f"P1_{s}"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(out["P2"], reference[f"P2_{s}"], rtol=0, atol=1e-5)
        np.testing.assert_allclose(out["Q12"], reference[f"Q12_{s}"], rtol=0, atol=1e-7)

    @student_task
    @pytest.mark.parametrize("limit, key, C1, C2, Rp", [
        ("2WK", "P2_wk2", 0.001, 0.001, 855.0),   # C2 → 0, L → 0: 2WK s R = R12 + Rp, C = C1
        ("3WK", "P3_wk3", 0.001, 0.001, 1020.0),  # C1 → 0, L → 0: 3WK s R1 = R12, R = Rp, C = C2
    ])
    def test_limits(self, reference, limit, key, C1, C2, Rp) -> None:
        # Limitní případy proti analytickému řešení 2WK a 3WK (mpmath): s malým parametrem
        # ε (L = 5·ε, C2 = ε·C, resp. C1 = ε·C) je odchylka P1 úměrná ε: 5,3e-2 a 5,3e-3 mmHg
        # (2WK), 7,2e-2 a 7,2e-3 mmHg (3WK) pro ε = 1e-3 a 1e-4 (verify_cv04.py, část 14).
        # Správná pravá strana potřebuje nejvýše 5·10⁴ vyhodnocení; chybná (např. bez
        # tlumení odporem R12) vede na netlumené kmity, které by Radau počítal neúměrně
        # dlouho. Po 5·10⁵ vyhodnoceních proto test skončí chybou.
        s = "wk2" if limit == "2WK" else "wk3"
        qm, hr = float(reference[f"qm_{s}"]), float(reference[f"hr_{s}"])
        errors = []
        for eps in (1e-3, 1e-4):
            c1, c2 = (C1, C2 * eps) if limit == "2WK" else (C1 * eps, C2)
            calls = [0]

            def f(t, y, c1=c1, c2=c2, L=5.0 * eps, calls=calls):
                calls[0] += 1
                if calls[0] > MAX_LIMIT_RHS_CALLS:
                    raise RuntimeError("Výpočet limitního případu vyžaduje neúměrně mnoho "
                                       "kroků; zkontrolujte pravou stranu cell2_rhs.")
                return cell2_rhs(t, y, float(flow_rate(t, qm, hr)), c1, c2, 45.0, L, Rp)

            sol = solve_ivp(f, (0.0, 10.0), [0.0, 0.0, 0.0], method="Radau",
                            t_eval=reference["t"], rtol=1e-10, atol=1e-10, max_step=0.01)
            errors.append(float(np.max(np.abs(sol.y[0] - reference[key]))))
        assert errors[1] < 1e-2
        assert errors[0] / errors[1] == pytest.approx(10.0, rel=0.1)
