# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 4
Soubor  : tests/test_windkessel_gate.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Úlohy cvičení 4 vlastním integrátorem: vyžadují doplněné kroky v integrators.py
    (cvičení 1 a 2) i průtok a pravé strany modelů ve windkessel/model.py. Modely jsou
    v originálu jen v Simulinku (bez exportu, D40); reference je analytické řešení
    (tests/data/reference_cv04.npz). Testuje se RK4 s krokem 0,001 s a řád konvergence
    metod v hladké části průběhu (uvnitř první systoly) a střední tlak v poslední periodě
    s krokem 0,01 s.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from types import ModuleType

import numpy as np
import pytest

from windkessel.app import pressure_summary
from windkessel.config import Wk2Config, Wk3Config, Wk4Config
from conftest import backflow_params, cell_params_from
from windkessel.solver import MODELS, model_params, simulate

try:
    import integrators as _gate
    _GATE_ERROR: str | None = None
except Exception as exc:  # syntaktická chyba, NameError … ve studentově souboru
    _gate = None
    _line = getattr(exc, "lineno", None)
    _GATE_ERROR = type(exc).__name__ + (f", řádek {_line}" if _line else "")

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

CONFIGS = {  # zadání (base.yaml)
    "wk2": Wk2Config(R=15.0, C=0.001, q_max=20.0, heart_rate=72.0, P0=0.0),
    "wk3": Wk3Config(R=17.0, C=0.001, R1=0.75, q_max=18.0, heart_rate=72.0, P0=0.0),
    "wk4": Wk4Config(R=17.0, C=0.001, R1=0.75, L=1 / 720, q_max=19.0, heart_rate=72.0,
                     P0=0.0, QL0=0.0),
}
PRESSURE_KEYS = {"wk2": "P2_wk2", "wk3": "P3_wk3", "wk4": "P4_wk4"}


@pytest.fixture
def gate() -> ModuleType:
    """Vrátí modul integrators; nejde-li načíst, ukončí test chybou s českou hláškou."""
    if _gate is None:
        pytest.fail(f"Soubor integrators.py nelze načíst ({_GATE_ERROR}).", pytrace=False)
    return _gate


class TestModelsWithGate:
    """Modely ze Simulinku: bez exportu, proti analytickému řešení [bez reference]."""

    @student_task
    @pytest.mark.parametrize("name", ["wk2", "wk3", "wk4"])
    def test_rk4_against_analytical(self, gate, reference, name) -> None:
        # RK4, h = 0,001 s (výchozí nastavení), t ≤ 10 s: největší odchylka tlaku P od
        # analytického řešení 1,7e-8 (2WK), 1,4e-8 (3WK) a 4,7e-8 mmHg (4WK)
        # (verify_cv04.py); tolerance 2e-7 mmHg. Porovnává se v časech 0:0,01:10 s.
        p = model_params(CONFIGS[name])
        spec = MODELS[name]
        t, y = simulate(gate.FixedStepIntegrator("rk4"), spec.make_rhs(p), np.array(p.y0),
                        10.0, 0.001)
        pressure = spec.outputs(t, y, p)["P"]
        np.testing.assert_allclose(t[::10], reference["t"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(pressure[::10], reference[PRESSURE_KEYS[name]], rtol=0,
                                   atol=2e-7)

    @student_task
    @pytest.mark.parametrize("s, model, key", [("bf3", "wk3", "P3_bf3"), ("bf4", "wk4", "P4_bf4")])
    def test_rk4_backflow(self, gate, reference, s, model, key) -> None:
        # Rozšiřující úkol 7: zpětný tok Qb = 5 l/min, d = 0,04 s (base.yaml), RK4,
        # h = 0,001 s: největší odchylka od konvoluce v mpmath 6,6e-8 (3WK) a 1,8e-7 mmHg
        # (4WK) (verify_cv04.py, část 12); tolerance 1e-6 mmHg.
        p = backflow_params(reference, s, model)
        spec = MODELS[model]
        t, y = simulate(gate.FixedStepIntegrator("rk4"), spec.make_rhs(p), np.array(p.y0),
                        10.0, 0.001)
        np.testing.assert_allclose(spec.outputs(t, y, p)["P"][::10], reference[key], rtol=0,
                                   atol=1e-6)

    @student_task
    @pytest.mark.parametrize("s", ["cell", "cellalt"])
    def test_rk4_cell(self, gate, reference, s) -> None:
        # Úkol 8: dvoubuněčný model, RK4, h = 0,001 s: odchylka tlaků od řešení maticovou
        # exponenciálou nejvýše 4,0e-7 mmHg (verify_cv04.py, část 14); tolerance 2e-6 mmHg.
        p = cell_params_from(reference, s)
        spec = MODELS["cell2"]
        t, y = simulate(gate.FixedStepIntegrator("rk4"), spec.make_rhs(p), np.array(p.y0),
                        10.0, 0.001)
        out = spec.outputs(t, y, p)
        for key in ("P1", "P2"):
            np.testing.assert_allclose(out[key][::10], reference[f"{key}_{s}"], rtol=0,
                                       atol=2e-6)

    @student_task
    @pytest.mark.parametrize("method, steps, order", [
        ("euler", (0.002, 0.001), 1.0), ("rk2", (0.004, 0.002), 2.0),
        ("rk4", (0.02, 0.01), 4.0)])
    @pytest.mark.parametrize("name, keys", [("wk2", ("P2_wk2",)),
                                            ("wk4", ("P2_wk4", "QL_wk4"))])
    def test_convergence_order(self, gate, reference, name, keys, method, steps,
                               order) -> None:
        # Chyba stavu v t = 0,4 s (uvnitř první systoly, kde je Q(t) hladký): pozorovaný řád
        # Euler 0,99, RK2 2,00, RK4 4,00 (2WK i 4WK; verify_cv04.py); tolerance ±0,15.
        # Přes zlomy Q(t) na začátku a konci systoly řád kolísá podle polohy zlomu v kroku.
        p = model_params(CONFIGS[name])
        spec = MODELS[name]
        exact = np.array([reference[k][40] for k in keys])  # t = 0,4 s
        assert reference["t"][40] == pytest.approx(0.4, abs=1e-12)
        errs = []
        for h in steps:
            _, y = simulate(gate.FixedStepIntegrator(method), spec.make_rhs(p),
                            np.array(p.y0), 0.4, h)
            errs.append(float(np.max(np.abs(y[-1] - exact))))
        assert math.log2(errs[0] / errs[1]) == pytest.approx(order, abs=0.15)

    @student_task
    @pytest.mark.parametrize("name", ["wk2", "wk3", "wk4"])
    def test_mean_pressure_coarse_step(self, gate, name) -> None:
        # Střední tlak v poslední periodě (pressure_summary) z RK4 s krokem 0,01 s proti
        # přesnému řešení na mřížce 1e-5 s: odchylka 3,6e-5 (2WK) a 2,6e-4 mmHg (3WK, 4WK),
        # daná lichoběžníkovou integrací přes periodu (verify_cv04.py); tolerance 1e-3 mmHg.
        # Okno přesně jedné periody nezávisí na kroku (okno zkrácené na mřížku dávalo 0,09 mmHg).
        p = model_params(CONFIGS[name])
        spec = MODELS[name]
        t, y = simulate(gate.FixedStepIntegrator("rk4"), spec.make_rhs(p), np.array(p.y0),
                        10.0, 0.01)
        mean = pressure_summary(t, spec.outputs(t, y, p)["P"], p.period)[2]
        t_fine = np.linspace(10.0 - p.period, 10.0, 100001)
        exact = spec.outputs(t_fine, spec.exact(t_fine, p), p)["P"]
        mean_exact = float(np.trapezoid(exact, t_fine) / p.period)
        assert mean == pytest.approx(mean_exact, abs=1e-3)
