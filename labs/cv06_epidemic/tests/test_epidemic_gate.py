# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 6
Soubor  : tests/test_epidemic_gate.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Úlohy cvičení 6 vlastním integrátorem: vyžadují doplněné kroky v integrators.py
    (cvičení 1 a 2) i pravé strany modelů v epidemic/model.py. Modely jsou v originálu jen
    v Simulinku (bez exportu, D40); reference je solve_ivp s velmi malou tolerancí
    (tests/data/reference_cv06.npz, docs/wp_log/WP-3.6/make_reference.py). Testuje se RK4
    s krokem 0,1 dne (výchozí nastavení) a řád konvergence metod na modelu SIR.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from epidemic import solver
from epidemic.config import load_config
import main as entry

try:
    import integrators as _gate
    _GATE_ERROR: str | None = None
except Exception as exc:  # syntaktická chyba, NameError … ve studentově souboru
    _gate = None
    _line = getattr(exc, "lineno", None)
    _GATE_ERROR = type(exc).__name__ + (f", řádek {_line}" if _line else "")

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")
CFG = load_config(*entry.CONFIG_FILES)
SPECS = {"sir": solver.sir_spec(CFG.sir), "sirs": solver.sirs_spec(CFG.sirs),
         "seasonal": solver.seasonal_spec(CFG.seasonal), "seirs": solver.seirs_spec(CFG.seirs)}


@pytest.fixture
def gate() -> ModuleType:
    """Vrátí modul integrators; nejde-li načíst, ukončí test chybou s českou hláškou."""
    if _gate is None:
        pytest.fail(f"Soubor integrators.py nelze načíst ({_GATE_ERROR}).", pytrace=False)
    return _gate


class TestModelsWithGate:
    """Modely ze Simulinku: bez exportu, proti referenčnímu řešení [bez reference]."""

    @student_task
    @pytest.mark.parametrize("name, atol", [("sir", 6e-3), ("sirs", 6e-3), ("seirs", 1.5e-4)])
    def test_rk4(self, gate, reference, name, atol) -> None:
        # RK4, h = 0,1 dne: největší odchylka od reference 1,09e-3 (SIR), 1,08e-3 (SIRS,
        # ve dnech 0:1:3650) a 2,8e-5 osob (SEIRS) (probe_solver.py v hand-off);
        # tolerance 5× větší.
        t, y = solver.simulate(gate.FixedStepIntegrator("rk4"), SPECS[name], 0.1)
        t_ref, y_ref = reference[f"t_{name}"], reference[f"y_{name}"]
        step = int(round((t_ref[1] - t_ref[0]) / 0.1))
        np.testing.assert_allclose(t[::step], t_ref, rtol=0, atol=1e-9)
        np.testing.assert_allclose(y[::step], y_ref, rtol=0, atol=atol)

    @student_task
    def test_rk4_seasonal(self, gate, reference) -> None:
        # Sezónní model, RK4, h = 0,1 dne, 10 let: relativní odchylka I nejvýše 1,25e-4
        # i v propadech I ≈ 6e-21 osoby, S a R nejvýše 0,0225 osoby (brief_lit,
        # probe_solver.py); tolerance 5× větší. I zůstává kladné.
        t, y = solver.simulate(gate.FixedStepIntegrator("rk4"), SPECS["seasonal"], 0.1)
        y_ref = reference["y_seasonal"]
        assert y[:, 1].min() > 0
        np.testing.assert_allclose(y[::10, 1], y_ref[:, 1], rtol=6.5e-4, atol=0)
        np.testing.assert_allclose(y[::10, [0, 2]], y_ref[:, [0, 2]], rtol=0, atol=0.12)

    @student_task
    @pytest.mark.parametrize("method, steps, order", [
        ("euler", (0.02, 0.01), 1.0), ("rk2", (0.04, 0.02), 2.0), ("rk4", (0.2, 0.1), 4.0)])
    def test_convergence_order(self, gate, reference, method, steps, order) -> None:
        # Chyba stavu modelu SIR v t = 30 dní: pozorovaný řád Euler 1,00, RK2 2,01, RK4 4,02
        # (probe v hand-off); tolerance ±0,15.
        errs = []
        for h in steps:
            _, y = solver.simulate(gate.FixedStepIntegrator(method), SPECS["sir"], h)
            errs.append(float(np.max(np.abs(y[-1] - reference["y_sir"][-1]))))
        assert math.log2(errs[0] / errs[1]) == pytest.approx(order, abs=0.15)

    @student_task
    def test_extinction_rk4(self, gate) -> None:
        # Experiment extinction_threshold s RK4: vymření v t = 299,5 dne (brief_lit).
        cfg = load_config(*entry.CONFIG_FILES,
                          Path(entry.HERE / "configs" / "experiment_extinction_threshold.yaml"))
        spec = solver.seasonal_spec(cfg.seasonal)
        t, y = solver.simulate(gate.FixedStepIntegrator("rk4"), spec, 0.1)
        np.testing.assert_allclose(solver.extinction_times(spec, t, y), [299.5], atol=1e-9)
