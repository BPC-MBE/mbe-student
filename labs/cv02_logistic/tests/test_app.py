# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
Soubor  : tests/test_app.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy fází cvičení (logistic/app.py): předvídatelné chyby v symbolickém řešení
    se ohlásí hláškou „Úkol:“ s návodem a fáze srovnání metod pokračuje i tehdy, když
    některá metoda ještě není doplněná.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pytest
import sympy as sp

from conftest import DummyIntegrator
from logistic import app
from logistic.config import load_config
from logistic.model import SYM_K, SYM_P0, SYM_R, SYM_T
from main import CONFIG_FILES

matplotlib.use("Agg")  # grafy v testech se nezobrazují


@pytest.fixture
def cfg():
    return load_config(*CONFIG_FILES)


class TestCheckedSymbolic:
    def test_free_constant(self) -> None:
        # dsolve bez počáteční podmínky vrátí výraz s konstantou C1 (STYLE §2.2).
        expr = SYM_K * sp.exp(sp.Symbol("C1") * SYM_K + SYM_R * SYM_T)
        with pytest.raises(NotImplementedError) as info:
            app.checked_symbolic(expr)
        msg = str(info.value)
        assert msg.startswith("Úkol:") and "C1" in msg and "ics" in msg
        assert msg.endswith("(logistic/model.py).")

    def test_equation_instead_of_expression(self) -> None:
        with pytest.raises(NotImplementedError, match="rhs"):
            app.checked_symbolic(sp.Eq(sp.Function("P")(SYM_T), SYM_P0))

    def test_not_sympy(self) -> None:
        with pytest.raises(NotImplementedError, match="ne výraz sympy"):
            app.checked_symbolic(None)

    def test_valid_expression(self) -> None:
        expr = SYM_K / ((SYM_K / SYM_P0 - 1) * sp.exp(-SYM_R * SYM_T) + 1)
        assert app.checked_symbolic(expr) is expr

    def test_phase_reports_free_constant(self, cfg, monkeypatch, tmp_path: Path) -> None:
        monkeypatch.setattr(app, "symbolic_solution", lambda: sp.Symbol("C1") * SYM_T)
        with pytest.raises(NotImplementedError, match="C1"):
            app.phase_symbolic(cfg, tmp_path)


class TestPartialMethods:
    def test_missing_method_is_reported_once(self, cfg, monkeypatch, capsys,
                                             tmp_path: Path) -> None:
        # RK4 „není doplněná“: fáze vypíše hlášku jednou a ostatní metody dokončí.
        # Model i integrátory jsou náhradní (x' = −x, DummyIntegrator), test proto
        # nezávisí na studentských úkolech.
        class Missing:
            def solve(self, *args):
                raise NotImplementedError("Úkol: Doplňte krok RK4 (integrators.py).")

        monkeypatch.setattr(app, "load_integrator",
                            lambda method: Missing() if method == "rk4" else DummyIntegrator())
        monkeypatch.setattr(app, "make_rhs", lambda *args: (lambda t, y: -y))
        monkeypatch.setattr(app, "analytical_solution",
                            lambda t, P0, r, K: P0 * np.exp(-np.asarray(t, dtype=float)))
        monkeypatch.setattr(app, "capacity",
                            lambda t, a, f, b: np.ones_like(np.asarray(t, dtype=float)))
        app.phase_compare(cfg, tmp_path)
        app.phase_variable_capacity(cfg, tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte krok RK4") == 2  # jednou v každé fázi
        assert out.count("Eulerova metoda: P(10)") == 2 and out.count("2. řádu: P(10)") == 2
        assert "4. řádu: P(10)" not in out

    def test_fmt_value(self) -> None:
        assert app.fmt_value(0.5) == "0.500000"
        assert "nestabilní" in app.fmt_value(float("inf"))
        assert "nestabilní" in app.fmt_value(-5e198)
        assert app.max_abs(np.array([1.0, np.inf]), np.array([1.0, 1.0])) == float("inf")


class TestFineGrid:
    def test_contains_end(self) -> None:
        t = app.fine_grid(10.0, 0.01)
        assert len(t) == 1001 and t[-1] == 10.0
