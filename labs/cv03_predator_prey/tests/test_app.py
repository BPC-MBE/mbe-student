# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 3
Soubor  : tests/test_app.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy fází cvičení (predator_prey/app.py): předvídatelné chyby v rovnovážných stavech
    a Jacobiho matici se ohlásí hláškou „Úkol:“ s návodem a fáze srovnání metod pokračuje
    i tehdy, když některá metoda ještě není doplněná.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from conftest import DummyIntegrator
from predator_prey import app
from predator_prey.config import load_config
from predator_prey.model import SYM_P, SYM_Q
from main import CONFIG_FILES

STATES = [SYM_P, SYM_Q]


@pytest.fixture
def cfg():
    return load_config(*CONFIG_FILES)


class TestCheckedResults:
    def test_equilibria_as_tuples(self) -> None:
        # sp.solve bez dict=True vrací seznam n-tic (STYLE §2.2: chyba s návodem).
        with pytest.raises(NotImplementedError) as info:
            app.checked_equilibria([(0, 0), (1, 2)], STATES)
        msg = str(info.value)
        assert msg.startswith("Úkol:") and "dict=True" in msg
        assert msg.endswith("(predator_prey/model.py).")

    def test_equilibria_missing_state(self) -> None:
        with pytest.raises(NotImplementedError, match="všech stavových"):
            app.checked_equilibria([{SYM_P: 0}], STATES)

    def test_equilibria_valid(self) -> None:
        result = [{SYM_P: 0, SYM_Q: 0}]
        assert app.checked_equilibria(result, STATES) is result

    def test_jacobian_wrong_type_or_shape(self) -> None:
        with pytest.raises(NotImplementedError, match="ne matici sympy 2 × 2") as info:
            app.checked_jacobian([[1, 0], [0, 1]], STATES)
        assert "parciálních derivací" in str(info.value) and ".jacobian(" not in str(info.value)
        with pytest.raises(NotImplementedError, match="rozměru 2 × 1"):
            app.checked_jacobian(sp.Matrix([1, 2]), STATES)
        m = sp.eye(2)
        assert app.checked_jacobian(m, STATES) is m

    def test_phase_reports_tuples(self, cfg, monkeypatch, tmp_path: Path) -> None:
        # Náhradní Jacobiho matice: test nezávisí na úkolu jacobian.
        monkeypatch.setattr(app, "jacobian", lambda rhs, states: sp.eye(2))
        monkeypatch.setattr(app, "equilibria", lambda rhs, states: [(0, 0)])
        with pytest.raises(NotImplementedError, match="dict=True"):
            app.phase_equilibria(cfg, tmp_path)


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
        monkeypatch.setattr(app, "make_lv_rhs", lambda *args: (lambda t, y: -y))
        app.phase_compare(cfg, tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte krok RK4") == 1
        assert "Eulerova metoda: P(200)" in out and "2. řádu: P(200)" in out
        assert "4. řádu: P(200)" not in out


class TestFormatting:
    def test_fmt_value(self) -> None:
        assert app.fmt_value(0.5) == "0.5000"
        assert "nestabilní" in app.fmt_value(float("nan"))
        assert "nestabilní" in app.fmt_value(-5e198)
        assert app.max_abs(np.array([1.0, np.inf]), np.array([1.0, 1.0])) == float("inf")

    def test_fmt_complex(self) -> None:
        assert app.fmt_complex(complex(0.4, 0.0)) == "0.4"
        assert app.fmt_complex(complex(-6.9e-18, -0.2)) == "-0.2i"
        assert app.fmt_complex(complex(-0.5, 2.0)) == "-0.5 + 2i"
        assert app.fmt_complex(complex(-0.5, -2.0)) == "-0.5 − 2i"


class TestAutomatonPhase:
    def test_reports_stop(self, cfg, monkeypatch, capsys, tmp_path: Path) -> None:
        # Vymření obou populací ohlásí fáze větou a vypíše poslední iteraci.
        from predator_prey import automaton
        empty = automaton.initial_grid(4, 0, 0, np.random.default_rng(0))
        run = automaton.AutomatonRun(empty, empty, np.array([0, 0, 0]), np.array([1, 0, 0]), 1)
        monkeypatch.setattr(app, "simulate_automaton", lambda *args: run)
        monkeypatch.setattr(app, "plot_automaton", lambda *args: None)
        app.phase_automaton(cfg, tmp_path)
        out = capsys.readouterr().out
        assert "Simulace skončila po iteraci 1: obě populace vymřely" in out
