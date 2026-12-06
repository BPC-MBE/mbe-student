# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 4
Soubor  : tests/test_solver.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy načtení vlastního integrátoru (windkessel/solver.py): nefunkční integrators.py
    se ohlásí českou hláškou „Úkol:“ bez cesty k souboru a bez výpisu výjimky; divergující
    řešení solve_ivp se zastaví s českou hláškou; solve_ivp s nastavením řešiče modelu
    v Simulinku proti analytickému řešení; vzorkování průtoku pro integraci.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from windkessel import app
from windkessel.config import ReferenceConfig
from windkessel.config import Wk2Config, Wk4Config
from windkessel.solver import (MODELS, DivergenceError, load_integrator, model_params,
                               sample_grid, simulate_reference)

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")
WK2 = Wk2Config(R=15.0, C=0.001, q_max=20.0, heart_rate=72.0, P0=0.0)
ALT4 = Wk4Config(R=10.0, C=0.0015, R1=0.5, L=1 / 1200, q_max=24.0, heart_rate=90.0, P0=10.0,
                 QL0=3.0)


def use_module_from(tmp_path: Path, source: str, monkeypatch) -> None:
    """Podstrčí místo integrators.py soubor se zadaným obsahem."""
    (tmp_path / "integrators.py").write_text(source, encoding="utf-8")
    # setitem zaznamená původní stav (i nepřítomnost modulu), po testu se obnoví.
    monkeypatch.setitem(sys.modules, "integrators", None)
    monkeypatch.delitem(sys.modules, "integrators")
    monkeypatch.syspath_prepend(str(tmp_path))


class TestLoadIntegrator:
    def test_syntax_error(self, tmp_path: Path, monkeypatch) -> None:
        use_module_from(tmp_path, "import numpy\n\ndef euler_step(f, t, y, h:\n    pass\n",
                        monkeypatch)
        with pytest.raises(NotImplementedError) as info:
            load_integrator("euler")
        msg = str(info.value)
        assert msg.startswith("Úkol: Soubor integrators.py nelze načíst (syntaktická chyba")
        assert "řádku 3" in msg and msg.endswith("(integrators.py).")
        assert str(tmp_path) not in msg and "SyntaxError(" not in msg

    def test_error_during_import(self, tmp_path: Path, monkeypatch) -> None:
        use_module_from(tmp_path, "x = 1\ny = undefined_name\n", monkeypatch)
        with pytest.raises(NotImplementedError) as info:
            load_integrator("euler")
        msg = str(info.value)
        assert "chyba NameError na řádku 2" in msg
        assert str(tmp_path) not in msg

    def test_missing_class(self, tmp_path: Path, monkeypatch) -> None:
        use_module_from(tmp_path, "def euler_step(f, t, y, h):\n    return y\n", monkeypatch)
        with pytest.raises(NotImplementedError, match="chyba AttributeError"):
            load_integrator("euler")

    def test_working_module(self, tmp_path: Path, monkeypatch) -> None:
        # Náhradní modul: test nezávisí na stavu studentova integrators.py.
        use_module_from(tmp_path, "class FixedStepIntegrator:\n"
                        "    def __init__(self, method):\n        self.method = method\n",
                        monkeypatch)
        assert load_integrator("euler").method == "euler"


class TestDivergence:
    def test_solve_ivp_stops_on_blow_up(self) -> None:
        # y' = y², y(0) = 1: řešení 1/(1 − t) roste nade všechny meze v t = 1. Výpočet se
        # zastaví na 10 000násobku počátečního stavu (t = 1 − 1e-4) s českou hláškou.
        ref = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.0)
        with pytest.raises(DivergenceError, match="přesáhlo") as info:
            simulate_reference(lambda t, y: y ** 2, np.array([1.0]), None, ref, t_end=2.0)
        assert "windkessel/model.py" in str(info.value)

    def test_attempt_reports_divergence(self, capsys) -> None:
        # Fáze divergenci vypíše a pokračuje (main.py zachytává jen NotImplementedError).
        def fail() -> None:
            raise DivergenceError("Upozornění: diverguje.")

        assert app.attempt(fail, set()) is None
        assert "Upozornění: diverguje." in capsys.readouterr().out


class TestReference:
    @student_task
    @pytest.mark.parametrize("model, cfg, key", [("wk2", WK2, "P2_wk2"),
                                                 ("wk4", ALT4, "P4_alt")])
    def test_simulink_settings(self, reference, model, cfg, key) -> None:
        # Tolerance ode45 (rtol 1e-3, atol 1e-6) a MaxStep 0,01 s jako model v Simulinku:
        # odchylka tlaku od analytického řešení 5,1e-3 (2WK) a 2,5e-3 mmHg (4WK, sada alt)
        # (verify_cv04.py); tolerance 0,02 mmHg.
        p = model_params(cfg)
        spec = MODELS[model]
        ref = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.01)
        t, y = simulate_reference(spec.make_rhs(p), np.array(p.y0), reference["t"], ref)
        np.testing.assert_allclose(spec.outputs(t, y, p)["P"], reference[key], rtol=0,
                                   atol=0.02)

    @student_task
    def test_without_max_step_is_inaccurate(self, reference) -> None:
        # Bez omezení kroku přeskakuje řešič začátky systol: odchylka 11,2 mmHg
        # (verify_cv04.py), proto má model v Simulinku MaxStep 0,01 s.
        p = model_params(WK2)
        ref = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.0)
        t, y = simulate_reference(MODELS["wk2"].make_rhs(p), np.array(p.y0), None, ref,
                                  t_end=10.0)
        assert t[0] == 0.0 and t[-1] == 10.0
        exact = MODELS["wk2"].exact(t, p)[:, 0]
        assert np.max(np.abs(y[:, 0] - exact)) > 1.0


class TestSampleGrid:
    def test_step_and_end(self) -> None:
        t = sample_grid(60.0, 0.001)
        assert len(t) == 60001 and t[0] == 0.0 and t[-1] == 60.0
        np.testing.assert_allclose(np.diff(t), 0.001, rtol=1e-9)

    def test_end_not_multiple_of_step(self) -> None:
        t = sample_grid(1.0, 0.3)
        assert t[-1] == 1.0 and np.max(np.diff(t)) <= 0.3 and len(t) == 5


class TestBackflowFlow:
    def test_flow_of_selects_backflow(self, monkeypatch) -> None:
        # S kladnou amplitudou zpětného toku se použije flow_rate_backflow (rozšiřující
        # úkol 7), jinak flow_rate; obě funkce jsou zde náhradní (test nezávisí
        # na studentských úkolech).
        from dataclasses import replace
        import windkessel.solver as solver
        calls = []
        monkeypatch.setattr(solver, "flow_rate", lambda *args: calls.append(("Q",) + args))
        monkeypatch.setattr(solver, "flow_rate_backflow",
                            lambda *args: calls.append(("Qb",) + args))
        params = model_params(WK2)
        solver.flow_of(params)(0.1)
        solver.flow_of(replace(params, q_back=0.05, backflow_duration=0.04))(0.1)
        assert calls == [("Q", 0.1, params.q_max, params.heart_rate),
                         ("Qb", 0.1, params.q_max, params.heart_rate, 0.05, 0.04)]

    def test_exact_solution_refuses_backflow(self) -> None:
        # Přesné řešení linear_response platí jen pro průtok bez zpětného toku.
        from dataclasses import replace
        params = replace(model_params(ALT4), q_back=0.05, backflow_duration=0.04)
        with pytest.raises(ValueError, match="bez zpětného toku"):
            MODELS["wk4"].exact(np.array([0.0, 0.1]), params)
