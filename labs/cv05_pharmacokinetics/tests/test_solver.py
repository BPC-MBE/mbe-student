# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 5
Soubor  : tests/test_solver.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy hotových funkcí v pharmacokinetics/solver.py: načtení vlastního integrátoru
    (nefunkční integrators.py se ohlásí českou hláškou „Úkol:“ bez cesty k souboru),
    zastavení divergujícího řešení solve_ivp, rozvrh opakované infúze a hrany úseků,
    integrace po úsecích, přesné řešení po úsecích, AUC z bilance látky a ustálený stav
    opakované infúze (proti analytickému řešení v mpmath, tests/data/reference_cv05.npz).
    Testy integrace používají model dy/dt = u (hromadění přivedené látky), který ve cvičení
    není úkolem.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import DummyIntegrator
from pharmacokinetics import app
from pharmacokinetics.config import ReferenceConfig
from pharmacokinetics.solver import (ODE45_REFINE, DivergenceError, accumulation_factor,
                                     dosing_schedule, exact_auc, exact_piecewise, integrate,
                                     load_integrator, merge_edges, own_solver,
                                     reference_solver, simulate_reference, steady_state)

SIMULINK = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.01, split=True)


def use_module_from(tmp_path: Path, source: str, monkeypatch) -> None:
    """Podstrčí místo integrators.py soubor se zadaným obsahem."""
    (tmp_path / "integrators.py").write_text(source, encoding="utf-8")
    # setitem zaznamená původní stav (i nepřítomnost modulu), po testu se obnoví.
    monkeypatch.setitem(sys.modules, "integrators", None)
    monkeypatch.delitem(sys.modules, "integrators")
    monkeypatch.syspath_prepend(str(tmp_path))


def accumulate(t: float, y: np.ndarray, u: float) -> np.ndarray:
    """dy/dt = u: stav je množství přivedené látky (pomocný model testů)."""
    return np.full_like(y, u)


def step_rate(edges: np.ndarray, rates: np.ndarray):
    """Přívod u(t) po částech konstantní podle tabulky hran a hodnot (pomůcka testů)."""
    def rate(t: float) -> float:
        index = int(np.searchsorted(edges, t, side="right")) - 1
        return float(rates[min(max(index, 0), len(rates) - 1)])
    return rate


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
        assert "chyba NameError na řádku 2" in str(info.value)
        assert str(tmp_path) not in str(info.value)

    def test_working_module(self, tmp_path: Path, monkeypatch) -> None:
        # Náhradní modul: test nezávisí na stavu studentova integrators.py.
        use_module_from(tmp_path, "class FixedStepIntegrator:\n"
                        "    def __init__(self, method):\n        self.method = method\n",
                        monkeypatch)
        assert load_integrator("rk4").method == "rk4"


class TestSimulateReference:
    def test_divergence_stops(self) -> None:
        # y' = y², y(0) = 1: řešení 1/(1 − t) roste nade všechny meze v t = 1; výpočet se
        # zastaví na 10 000násobku počátečního stavu s českou hláškou.
        ref = ReferenceConfig(method="RK45", rtol=1e-3, atol=1e-6, max_step=0.0, split=True)
        with pytest.raises(DivergenceError, match="přesáhlo") as info:
            simulate_reference(lambda t, y: y ** 2, np.array([1.0]), (0.0, 2.0), ref)
        assert "pharmacokinetics/model.py" in str(info.value)

    def test_attempt_reports_divergence(self, capsys) -> None:
        def fail() -> None:
            raise DivergenceError("Upozornění: diverguje.")
        assert app.attempt(fail, set()) is None
        assert "Upozornění: diverguje." in capsys.readouterr().out

    def test_refine_and_accuracy(self) -> None:
        # y' = cos t, y(0) = 0, řešení y = sin t (model, který ve cvičení není úkolem):
        # výstup jako ode45 se 4 body na krok, poslední bod je konec intervalu; s nastavením
        # Simulinku (RK45, rtol 1e-3, max_step 0,01) odchylka 8e-15 (verify_cv05.py),
        # tolerance 1e-8.
        t, y = simulate_reference(lambda tt, yy: np.array([np.cos(tt)]), np.array([0.0]),
                                  (0.0, 2.0), SIMULINK)
        assert t[-1] == 2.0 and (len(t) - 1) % ODE45_REFINE == 0
        np.testing.assert_allclose(y[:, 0], np.sin(t), rtol=0, atol=1e-8)


class TestSchedule:
    def test_edges_and_rates(self) -> None:
        edges, rates = dosing_schedule(24.0, 0.5, 8.0, 100.0)
        np.testing.assert_allclose(edges, [0, 0.5, 8, 8.5, 16, 16.5, 24])
        np.testing.assert_array_equal(rates, [100, 0, 100, 0, 100, 0])

    def test_end_inside_infusion(self) -> None:
        # Konec simulace uprostřed infúze: poslední úsek má přívod.
        edges, rates = dosing_schedule(8.25, 0.5, 8.0, 2.0)
        np.testing.assert_allclose(edges, [0, 0.5, 8, 8.25])
        np.testing.assert_array_equal(rates, [2, 0, 2])

    def test_end_between_doses(self) -> None:
        # Konec simulace mezi dávkami (20 h není násobkem τ = 8 h) a dlouhý interval
        # (výpadek ledvin: 0,5 g á 24 h do 96 h).
        edges, rates = dosing_schedule(20.0, 0.5, 8.0, 1.0)
        np.testing.assert_allclose(edges, [0, 0.5, 8, 8.5, 16, 16.5, 20])
        np.testing.assert_array_equal(rates, [1, 0, 1, 0, 1, 0])
        edges, rates = dosing_schedule(96.0, 0.5, 24.0, 3.0)
        np.testing.assert_allclose(edges, [0, 0.5, 24, 24.5, 48, 48.5, 72, 72.5, 96])
        np.testing.assert_array_equal(rates, [3, 0] * 4)

    def test_continuous_infusion(self) -> None:
        # t_inf = τ: trvalá infúze, hrany v násobcích τ.
        edges, rates = dosing_schedule(3.0, 1.0, 1.0, 5.0)
        np.testing.assert_allclose(edges, [0, 1, 2, 3])
        np.testing.assert_array_equal(rates, [5, 5, 5])

    def test_merge_edges(self) -> None:
        np.testing.assert_allclose(merge_edges([2.0, 2.0 + 1e-13, -1.0, 7.0], 5.0),
                                   [0.0, 2.0, 5.0])


class TestIntegrate:
    @pytest.mark.parametrize("solver", ["own", "reference"])
    def test_split_accumulates_doses(self, solver: str) -> None:
        # dy/dt = u: po 0–24 h se přivedou 3 dávky u·t_inf = 3·100·0,5 = 150; po úsecích
        # je výsledek přesný (konstantní přívod na úseku), tolerance 1e-9.
        edges, rates = dosing_schedule(24.0, 0.5, 8.0, 100.0)
        rate = step_rate(edges, rates)
        solve = (own_solver(DummyIntegrator(), 0.01) if solver == "own"
                 else reference_solver(SIMULINK))
        t, y = integrate(solve, accumulate, rate, np.zeros(1), edges, 24.0, split=True)
        assert np.all(np.diff(t) > 0) and t[0] == 0.0 and t[-1] == 24.0
        assert np.count_nonzero(np.isin(t, edges)) == len(edges)
        assert y[-1, 0] == pytest.approx(150.0, abs=1e-9)
        assert np.interp(8.0, t, y[:, 0]) == pytest.approx(50.0, abs=1e-9)

    def test_without_split(self) -> None:
        # Bez dělení: jedno volání řešiče na [0, t_end] a přívod vyhodnocený v čase volání
        # pravé strany (řešič zde jen zaznamená volání).
        calls = []

        def solve(f, span, y0):
            calls.append(span)
            return np.array(span), np.array([f(0.25, y0), f(3.0, y0)])

        rate = step_rate(np.array([0.0, 0.5, 8.0, 24.0]), np.array([100.0, 0.0, 100.0]))
        t, y = integrate(solve, accumulate, rate, np.zeros(1), [0.5, 8.0], 24.0, split=False)
        assert calls == [(0.0, 24.0)]
        np.testing.assert_array_equal(y[:, 0], [100.0, 0.0])


class TestExact:
    def test_meronem(self, reference) -> None:
        # Přesné řešení po úsecích proti superpozici v mpmath, t = 0:0,25:56 h; tolerance
        # 1e-11 mg/l (zaokrouhlení double).
        vd, ke, u = reference["meronem_params"]
        edges, rates = dosing_schedule(56.0, 0.5, 8.0, u)
        np.testing.assert_allclose(exact_piecewise(reference["t_meronem"], edges, rates, 0.0,
                                                   ke), reference["c_meronem"], rtol=0,
                                   atol=1e-11)

    def test_auc(self, reference) -> None:
        # AUC z bilance látky proti kvadratuře v mpmath; součet 568,4058 (Display Simulinku).
        vd, ke, u = reference["meronem_params"]
        edges, rates = dosing_schedule(56.0, 0.5, 8.0, u)
        areas = exact_auc(edges, rates, 0.0, ke, 8.0 * np.arange(8))
        np.testing.assert_allclose(areas, reference["auc_meronem"], rtol=1e-12)
        assert float(np.sum(areas)) == pytest.approx(568.4058, abs=5e-5)

    def test_steady_state(self, reference) -> None:
        vd, ke, u = reference["meronem_params"]
        np.testing.assert_allclose(steady_state(u, 0.5, 8.0, ke), reference["ss_meronem"],
                                   rtol=1e-12)
        # R = 1/(1 − e^(−0,615·8)) = 1,0073528 (verify_cv05.py).
        assert accumulation_factor(ke, 8.0) == pytest.approx(1.0073528, rel=1e-7)

    def test_renal(self, reference) -> None:
        # Výpadek ledvin (SPC Meronem): ustálený stav bez úpravy a s úpravou dávkování.
        vd, ke, u = reference["meronem_params"]
        for row, (factor, fraction, tau) in zip(reference["renal_ss"],
                                                ((2.4, 1.0, 12.0), (5.0, 0.5, 12.0),
                                                 (10.0, 0.5, 24.0))):
            np.testing.assert_allclose(steady_state(u, 0.5, 8.0, ke / factor), row[:2],
                                       rtol=1e-12)
            np.testing.assert_allclose(steady_state(u * fraction, 0.5, tau, ke / factor),
                                       row[2:], rtol=1e-12)

    @pytest.mark.parametrize("row, ke, rates", [(0, 0.08664339756999316, (0.7, 0.5)),
                                                (1, 0.15403270679109896, (1.0, 0.8))])
    def test_loading(self, reference, row: int, ke: float, rates) -> None:
        # Teofylin (t½ 8 h a 4,5 h, ke z make_reference.py): c(0) = 0,857·6/0,45, přívod
        # 0,857·r/0,45 od 0 a 12 h; proti mpmath.
        u = np.array([0.857 * r / 0.45 for r in rates])
        c = exact_piecewise(reference["t_theophylline"], np.array([0.0, 12.0, 72.0]), u,
                            0.857 * 6 / 0.45, ke)
        np.testing.assert_allclose(c, reference["c_theophylline"][row], rtol=1e-12)
