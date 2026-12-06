# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 6
Soubor  : tests/test_app.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy fází cvičení (epidemic/app.py): výpisy fází s DummyIntegrator, kontrola
    nefyzikálního řešení (I < 0, změna počtu osob), kontrola výsledků studentských funkcí
    s hláškou „Úkol:“, pomocné výpočty výpisů a statistika automatu.
    Grafy se v těchto testech nekreslí (test_plotting.py).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

from conftest import DummyIntegrator, cached_reference, shorten
from epidemic import app, solver
from epidemic.config import load_config
from epidemic.solver import sir_spec
import main as entry

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")
PLOTS = ("plot_model", "plot_phase_plane", "plot_seasonal", "plot_automaton_snapshots",
         "plot_automaton_cities", "plot_automaton_statistics")


def load(*names: str):
    """Konfigurace se zkrácenými modely SIRS a sezónním (3 roky) a statistikou automatu
    ze 3 běhů (conftest.shorten, doba běhu testů)."""
    return shorten(load_config(*entry.CONFIG_FILES,
                               *(entry.HERE / "configs" / f"experiment_{n}.yaml"
                                 for n in names)))


@pytest.fixture
def quiet(monkeypatch) -> None:
    """Fáze bez grafů, s DummyIntegrator a s vyrovnávací pamětí řešení solve_ivp."""
    for name in PLOTS:
        monkeypatch.setattr(app, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
    monkeypatch.setattr(app, "simulate_reference", cached_reference(app.simulate_reference))


def run_phase(phase, cfg, capsys, tmp_path: Path) -> str:
    phase(cfg, tmp_path)
    out = capsys.readouterr().out
    if "Úkol:" in out:
        raise NotImplementedError(out)
    return out


class TestHelpers:
    def test_accurate_reference(self) -> None:
        ref = load().reference
        assert app.accurate_reference(ref)
        assert not app.accurate_reference(replace(ref, max_step=0.0))
        assert not app.accurate_reference(replace(ref, rtol=1e-2))
        assert app.describe_reference(ref) == ("RK45, rtol = 0.001, atol = 1e-06, "
                                               "max_step = 0.1 dne")

    def test_check_solution(self) -> None:
        spec = sir_spec(load().sir)
        t = np.array([0.0, 1.0, 2.0])
        good = np.array([[762.0, 1.0, 0.0], [760.0, 2.0, 1.0], [758.0, 3.0, 2.0]])
        assert app.check_solution("RK4", spec, t, good) == []
        negative = good.copy()
        negative[2] = [760.0, -1e-3, 3.001]
        (message,) = app.check_solution("RK4", spec, t, negative)
        assert "záporný od t = 2 dne" in message
        drift = good.copy()
        drift[1, 0] += 1e-3
        (message,) = app.check_solution("RK4", spec, t, drift)
        assert "celkový počet osob se mění" in message and "0.001" in message
        bad = good.copy()
        bad[1, 1] = np.nan
        assert "neplatné hodnoty" in app.check_solution("RK4", spec, t, bad)[0]

    def test_guides(self) -> None:
        # Rovnováha SEIRS: S* = 21,84 a E* = 21,48 jsou blíž než 2 % N, sloučí se.
        guides = app.guides_for(("S", "E", "I", "R"),
                                np.array([21.8436, 21.4828, 75.1898, 644.4838]), 763.0)
        assert list(guides) == ["E* ≈ S* = 21,663", "I* = 75,19", "R* = 644,48"]
        assert guides["I* = 75,19"] == pytest.approx(75.1898)

    def test_yearly_maxima(self) -> None:
        t = np.linspace(0.0, 730.0, 7301)
        i = 10 + np.sin(2 * np.pi * (t - 100) / 365)
        maxima = app.yearly_maxima(t, i, 365.0)
        assert len(maxima) == 2
        assert maxima[0] == pytest.approx((11.0, 191.25), abs=0.06)   # mřížka 0,1 dne

    def test_negative_step(self, capsys) -> None:
        t = np.array([0.0, 1.0, 5.0, 11.0])
        y = np.array([[1.0, 1.0, 0.0], [1.0, 0.5, 0.5], [1.0, 0.1, 0.9], [1.0, -0.2, 1.2]])
        # výstup solve_ivp má ODE45_REFINE bodů na krok (zde lineární interpolace)
        raw = solver.refine(t, y, lambda tt: np.array([np.interp(tt, t, y[:, k])
                                                       for k in range(3)]))
        assert len(raw[0]) == 3 * solver.ODE45_REFINE + 1
        app.print_negative_step(raw, lambda tt: np.where(np.asarray(tt) < 4, 0.0, 1.0), 0.44)
        out = capsys.readouterr().out
        assert "2 kroků délky 1 až 4 dne" in out
        assert "z t = 5 na 11 dne: délka kroku 6 dne, a·h = 2.64" in out

    def test_check_equilibria(self) -> None:
        # Obecná funkce dI/dt = I − r (bez vztahu k modelu SIR): jediné řešení I = r.
        S, I, r, a = sp.symbols("S I r a")

        def rate(s: float, i: float, r_: float, a_: float) -> float:
            return i - r_

        assert app.check_equilibria([{I: r}], S, I, r, a, rate) == [{I: r}]
        for wrong in (None, [], [I], {I: r}, [{I: sp.Symbol("x")}]):
            with pytest.raises(NotImplementedError, match="Úkol: Funkce infection_equilibria"):
                app.check_equilibria(wrong, S, I, r, a, rate)
        # Řešení nesplňuje dI/dt = 0: hláška odkazuje i na sir_rhs z úkolu 1.
        for wrong in ([{I: 1}], [{I: S}], [{I: r}, {S: 0}]):
            with pytest.raises(NotImplementedError,
                               match="nesplňují dI/dt = 0.*sir_rhs z úkolu 1"):
                app.check_equilibria(wrong, S, I, r, a, rate)

    def test_check_equilibria_without_rhs(self) -> None:
        # Nedoplněná pravá strana (úkol 1): hláška říká, že řešení nelze ověřit.
        S, I, r, a = sp.symbols("S I r a")

        def rate(s: float, i: float, r_: float, a_: float) -> float:
            raise NotImplementedError("Úkol: pravá strana")

        with pytest.raises(NotImplementedError, match="nelze ověřit.*sir_rhs z úkolu 1"):
            app.check_equilibria([{I: r}], S, I, r, a, rate)

    def test_checked_beta(self) -> None:
        t = np.arange(3.0)
        np.testing.assert_array_equal(app.checked_beta(lambda t: [0.0, 1.0, 2.0], t),
                                      [0.0, 1.0, 2.0])
        for wrong in (None, 1.0, [0.0, -1.0, 2.0], [0.0, 1.0]):
            with pytest.raises(NotImplementedError, match="Úkol: Funkce seasonal_transmission"):
                app.checked_beta(lambda t: wrong, t)
        # vestavěná max() s polem: ValueError → hláška Úkol
        with pytest.raises(NotImplementedError, match="selhala pro pole časů t"):
            app.checked_beta(lambda t: max(0.0, 1.0 - t), t)


class TestPhases:
    @student_task
    def test_sir(self, quiet, capsys, tmp_path: Path) -> None:
        out = run_phase(app.phase_sir, load(), capsys, tmp_path)
        assert "maximum I = 293.0282 osob při S = 201.8349" in out
        assert "S∞ = 19.1121 osob" in out
        assert "stav v t = 30 dne: S = 19.1167, I = 0.0445, R = 743.8388" in out
        assert "Upozornění" not in out

    @student_task
    def test_sir_analysis(self, quiet, capsys, tmp_path: Path) -> None:
        out = run_phase(app.phase_sir_analysis, load(), capsys, tmp_path)
        assert "I = 0; S = a/r" in out and "S = 201.8349" in out
        assert "R0 = r·N/a = 3.780318" in out and "R_e(0) = r·S(0)/a = 3.775364" in out
        assert "1 − 1/R0 = 0.735472" in out

    @student_task
    def test_subthreshold(self, quiet, capsys, tmp_path: Path) -> None:
        out = run_phase(app.phase_sir_analysis, load("subthreshold"), capsys, tmp_path)
        assert "R_e(0) = r·S(0)/a = 0.758045" in out and "epidemie nenastane" in out

    @student_task
    def test_sirs(self, quiet, capsys, tmp_path: Path) -> None:
        out = run_phase(app.phase_sirs, load(), capsys, tmp_path)
        assert "Endemický rovnovážný stav: S = 201.8349, I = 13.8218, R = 547.3433" in out
        assert "-0.020621 ± 0.114749i" in out and "periodou 2π/|Im λ| = 54.76 dne" in out

    @student_task
    def test_sirs_below_threshold(self, quiet, capsys, tmp_path: Path) -> None:
        # r = 0,0005: R0 = 0,867 < 1 (pod prahem), endemický stav neexistuje.
        cfg = load()
        cfg = replace(cfg, sirs=replace(cfg.sirs, r=0.0005, t_end=365.0))
        out = run_phase(app.phase_sirs, cfg, capsys, tmp_path)
        assert "Endemický rovnovážný stav neexistuje" in out
        assert "Endemický rovnovážný stav:" not in out and "Vlastní čísla" not in out

    @student_task
    def test_seasonal(self, quiet, capsys, tmp_path: Path) -> None:
        out = run_phase(app.phase_sirs_seasonal, load(), capsys, tmp_path)
        assert "β(t) = 0 (saturace) po dobu 78.81 dne v roce" in out
        assert "maxima I v jednotlivých letech [osoby (den roku)]: 321.16 (97), 349.94 (117)" \
            in out
        assert "nejmenší I = 5.866e-21 osob v t = 423.5 dne" in out
        assert "Upozornění" not in out

    @student_task
    def test_seasonal_no_max_step(self, quiet, capsys, tmp_path: Path) -> None:
        # Experiment reference_no_max_step: stav výpočtu solve_ivp a krok se záporným I.
        out = run_phase(app.phase_sirs_seasonal, load("reference_no_max_step"), capsys,
                        tmp_path)
        assert "skončil neúspěšně v t = 94.94 dne (status −1" in out
        assert "počet nakažených je záporný od t = 38.32 dne" in out    # výstup 4 body/krok
        assert "z t = 41.76 na 51.89 dne: délka kroku 10.13 dne, a·h = 4.46" in out
        assert "Kroky solve_ivp v úseku β(t) = 0: 17 kroků" in out

    @student_task
    def test_extinction(self, quiet, capsys, tmp_path: Path) -> None:
        out = run_phase(app.phase_sirs_seasonal, load("extinction_import"), capsys, tmp_path)
        assert "vymření (I = 0) v t = 0.1, 299.5, 664.5" in out
        assert "169.64 (78), 137.35 (81)" in out

    @student_task
    def test_seirs(self, quiet, capsys, tmp_path: Path) -> None:
        out = run_phase(app.phase_seirs, load(), capsys, tmp_path)
        assert "R0 = r·N/a = 34.930140" in out
        assert "Endemický rovnovážný stav: S = 21.8436, E = 21.4828, I = 75.1898, " \
               "R = 644.4838" in out

    @student_task
    def test_seirs_below_threshold(self, quiet, capsys, tmp_path: Path) -> None:
        # r = 0,00005: R0 = r·N/a = 0,801 < 1 (pod prahem), endemický stav neexistuje.
        cfg = load()
        cfg = replace(cfg, seirs=replace(cfg.seirs, r=0.00005))
        out = run_phase(app.phase_seirs, cfg, capsys, tmp_path)
        assert "R0 = r·N/a = 0.801150" in out
        assert "Endemický rovnovážný stav neexistuje" in out
        assert "Endemický rovnovážný stav:" not in out

    @student_task
    def test_automaton(self, quiet, capsys, tmp_path: Path) -> None:
        # Statistika přes 3 běhy (seedy 1–3) místo 30 kvůli době běhu.
        out = run_phase(app.phase_automaton, load(), capsys, tmp_path)
        assert "Osob ve městech: A 416, B 402, C 408; celkem včetně okolí a silnic 1408" in out
        assert "B v kroku 75, C v kroku 53; skončila v kroku 150" in out
        assert "nákazu prodělalo 1268 z 1408 osob (90.1 %)" in out
        assert "Statistika přes 3 běhů (seed 1 až 3)" in out
