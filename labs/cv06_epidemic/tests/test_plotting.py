# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 6
Soubor  : tests/test_plotting.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy výstupů běhu a grafů (D77): název podadresáře output/<experiment>/, uložená
    konfigurace a meze os. Každý vykreslený průběh, který nediverguje, leží celý v grafu
    a určuje meze: časová osa pokrývá celý vykreslený interval, ve fázové rovině a v grafu
    statistiky automatu mají okraj obě osy; logaritmická osa se posuzuje v řádech (nulové
    hodnoty po vymření se nekreslí). Poznámku „(mimo rozsah)“ smí mít jen průběh vlastního
    integrátoru, který diverguje nebo překročí rozsah přesného řešení o víc než 100 % jeho
    šířky (D78); v konfiguracích v configs/ žádný, v záměrně nestabilním případě (Eulerova
    metoda, h = 5 dní) právě průběhy vyjmenované v EXPECTED_OUT_OF_RANGE.
    Meze os se ověří pro základní konfiguraci a všechny experimenty s DummyIntegrator,
    tedy nezávisle na stavu integrators.py. Kvůli době běhu se každá fáze spustí jen pro
    konfigurace, které se liší v sekcích, jež fáze čte (PHASE_SECTIONS; test ověřuje, že
    fáze jiné sekce nečte), řešení solve_ivp se mezi testy sdílí, modely SIRS a sezónní
    se simulují 3 roky místo 10 a statistika automatu se počítá ze 3 běhů místo 30
    (conftest.py). Všechny grafy celých běhů se prohlížejí v ověření (docs/wp_log/WP-3.6).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from conftest import DummyIntegrator, cached_reference, shorten
from epidemic import app, plotting
from epidemic.config import load_config
from epidemic.output import BASE_RUN, CONFIG_NAME, prepare_run_dir, run_name, save_config
from epidemic.plotting import OUT_OF_RANGE
import main as entry

matplotlib.use("Agg")  # grafy v testech se nezobrazují

CONFIGS = [None, *sorted((entry.HERE / "configs").glob("experiment_*.yaml"))]
TOL = 1e-9
SLACK = 1.3       # rozsah osy smí být nejvýš o 30 % větší než rozsah dat (okraje 2 × 5 %)
TIME_LABELS = {"", "t [den]", "krok"}     # popisky časové osy x (prázdný: sdílená osa)
PHASE_SECTIONS: dict[Callable, frozenset[str]] = {
    app.phase_sir: frozenset({"solver", "reference", "sir", "plotting"}),
    app.phase_sir_analysis: frozenset({"sir", "plotting"}),
    app.phase_sirs: frozenset({"solver", "reference", "sirs", "plotting"}),
    app.phase_sirs_seasonal: frozenset({"solver", "reference", "seasonal", "plotting"}),
    app.phase_seirs: frozenset({"solver", "reference", "seirs", "plotting"}),
    app.phase_automaton: frozenset({"automaton", "plotting"}),
}
ODE_PHASES = (app.phase_sir, app.phase_sirs, app.phase_sirs_seasonal, app.phase_seirs)
# Záměrně nestabilní případ: Eulerova metoda s krokem 5 dní (a·h = 2,2 > 2 u modelů SIR,
# SIRS a sezónního, kmity rostou a přetečou); solve_ivp je přesný.
UNSTABLE = "solver:\n  method: euler\n  h: 5.0\n"
STATES = ("S (náchylní)", "I (nakažení)", "R (vyřazení)")
LOG_TITLE = "Počet nakažených (logaritmické měřítko; čárkovaně 1 osoba)"
EXPECTED_OUT_OF_RANGE = {
    *(("cv06_sir", "Model SIR", s) for s in STATES),
    *(("cv06_sirs", title, s) for s in STATES
      for title in ("Model SIRS", "Model SIRS: prvních 365 dní")),
    *(("cv06_sirs_sezonni", "Model SIRS se sezónním přenosem", s) for s in STATES),
    ("cv06_sirs_sezonni", LOG_TITLE, "I (nakažení)"),
    *(("cv06_seirs", "Model SEIRS", s) for s in (*STATES, "E (v inkubační době)")),
}


def case_id(case: Path | None) -> str:
    return "base" if case is None else case.stem


def load(overlay: Path | None):
    return load_config(*entry.CONFIG_FILES, *([overlay] if overlay else []))


def phase_key(cfg, phase: Callable) -> str:
    """Sekce čtené fází; s DummyIntegrator rozhoduje ze sekce solver jen krok h."""
    return repr([cfg.solver.h if section == "solver" else getattr(cfg, section)
                 for section in sorted(PHASE_SECTIONS[phase])])


def phase_cases(phase: Callable) -> list[Path | None]:
    """Konfigurace, které se liší v sekcích čtených fází (první z každé skupiny)."""
    seen, cases = set(), []
    for case in CONFIGS:
        key = phase_key(load(case), phase)
        if key not in seen:
            seen.add(key)
            cases.append(case)
    return cases


PHASE_CASES = [pytest.param(phase, case, id=f"{phase.__name__}-{case_id(case)}")
               for phase in PHASE_SECTIONS for case in phase_cases(phase)]


class RecordingConfig:
    """Obal konfigurace, který zaznamená čtené sekce (atributy nejvyšší úrovně)."""

    def __init__(self, cfg) -> None:
        self._cfg, self.sections = cfg, set()

    def __getattr__(self, name: str):
        self.sections.add(name)
        return getattr(self._cfg, name)


def own_integrator_works(method: str) -> bool:
    """Vlastní integrátor (integrators.py) zadané metody je doplněný a lze ho použít."""
    try:
        app.load_integrator(method).solve(lambda t, y: -y, (0.0, 0.1), np.ones(1), 0.05)
    except NotImplementedError:
        return False
    return True


@pytest.fixture
def figures(monkeypatch) -> list[tuple[str, plt.Figure]]:
    """Místo uložení a zobrazení grafy sbírá; po testu je zavře. Řešení solve_ivp se
    sdílí mezi testy (vyrovnávací paměť v conftest.py)."""
    collected: list[tuple[str, plt.Figure]] = []
    monkeypatch.setattr(plotting, "finish_figure",
                        lambda fig, plot_cfg, out_dir, name: collected.append((name, fig)))
    monkeypatch.setattr(app, "simulate_reference", cached_reference(app.simulate_reference))
    yield collected
    for _, fig in collected:
        plt.close(fig)


def data_lines(ax: plt.Axes) -> list[matplotlib.lines.Line2D]:
    return [line for line in ax.get_lines() if line.get_gid() != plotting.GUIDE]


def check_range(name: str, axis: str, lim: tuple[float, float], data: np.ndarray,
                margin: bool) -> None:
    """Data leží celá v mezích osy a osa není výrazně širší než data."""
    lo, hi = lim
    assert lo <= data.min() + TOL and hi >= data.max() - TOL, \
        f"{name}: data {data.min():g} … {data.max():g} přesahují meze osy {axis} {lo:g} … {hi:g}"
    width = data.max() - data.min()
    if not margin:      # časová osa: celý vykreslený interval, bez přidaného okraje
        assert lo >= data.min() - 0.02 * width and hi <= data.max() + 0.02 * width, \
            f"{name}: osa {axis} je širší než data"
        return
    limit = SLACK * width if width > 0 else 0.11 * (abs(data.max()) or 1.0)
    assert hi - lo <= limit + TOL, \
        f"{name}: osa {axis} {lo:g} … {hi:g} je výrazně širší než data " \
        f"{data.min():g} … {data.max():g}"


def y_values(ln: matplotlib.lines.Line2D, log: bool) -> np.ndarray:
    """Hodnoty y čáry; na logaritmické ose kladné hodnoty v řádech (nuly se nekreslí)."""
    y = np.asarray(ln.get_ydata(), dtype=float)
    return np.log10(y[y > 0]) if log else y


def check_axes(name: str, ax: plt.Axes) -> None:
    """Ověří meze jedné osy grafu podle pravidel D77; osa bez čar (snímky automatu) se
    přeskočí. Fázová rovina a graf statistiky se poznají podle popisku osy x."""
    lines = data_lines(ax)
    if not lines:
        return
    phase = ax.get_xlabel() not in TIME_LABELS
    log = ax.get_yscale() == "log"
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    if log:
        y0, y1 = np.log10(y0), np.log10(y1)
    inside = [ln for ln in lines if OUT_OF_RANGE not in str(ln.get_label())]
    for ln in lines:
        if ln in inside:
            continue
        y = np.asarray(ln.get_ydata(), dtype=float)
        bad = not np.all(np.isfinite(y)) or (log and np.any(y < 0))
        values = y_values(ln, log)
        assert bad or values.min() < y0 or values.max() > y1, \
            f"{name}: {ln.get_label()} je v rozsahu, a přesto má poznámku"
    if not inside:      # divergují všechny průběhy osy: meze z přesného řešení
        return
    for ln in inside:
        for values in (ln.get_xdata(), ln.get_ydata()):
            values = np.asarray(values, dtype=float)
            assert np.all(np.isfinite(values)), f"{name}: {ln.get_label()} má neplatné hodnoty"
        if log:
            assert np.all(np.asarray(ln.get_ydata()) >= 0), \
                f"{name}: {ln.get_label()} má na logaritmické ose záporné hodnoty"
    if phase:
        xs = np.concatenate([np.asarray(ln.get_xdata(), dtype=float) for ln in inside])
    else:
        xs = np.concatenate([np.asarray(ln.get_xdata(), dtype=float) for ln in lines])
        xs = xs[np.isfinite(xs)]
    ys = np.concatenate([y_values(ln, log) for ln in inside])
    check_range(name, "x", (x0, x1), xs, margin=phase)
    check_range(name, "y", (y0, y1), ys, margin=True)


def collect(figures: list[tuple[str, plt.Figure]]) -> tuple[set, set]:
    """Ověří meze všech os sebraných grafů; vrátí vykreslené a označené průběhy
    jako (graf, titulek osy, popisek bez poznámky)."""
    drawn, flagged = set(), set()
    for name, fig in figures:
        for ax in fig.axes:
            check_axes(f"{name} / {ax.get_title()}", ax)
            for ln in data_lines(ax):
                label = str(ln.get_label())
                key = (name, ax.get_title(), label.removesuffix(OUT_OF_RANGE).split(", ")[0])
                drawn.add(key)
                if OUT_OF_RANGE in label:
                    flagged.add(key)
    return drawn, flagged


class TestRunOutput:
    def test_run_name(self) -> None:
        assert run_name([]) == BASE_RUN == "base"
        assert run_name([Path("configs/experiment_step_1.yaml")]) == "experiment_step_1"
        assert run_name([Path("/jinde/vlastni.yaml")]) == "vlastni"
        assert run_name([Path("a.yaml"), Path("b-2.yaml")]) == "a+b-2"

    @pytest.mark.parametrize("name", ["...yaml", "..yaml", ".skryty.yaml", "můj.yaml",
                                      "a b.yaml", ".yaml"])
    def test_run_name_rejects_unsafe(self, name: str) -> None:
        with pytest.raises(ValueError, match="output/"):
            run_name([Path(name)])

    def test_prepare_rejects_escape(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="mimo output/"):
            prepare_run_dir(tmp_path / "output", "..")
        assert not (tmp_path / "output").exists()

    def test_prepare_removes_previous_run(self, tmp_path: Path) -> None:
        old = tmp_path / "base"
        old.mkdir()
        for name in ("cv06_stary.png", CONFIG_NAME, "poznamka.txt"):
            (old / name).write_text("x", encoding="utf-8")
        out_dir = prepare_run_dir(tmp_path, "base")
        assert out_dir == old
        assert sorted(p.name for p in out_dir.iterdir()) == ["poznamka.txt"]

    @pytest.mark.parametrize("overlay", CONFIGS, ids=case_id)
    def test_saved_config_loads_back(self, overlay: Path | None, tmp_path: Path) -> None:
        cfg = load(overlay)
        save_config(cfg, tmp_path / CONFIG_NAME)
        assert load_config(tmp_path / CONFIG_NAME) == cfg

    def test_tests_do_not_write_to_lab(self) -> None:
        assert entry.OUTPUT_ROOT != entry.HERE / "output"

    def test_figure_saved_to_run_dir(self, tmp_path: Path) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0])
        plotting.finish_figure(fig, load(None).plotting, tmp_path / "base", "cv06_test")
        assert (tmp_path / "base" / "cv06_test.png").is_file()


class TestFitAxes:
    def test_diverging_fixed_step_is_clipped(self) -> None:
        # Práh D78: průběh nad referencí o 80 % šířky jejího rozsahu poznámku nemá a určuje
        # meze, průběh o 150 % a neplatný průběh ji mají.
        t = np.linspace(0.0, 10.0, 101)
        ref = 100 + 20 * np.sin(t)                          # rozsah 80–120, šířka 40
        fig, ax = plt.subplots()
        lines = ax.plot(t, ref + 32, label="RK4")
        lines += ax.plot(t, ref + 60, label="Euler")
        lines += ax.plot(t, np.where(t > 5, np.inf, ref), label="Euler 2")
        plotting.fit_axes(ax, lines, [(t, ref)])
        assert [ln.get_label() for ln in ax.get_lines()] == \
            ["RK4", "Euler (mimo rozsah)", "Euler 2 (mimo rozsah)"]
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_log_axis(self) -> None:
        # Logaritmická osa: rozsah v řádech (1e-20 … 1e2, šířka 22 řádů); průběh s nulami
        # (vymření) poznámku nemá, záporný průběh a průběh o 30 řádů níž ji mají.
        t = np.linspace(0.0, 10.0, 101)
        ref = 10.0 ** (2 - 22 * np.abs(np.sin(t / 3)))
        fig, ax = plt.subplots()
        ax.set_yscale("log")
        lines = ax.plot(t, np.where(t > 8, 0.0, ref), label="RK4")
        lines += ax.plot(t, ref - 1e-3, label="Euler")
        lines += ax.plot(t, ref * 1e-30, label="RK2")
        plotting.fit_axes(ax, lines, [(t, ref)])
        assert [ln.get_label() for ln in ax.get_lines()] == \
            ["RK4", "Euler (mimo rozsah)", "RK2 (mimo rozsah)"]
        lo, hi = np.log10(ax.get_ylim())
        assert (lo, hi) == pytest.approx((-20 - 1.1, 2 + 1.1), abs=0.05)
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_reference_does_not_set_limits(self) -> None:
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        lines = ax.plot(t, 100 + 10 * t, label="RK4")
        plotting.fit_axes(ax, lines, [(t, 50 + 100 * t)])
        assert ax.get_ylim() == pytest.approx((99.5, 110.5))
        plt.close(fig)

    def test_all_diverging_uses_reference(self) -> None:
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        lines = ax.plot(t, 1e6 * np.exp(10 * t), label="Euler")
        plotting.fit_axes(ax, lines, [(t, 100 + 10 * t)])
        assert ax.get_ylim() == pytest.approx((99.5, 110.5))
        assert ax.get_lines()[0].get_label() == "Euler (mimo rozsah)"
        plt.close(fig)

    def test_guide_and_phase(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([10.0, 20.0], [5.0, 15.0], label="a")
        ax.axhline(1000.0, gid=plotting.GUIDE)
        plotting.fit_axes(ax, phase=True)
        assert ax.get_ylim() == pytest.approx((4.5, 15.5))
        assert ax.get_xlim() == pytest.approx((9.5, 20.5))
        plt.close(fig)


class TestAxisLimits:
    def test_phases_with_figures(self) -> None:
        assert set(PHASE_SECTIONS) == set(app.PHASES)

    @pytest.mark.parametrize("phase, case", PHASE_CASES)
    def test_all_figures(self, phase: Callable, case: Path | None, figures, monkeypatch,
                         tmp_path: Path, capsys) -> None:
        # S DummyIntegrator (přesné řešení na mřížce kroku): průběhy leží celé v osách
        # a žádný nemá poznámku „(mimo rozsah)“.
        monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
        recording = RecordingConfig(shorten(load(case)))
        try:
            phase(recording, tmp_path)
            unfinished = "Úkol:" in capsys.readouterr().out
        except NotImplementedError:
            unfinished = True       # nedoplněný studentský úkol: graf fáze chybí
        assert recording.sections <= PHASE_SECTIONS[phase], \
            f"Fáze čte i sekce {sorted(recording.sections - PHASE_SECTIONS[phase])}; " \
            "doplňte je do PHASE_SECTIONS."
        assert figures or unfinished, "fáze nevykreslila žádný graf a neohlásila úkol"
        _, flagged = collect(figures)
        assert not flagged, f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}."

    @pytest.mark.parametrize("case", ["method_euler", "step_1", "unstable"])
    def test_own_integrator(self, case: str, figures, tmp_path: Path, capsys) -> None:
        # Vlastní integrátor: v experimentech method_euler a step_1 žádná poznámka,
        # v nestabilním případě (Euler, h = 5 dní) právě EXPECTED_OUT_OF_RANGE.
        if case == "unstable":
            overlay = tmp_path / "unstable.yaml"
            overlay.write_text(UNSTABLE, encoding="utf-8")
        else:
            overlay = entry.HERE / "configs" / f"experiment_{case}.yaml"
        cfg = shorten(load(overlay))
        works = own_integrator_works(cfg.solver.method)
        with np.errstate(over="ignore", invalid="ignore"):
            for phase in ODE_PHASES:
                try:
                    phase(cfg, tmp_path)
                except NotImplementedError:
                    pass
        drawn, flagged = collect(figures)
        unfinished = "Úkol:" in capsys.readouterr().out     # výstup lze přečíst jen jednou
        expected = EXPECTED_OUT_OF_RANGE if case == "unstable" and works else set()
        assert expected <= drawn or not works or unfinished
        assert flagged <= expected and (flagged == expected or unfinished), (
            f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}, očekáváno {sorted(expected)}. "
            "Průběh vlastního integrátoru, který překročí rozsah přesného řešení, svědčí "
            "o chybě v pravé straně modelu nebo v integrátoru.")
