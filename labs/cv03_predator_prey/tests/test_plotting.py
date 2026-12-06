# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 3
Soubor  : tests/test_plotting.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy výstupů běhu a grafů (D77): název podadresáře output/<experiment>/, uložená
    konfigurace a meze os. Každý vykreslený průběh, který nediverguje, leží celý v grafu
    a určuje meze: časová osa pokrývá celý vykreslený interval, ve fázovém a Cobweb
    diagramu leží celé smyčky v obou osách. Poznámku „(mimo rozsah)“ smí mít jen průběh
    metody s pevným krokem, který diverguje nebo se výrazně odchýlí od přesného řešení
    (překročí jeho rozsah o víc než 100 % šířky); v konfiguracích v configs/ právě
    průběhy vyjmenované v EXPECTED_OUT_OF_RANGE.
    Meze os se ověří pro základní konfiguraci a všechny experimenty s DummyIntegrator,
    tedy nezávisle na stavu integrators.py. Fáze srovnání metod, jediná, kde se průběhy
    metod s pevným krokem odchylují, se navíc vykreslí s vlastním integrátorem (metody,
    které ještě nejsou doplněné, nahradí DummyIntegrator). Kvůli době běhu se každá fáze
    spustí jen pro konfigurace, které se liší v sekcích, jež fáze čte (PHASE_SECTIONS;
    test ověřuje, že fáze jiné sekce nečte).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from conftest import DummyIntegrator
from predator_prey import app, plotting
from predator_prey.config import load_config
from predator_prey.output import BASE_RUN, CONFIG_NAME, prepare_run_dir, run_name, save_config
from predator_prey.plotting import OUT_OF_RANGE
import main as entry

matplotlib.use("Agg")  # grafy v testech se nezobrazují

CONFIGS = [None, *sorted((entry.HERE / "configs").glob("experiment_*.yaml"))]
TOL = 1e-9
SLACK = 1.3       # rozsah osy smí být nejvýš o 30 % větší než rozsah dat (okraje 2 × 5 %)
TIME_LABELS = {"", "t [roky]", "Iterace [–]"}   # popisky časové osy x (prázdný: sdílená osa)
# Sekce konfigurace, které čtou fáze kreslící grafy; fáze rovnovážných stavů graf nekreslí.
PHASE_SECTIONS: dict[Callable, frozenset[str]] = {
    app.phase_compare: frozenset({"solver", "model", "reference", "time", "output",
                                  "plotting"}),
    app.phase_sweep: frozenset({"sweep", "model", "time", "plotting"}),
    app.phase_three_species: frozenset({"three_species", "reference", "variant_a",
                                        "variant_b", "plotting"}),
    app.phase_automaton: frozenset({"automaton", "output", "plotting"}),
}
TIME_COURSES, PHASE_PLOT, COBWEB = "cv03_casove_prubehy", "cv03_fazovy_diagram", "cv03_cobweb"
# Průběhy, které s vlastním integrátorem mají poznámku „(mimo rozsah)“: (graf, titulek osy,
# popisek bez poznámky, metoda). Eulerova metoda s krokem 0,5 roku překročí rozsah přesného
# řešení o 382 % (kořist; dravec v časovém průběhu o 5 %, ten poznámku nemá), s krokem 1 rok
# přeteče. Spirála Eulerovy metody s výchozím krokem 0,1 roku (46 %) poznámku nemá:
# experiment ji ukazuje. Ve všech ostatních konfiguracích a s DummyIntegrator žádný.
EXPECTED_OUT_OF_RANGE = {
    "experiment_step_0_5": {
        (TIME_COURSES, "Populace: Eulerova metoda (h = 0,5 roku)", "Kořist P", "euler"),
        (PHASE_PLOT, "Fázový diagram", "Eulerova metoda (h = 0,5 roku)", "euler"),
        (COBWEB, "Cobweb diagram: kořist P", "Eulerova metoda (h = 0,5 roku)", "euler"),
        (COBWEB, "Cobweb diagram: dravec Q", "Eulerova metoda (h = 0,5 roku)", "euler"),
    },
    "experiment_step_1": {
        (TIME_COURSES, "Populace: Eulerova metoda (h = 1 rok)", "Kořist P", "euler"),
        (TIME_COURSES, "Populace: Eulerova metoda (h = 1 rok)", "Dravec Q", "euler"),
        (PHASE_PLOT, "Fázový diagram", "Eulerova metoda (h = 1 rok)", "euler"),
        (COBWEB, "Cobweb diagram: kořist P", "Eulerova metoda (h = 1 rok)", "euler"),
        (COBWEB, "Cobweb diagram: dravec Q", "Eulerova metoda (h = 1 rok)", "euler"),
    },
}


def case_id(case: Path | None) -> str:
    return "base" if case is None else case.stem


def load(overlay: Path | None):
    return load_config(*entry.CONFIG_FILES, *([overlay] if overlay else []))


def phase_cases(phase: Callable) -> list[Path | None]:
    """Konfigurace, které se liší v sekcích čtených fází (první z každé skupiny)."""
    seen, cases = set(), []
    for case in CONFIGS:
        cfg = load(case)
        key = repr([getattr(cfg, section) for section in sorted(PHASE_SECTIONS[phase])])
        if key not in seen:
            seen.add(key)
            cases.append(case)
    return cases


# Případy testu s DummyIntegrator. Srovnání metod pokrývá test s vlastním integrátorem
# (nedoplněné metody v něm nahradí DummyIntegrator). Trojdruhový model s referencí jako
# v Simulinku (max_step 0,01 roku, 2 × 50 000 kroků RK45) trvá 6,5 s a do limitu 30 s
# pro testy cvičení se nevejde; jeho grafy měří docs/wp_log/WP-3.7/probe_axes.py.
SLOW = {(app.phase_three_species, "experiment_simulink_solver")}
PHASE_CASES = [pytest.param(phase, case, id=f"{phase.__name__}-{case_id(case)}")
               for phase in PHASE_SECTIONS if phase is not app.phase_compare
               for case in phase_cases(phase) if (phase, case_id(case)) not in SLOW]
COMPARE_CASES = phase_cases(app.phase_compare)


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
    """Místo uložení a zobrazení grafy sbírá; po testu je zavře. Fáze bez grafu
    (rovnovážné stavy v trojdruhovém modelu) se v testech mezí os nevypisuje."""
    collected: list[tuple[str, plt.Figure]] = []
    monkeypatch.setattr(plotting, "finish_figure",
                        lambda fig, plot_cfg, out_dir, name: collected.append((name, fig)))
    monkeypatch.setattr(app, "report_equilibria", lambda *args, **kwargs: None)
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


def check_axes(name: str, ax: plt.Axes) -> None:
    """Ověří meze jedné osy grafu podle pravidel D77; osa bez čar (obraz automatu) se
    přeskočí. Fázový a Cobweb diagram se poznají podle popisku osy x."""
    lines = data_lines(ax)
    if not lines:
        return
    phase = ax.get_xlabel() not in TIME_LABELS
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    inside = [ln for ln in lines if OUT_OF_RANGE not in str(ln.get_label())]
    for ln in lines:
        if ln in inside:
            continue
        x = np.asarray(ln.get_xdata(), dtype=float)
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert (not np.all(np.isfinite(y)) or y.min() < y0 or y.max() > y1
                or phase and (not np.all(np.isfinite(x)) or x.min() < x0 or x.max() > x1)), \
            f"{name}: {ln.get_label()} je v rozsahu, a přesto má poznámku"
    if not inside:      # divergují všechny průběhy osy: meze z přesného řešení
        return
    for ln in inside:
        for values in (ln.get_xdata(), ln.get_ydata()):
            assert np.all(np.isfinite(np.asarray(values, dtype=float))), \
                f"{name}: {ln.get_label()} má neplatné hodnoty"
    if phase:
        xs = np.concatenate([np.asarray(ln.get_xdata(), dtype=float) for ln in inside])
    else:
        xs = np.concatenate([np.asarray(ln.get_xdata(), dtype=float) for ln in lines])
        xs = xs[np.isfinite(xs)]
    ys = np.concatenate([np.asarray(ln.get_ydata(), dtype=float) for ln in inside])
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
                key = (name, ax.get_title(), label.removesuffix(OUT_OF_RANGE))
                drawn.add(key)
                if OUT_OF_RANGE in label:
                    flagged.add(key)
    return drawn, flagged


class TestRunOutput:
    def test_run_name(self) -> None:
        assert run_name([]) == BASE_RUN == "base"
        assert run_name([Path("configs/experiment_step_0_5.yaml")]) == "experiment_step_0_5"
        assert run_name([Path("/jinde/vlastni.yaml")]) == "vlastni"
        assert run_name([Path("a.yaml"), Path("b-2.yaml")]) == "a+b-2"

    @pytest.mark.parametrize("name", ["...yaml", "..yaml", ".skryty.yaml", "můj.yaml",
                                      "a b.yaml", ".yaml"])
    def test_run_name_rejects_unsafe(self, name: str) -> None:
        # Název podadresáře nesmí vést mimo output/ ani být skrytý (stem „..“, „.“, „.x“).
        with pytest.raises(ValueError, match="output/"):
            run_name([Path(name)])

    def test_prepare_rejects_escape(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="mimo output/"):
            prepare_run_dir(tmp_path / "output", "..")
        assert not (tmp_path / "output").exists()

    def test_main_rejects_unsafe_overlay(self, tmp_path: Path, capsys) -> None:
        overlay = tmp_path / "...yaml"
        overlay.write_text("solver:\n  h: 0.5\n", encoding="utf-8")
        before = sorted(entry.HERE.iterdir())
        assert entry.main([str(overlay)]) == 1
        assert "Chyba konfigurace" in capsys.readouterr().out
        assert sorted(entry.HERE.iterdir()) == before
        assert not (tmp_path / "output").exists()

    def test_prepare_removes_previous_run(self, tmp_path: Path) -> None:
        old = tmp_path / "base"
        old.mkdir()
        for name in ("cv03_stary.png", CONFIG_NAME, "poznamka.txt"):
            (old / name).write_text("x", encoding="utf-8")
        out_dir = prepare_run_dir(tmp_path, "base")
        assert out_dir == old
        assert sorted(p.name for p in out_dir.iterdir()) == ["poznamka.txt"]

    @pytest.mark.parametrize("overlay", CONFIGS, ids=case_id)
    def test_saved_config_loads_back(self, overlay: Path | None, tmp_path: Path) -> None:
        cfg = load(overlay)
        save_config(cfg, tmp_path / CONFIG_NAME)
        assert load_config(tmp_path / CONFIG_NAME) == cfg

    def test_main_saves_run(self, tmp_path: Path, capsys, monkeypatch) -> None:
        # main.py uloží sloučenou konfiguraci experimentu do output/<název experimentu>/
        # (v testech v dočasném adresáři) a ohlásí to. Kvůli době běhu jen fáze automatu;
        # celý běh main.py ověřují testy v test_config.py.
        monkeypatch.setattr(entry, "PHASES", (app.phase_automaton,))
        overlay = CONFIGS[-1]
        assert entry.main([str(overlay)]) == 0
        out_dir = tmp_path / "output" / overlay.stem
        assert f"Grafy uloženy do output/{overlay.stem}/" in capsys.readouterr().out
        assert load_config(out_dir / CONFIG_NAME) == load(overlay) != load(None)

    def test_save_false_writes_nothing(self, tmp_path: Path, capsys, monkeypatch) -> None:
        monkeypatch.setattr(entry, "PHASES", (app.phase_automaton,))
        overlay = tmp_path / "bez_ukladani.yaml"
        overlay.write_text("plotting:\n  save: false\n", encoding="utf-8")
        assert entry.main([str(overlay)]) == 0
        assert "Grafy uloženy" not in capsys.readouterr().out
        assert not (tmp_path / "output").exists()

    def test_tests_do_not_write_to_lab(self) -> None:
        # Pojistka z conftest.py: main.py v testech ukládá do dočasného adresáře.
        assert entry.OUTPUT_ROOT != entry.HERE / "output"

    def test_figure_saved_to_run_dir(self, tmp_path: Path) -> None:
        cfg = load(None)
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0])
        plotting.finish_figure(fig, cfg.plotting, tmp_path / "base", "cv03_test")
        assert (tmp_path / "base" / "cv03_test.png").is_file()


class TestFitAxes:
    def test_diverging_fixed_step_is_clipped(self) -> None:
        # Časový průběh: přesné řešení (nevykreslené) rozhoduje o divergenci, meze dají
        # průběhy, které nedivergují.
        t = np.linspace(0.0, 10.0, 101)
        ref = 50 + 20 * np.sin(t)                               # rozsah 30–70, šířka 40
        fig, ax = plt.subplots()
        ax.plot(t, ref, label="solve_ivp")
        fixed = ax.plot(t, ref + 10, label="RK2")                  # 25 % šířky nad rozsahem
        fixed += ax.plot(t, ref * np.exp(t), label="Euler")
        fixed += ax.plot(t, np.where(t > 5, np.inf, ref), label="RK4")
        plotting.fit_axes(ax, fixed, [(t, ref)])
        assert ax.get_xlim() == (0.0, 10.0)
        lo, hi = ref.min(), ref.max() + 10
        assert ax.get_ylim() == pytest.approx((lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)))
        assert [ln.get_label() for ln in ax.get_lines()] == \
            ["solve_ivp", "RK2", "Euler (mimo rozsah)", "RK4 (mimo rozsah)"]
        check_axes("syntetický graf", ax)
        plt.close(fig)

    @pytest.mark.parametrize("axis", ["x", "y"])
    @pytest.mark.parametrize("excess, flagged", [(0.6, False), (1.5, True)])
    def test_phase_threshold(self, axis: str, excess: float, flagged: bool) -> None:
        # Fázový diagram: divergence se posuzuje v obou osách (práh 100 % šířky rozsahu
        # přesného řešení v dané ose) a celá smyčka, která nediverguje, určuje obě meze
        # s okrajem 5 %.
        phi = np.linspace(0.0, 2 * np.pi, 201)
        px, py = 100 + 50 * np.cos(phi), 20 + 10 * np.sin(phi)     # šířky 100 a 20
        shift = (excess * 100, 0.0) if axis == "x" else (0.0, excess * 20)
        fig, ax = plt.subplots()
        ax.plot(px, py, "--", label="solve_ivp")
        fixed = ax.plot(px + shift[0], py + shift[1], label="Euler")
        ax.plot(100, 20, "k+", label="Rovnovážný stav")
        plotting.fit_axes(ax, fixed, [(px, py)], phase=True)
        assert ax.get_lines()[1].get_label() == "Euler" + (OUT_OF_RANGE if flagged else "")
        x_hi = 150 + (0 if flagged else shift[0])
        y_hi = 30 + (0 if flagged else shift[1])
        assert ax.get_xlim() == pytest.approx((50 - 0.05 * (x_hi - 50), x_hi + 0.05 * (x_hi - 50)))
        assert ax.get_ylim() == pytest.approx((10 - 0.05 * (y_hi - 10), y_hi + 0.05 * (y_hi - 10)))
        ax.set_xlabel("Kořist P [–]")
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_phase_all_diverging_uses_reference(self) -> None:
        phi = np.linspace(0.0, 2 * np.pi, 201)
        px, py = 100 + 50 * np.cos(phi), 20 + 10 * np.sin(phi)
        fig, ax = plt.subplots()
        fixed = ax.plot(px * np.exp(phi), py, label="Euler")
        plotting.fit_axes(ax, fixed, [(px, py)], phase=True)
        assert ax.get_xlim() == pytest.approx((45.0, 155.0))
        assert ax.get_ylim() == pytest.approx((9.0, 31.0))
        assert ax.get_lines()[0].get_label() == "Euler" + OUT_OF_RANGE
        plt.close(fig)

    def test_reference_does_not_set_limits(self) -> None:
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        fixed = ax.plot(t, 10 + 10 * t, label="RK4")
        plotting.fit_axes(ax, fixed, [(t, -50 + 200 * t)])
        assert ax.get_ylim() == pytest.approx((9.5, 20.5))
        plt.close(fig)

    def test_guide_and_constant_data(self) -> None:
        # Pomocná čára (gid GUIDE) meze neurčuje; konstantní průběh dostane okraj 5 %.
        fig, ax = plt.subplots()
        ax.plot([0.0, 10.0], [40.0, 40.0], label="Ovce")
        ax.axhline(1000.0, gid=plotting.GUIDE)
        plotting.fit_axes(ax)
        assert ax.get_ylim() == pytest.approx((38.0, 42.0))
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_cobweb_uses_exact(self, figures, tmp_path: Path) -> None:
        # Cobweb diagram předá funkci fit_axes rozsah přesného řešení dané veličiny pro
        # obě osy: divergující metoda s konečnými hodnotami se ořízne, ostatní ne.
        cfg = load(None)
        t = np.linspace(0.0, 10.0, 101)
        exact = np.column_stack([50 + 20 * np.sin(t), 20 + 5 * np.cos(t)])
        series = {"euler": (t, exact * np.exp(t)[:, None]), "rk4": (t, exact)}
        labels = {"euler": "Euler", "rk4": "RK4"}
        plotting.plot_cobweb(cfg.plotting, tmp_path, series, labels, (t, exact))
        (name, fig), = figures
        assert name == COBWEB
        for ax, col in zip(fig.axes, (0, 1)):
            assert [str(ln.get_label()) for ln in ax.get_lines()] == \
                ["Euler" + OUT_OF_RANGE, "RK4"]
            lo, hi = exact[:-1, col].min(), exact[:-1, col].max()
            assert ax.get_xlim() == pytest.approx((lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)))
            check_axes(name, ax)


class TestAxisLimits:
    def test_expected_cases_exist(self) -> None:
        assert set(EXPECTED_OUT_OF_RANGE) <= {case_id(c) for c in COMPARE_CASES}

    def test_phases_with_figures(self, figures, monkeypatch, tmp_path: Path) -> None:
        # Grafy kreslí právě fáze v PHASE_SECTIONS; fáze rovnovážných stavů žádný.
        assert set(PHASE_SECTIONS) | {app.phase_equilibria} == set(app.PHASES)
        try:
            app.phase_equilibria(load(None), tmp_path)
        except NotImplementedError:
            pass        # nedoplněný studentský úkol
        assert not figures

    @pytest.mark.parametrize("phase, case", PHASE_CASES)
    def test_all_figures(self, phase: Callable, case: Path | None, figures, monkeypatch,
                         tmp_path: Path, capsys) -> None:
        # S DummyIntegrator (přesné řešení na mřížce kroku): průběhy leží celé v osách
        # a žádný nemá poznámku „(mimo rozsah)“. Fáze čte jen sekce z PHASE_SECTIONS, takže
        # konfigurace, které se v nich neliší, dají stejné grafy.
        monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
        cfg = RecordingConfig(load(case))
        try:
            phase(cfg, tmp_path)
            unfinished = "Úkol:" in capsys.readouterr().out
        except NotImplementedError:
            unfinished = True       # nedoplněný studentský úkol: graf fáze chybí
        assert cfg.sections <= PHASE_SECTIONS[phase], \
            f"Fáze čte i sekce {sorted(cfg.sections - PHASE_SECTIONS[phase])}; doplňte je " \
            "do PHASE_SECTIONS."
        assert figures or unfinished, "fáze nevykreslila žádný graf a neohlásila úkol"
        _, flagged = collect(figures)
        assert not flagged, f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}."

    @pytest.mark.parametrize("case", COMPARE_CASES, ids=case_id)
    def test_compare_own_integrator(self, case: Path | None, figures, monkeypatch,
                                    tmp_path: Path, capsys) -> None:
        # Srovnání metod s vlastním integrátorem: průběhy bez poznámky leží celé v osách,
        # poznámku mají právě vyjmenované průběhy. Metody, které ještě nejsou doplněné,
        # nahradí DummyIntegrator; jejich průběhy se v očekávání vynechají.
        cfg = load(case)
        works = {m: own_integrator_works(m) for m in cfg.solver.methods}
        own = app.load_integrator
        monkeypatch.setattr(app, "load_integrator",
                            lambda method: own(method) if works[method] else DummyIntegrator())
        app.phase_compare(cfg, tmp_path)
        assert figures or "Úkol:" in capsys.readouterr().out, \
            "fáze nevykreslila žádný graf a neohlásila úkol"
        drawn, flagged = collect(figures)
        expected = {entry[:3] for entry in EXPECTED_OUT_OF_RANGE.get(case_id(case), set())
                    if works[entry[3]]}
        assert expected <= drawn, f"Očekávané průběhy chybí: {sorted(expected - drawn)}"
        assert flagged == expected, (
            f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}, očekáváno {sorted(expected)}. "
            "Metoda s pevným krokem, která se odchýlí od přesného řešení, svědčí o chybě "
            "v pravé straně modelu nebo v integrátoru.")
