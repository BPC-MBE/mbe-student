# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
Soubor  : tests/test_plotting.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy výstupů běhu a grafů (D77): název podadresáře output/<experiment>/, uložená
    konfigurace a meze os. Každý vykreslený průběh, který nediverguje, leží celý v grafu
    a určuje meze; časová osa pokrývá celý vykreslený interval. Poznámku „(mimo rozsah)“
    smí mít jen průběh metody s pevným krokem, který diverguje nebo se výrazně odchýlí od
    přesného řešení (překročí jeho rozsah o víc než 100 % šířky); v konfiguracích
    v configs/ právě průběhy vyjmenované v EXPECTED_OUT_OF_RANGE.
    Testy nezávisí na stavu studentských úkolů: nedoplněná metoda jen ubere průběh. Každá
    konfigurace se vykreslí s vlastním integrátorem (integrators.py) a s DummyIntegrator,
    takže meze os se ověří i bez doplněného integrators.py.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from conftest import DummyIntegrator
from logistic import app, plotting
from logistic.config import load_config
from logistic.output import BASE_RUN, CONFIG_NAME, prepare_run_dir, run_name, save_config
from logistic.plotting import OUT_OF_RANGE
import main as entry

matplotlib.use("Agg")  # grafy v testech se nezobrazují

CONFIGS = [None, *sorted((entry.HERE / "configs").glob("experiment_*.yaml"))]
TOL = 1e-9
SLACK = 1.3       # rozsah osy y smí být nejvýš o 30 % větší než rozsah dat (okraje 2 × 5 %)
# Fáze, které kreslí grafy; ostatní fáze grafy nekreslí (ověřuje test_other_phases_draw_nothing)
# a v testu mezí os se kvůli času nespouštějí (symbolické řešení trvá desetiny sekundy).
PLOT_PHASES = (app.phase_compare, app.phase_variable_capacity)
COMPARE, CAPACITY = "cv02_srovnani_metod", "cv02_promenna_kapacita"
# Průběhy, které s vlastním integrátorem mají poznámku „(mimo rozsah)“: (graf, popisek bez
# poznámky). S krokem 2,5 roku u proměnné kapacity divergují všechny tři metody (Eulerova
# řádově 1e200, RK2 a RK4 přetečou). Kmitání Eulerovy metody v okolí kapacity ve srovnání
# metod (rozsah přesného řešení překročen o 25 %) poznámku nemá: experiment ho ukazuje.
# Ve všech ostatních konfiguracích a s DummyIntegrator žádný.
EXPECTED_OUT_OF_RANGE = {
    "experiment_step_2_5": {
        (CAPACITY, "Eulerova metoda (h = 2,5 roku)"),
        (CAPACITY, "Rungeova-Kuttova metoda 2. řádu (h = 2,5 roku)"),
        (CAPACITY, "Rungeova-Kuttova metoda 4. řádu (h = 2,5 roku)"),
    },
}


def case_id(case: Path | None) -> str:
    return "base" if case is None else case.stem


def load(overlay: Path | None):
    return load_config(*entry.CONFIG_FILES, *([overlay] if overlay else []))


def own_integrator_works(method: str) -> bool:
    """Vlastní integrátor (integrators.py) zadané metody je doplněný a lze ho použít."""
    try:
        app.load_integrator(method).solve(lambda t, y: -y, (0.0, 0.1), np.ones(1), 0.05)
    except NotImplementedError:
        return False
    return True


@pytest.fixture
def figures(monkeypatch) -> list[tuple[str, plt.Figure]]:
    """Místo uložení a zobrazení grafy sbírá; po testu je zavře."""
    collected: list[tuple[str, plt.Figure]] = []
    monkeypatch.setattr(plotting, "finish_figure",
                        lambda fig, plot_cfg, out_dir, name: collected.append((name, fig)))
    yield collected
    for _, fig in collected:
        plt.close(fig)


def data_lines(ax: plt.Axes) -> list[matplotlib.lines.Line2D]:
    return [line for line in ax.get_lines() if line.get_gid() != plotting.GUIDE]


def check_axes(name: str, ax: plt.Axes) -> None:
    """Ověří meze jedné osy grafu podle pravidel D77 (osa x je časová)."""
    lines = data_lines(ax)
    assert lines, f"{name}: graf bez dat"
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    inside = [ln for ln in lines if OUT_OF_RANGE not in str(ln.get_label())]
    clipped = [ln for ln in lines if ln not in inside]
    for ln in clipped:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert not np.all(np.isfinite(y)) or y.min() < y0 or y.max() > y1, \
            f"{name}: {ln.get_label()} je v rozsahu, a přesto má poznámku"
    if not inside:      # divergují všechny průběhy osy: meze z přesného řešení
        return
    xs = np.concatenate([np.asarray(ln.get_xdata(), dtype=float) for ln in lines])
    xs = xs[np.isfinite(xs)]
    span = xs.max() - xs.min()
    # Časová osa: celý vykreslený interval, bez přidaného okraje.
    assert x0 <= xs.min() + TOL and x1 >= xs.max() - TOL, f"{name}: osa x ořezává data"
    assert x0 >= xs.min() - 0.02 * span and x1 <= xs.max() + 0.02 * span, \
        f"{name}: osa x je širší než data"
    ys = []
    for ln in inside:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert np.all(np.isfinite(y)), f"{name}: {ln.get_label()} má neplatné hodnoty"
        assert y.min() >= y0 - TOL and y.max() <= y1 + TOL, \
            f"{name}: {ln.get_label()} přesahuje meze osy y {y0:g} … {y1:g}"
        ys.append(y)
    ys = np.concatenate(ys)
    width = ys.max() - ys.min()
    limit = SLACK * width if width > 0 else 0.11 * (abs(ys.max()) or 1.0)
    assert y1 - y0 <= limit + TOL, \
        f"{name}: osa y {y0:g} … {y1:g} je výrazně širší než data {ys.min():g} … {ys.max():g}"


class TestRunOutput:
    def test_run_name(self) -> None:
        assert run_name([]) == BASE_RUN == "base"
        assert run_name([Path("configs/experiment_step_0_2.yaml")]) == "experiment_step_0_2"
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
        for name in ("cv02_stary.png", CONFIG_NAME, "poznamka.txt"):
            (old / name).write_text("x", encoding="utf-8")
        out_dir = prepare_run_dir(tmp_path, "base")
        assert out_dir == old
        assert sorted(p.name for p in out_dir.iterdir()) == ["poznamka.txt"]

    @pytest.mark.parametrize("overlay", CONFIGS, ids=case_id)
    def test_saved_config_loads_back(self, overlay: Path | None, tmp_path: Path) -> None:
        cfg = load(overlay)
        save_config(cfg, tmp_path / CONFIG_NAME)
        assert load_config(tmp_path / CONFIG_NAME) == cfg

    def test_main_saves_run(self, tmp_path: Path, capsys) -> None:
        # main.py uloží sloučenou konfiguraci experimentu do output/<název experimentu>/
        # (v testech v dočasném adresáři) a ohlásí to.
        overlay = CONFIGS[-1]
        assert entry.main([str(overlay)]) == 0
        out_dir = tmp_path / "output" / overlay.stem
        assert f"Grafy uloženy do output/{overlay.stem}/" in capsys.readouterr().out
        assert load_config(out_dir / CONFIG_NAME) == load(overlay) != load(None)

    def test_save_false_writes_nothing(self, tmp_path: Path, capsys) -> None:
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
        plotting.finish_figure(fig, cfg.plotting, tmp_path / "base", "cv02_test")
        assert (tmp_path / "base" / "cv02_test.png").is_file()


class TestFitAxes:
    def test_diverging_fixed_step_is_clipped(self) -> None:
        # Přesné řešení (nevykreslené) jen rozhoduje o divergenci; meze dají vykreslené
        # průběhy, které nedivergují, i průběh mimo rozsah reference v toleranci.
        t = np.linspace(0.0, 10.0, 101)
        ref = 1 / (1 + 9 * np.exp(-t))
        lo, hi = ref.min(), ref.max()
        fig, ax = plt.subplots()
        ax.plot(t, ref, label="analytické")
        fixed = ax.plot(t, ref + 0.2, label="Euler")              # 22 % šířky nad rozsahem
        fixed += ax.plot(t, ref * np.exp(3 * t), label="RK2")
        fixed += ax.plot(t, np.where(t > 5, np.nan, ref), label="RK4")
        plotting.fit_axes(ax, fixed, [(t, ref)])
        assert ax.get_xlim() == (0.0, 10.0)
        top = hi + 0.2
        assert ax.get_ylim() == pytest.approx((lo - 0.05 * (top - lo), top + 0.05 * (top - lo)))
        assert [ln.get_label() for ln in ax.get_lines()] == \
            ["analytické", "Euler", "RK2 (mimo rozsah)", "RK4 (mimo rozsah)"]
        check_axes("syntetický graf", ax)
        plt.close(fig)

    @pytest.mark.parametrize("excess, flagged", [(0.6, False), (1.5, True)])
    def test_divergence_threshold(self, excess: float, flagged: bool) -> None:
        # Práh DIVERGENCE_TOL = 100 % šířky rozsahu přesného řešení: průběh 60 % šířky nad
        # rozsahem poznámku nedostane a určuje meze, průběh 150 % nad ním ji dostane.
        t = np.linspace(0.0, 10.0, 101)
        ref = 1 + 0.5 * np.sin(np.pi * t)                       # rozsah 0,5–1,5, šířka 1
        fig, ax = plt.subplots()
        lines = ax.plot(t, ref, label="kapacita")
        lines += ax.plot(t, ref + excess, label="Euler")
        plotting.fit_axes(ax, lines[1:], [(t, ref)])
        assert ax.get_lines()[1].get_label() == "Euler" + (OUT_OF_RANGE if flagged else "")
        top = 1.5 + (0 if flagged else excess)
        assert ax.get_ylim() == pytest.approx((0.5 - 0.05 * (top - 0.5), top + 0.05 * (top - 0.5)))
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_reference_does_not_set_limits(self) -> None:
        # Nevykreslené přesné řešení meze neurčuje, ani když je širší než vykreslená data.
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        lines = ax.plot(t, 0.5 + 0.5 * t, label="Euler")
        plotting.fit_axes(ax, lines, [(t, -1 + 3 * t)])
        assert ax.get_ylim() == pytest.approx((0.475, 1.025))
        assert ax.get_lines()[0].get_label() == "Euler"
        plt.close(fig)

    def test_constant_data(self) -> None:
        # Konstantní průběh (např. r = 0) dostane okraj 5 % své hodnoty.
        fig, ax = plt.subplots()
        ax.plot([0.0, 10.0], [0.1, 0.1], label="a")
        plotting.fit_axes(ax)
        assert ax.get_ylim() == pytest.approx((0.095, 0.105))
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_all_diverging_uses_reference(self) -> None:
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        lines = ax.plot(t, np.where(t > 0.5, np.inf, 1.0), label="RK2")
        plotting.fit_axes(ax, lines, [(t, 0.5 + 0.5 * t)])
        assert ax.get_ylim() == pytest.approx((0.475, 1.025))
        assert ax.get_lines()[0].get_label() == "RK2" + OUT_OF_RANGE
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_variable_capacity_uses_exact(self, figures, tmp_path: Path) -> None:
        # Graf proměnné kapacity předá funkci fit_axes přesné řešení: divergující metoda
        # s konečnými hodnotami se ořízne, kapacita K(t) a solve_ivp určují meze.
        cfg = load(None)
        t = np.linspace(0.0, 10.0, 11)
        t_fine = np.linspace(0.0, 10.0, 1001)
        k = 1 + 0.5 * np.sin(np.pi * t_fine)
        p = 1 / (1 + 9 * np.exp(-t_fine))
        plotting.plot_variable_capacity(cfg.plotting, tmp_path,
                                        {"euler": (t, 3.0 ** t), "rk4": (t, p[::100])},
                                        app.METHOD_LABELS, 1.0, (t_fine, k), (t_fine, p),
                                        "RK45", (t_fine, p))
        (name, fig), = figures
        ax, = fig.axes
        assert name == CAPACITY
        labels = [str(ln.get_label()) for ln in ax.get_lines()]
        assert labels[0] == "Eulerova metoda (h = 1 rok)" + OUT_OF_RANGE
        assert OUT_OF_RANGE not in "".join(labels[1:])
        lo = p.min()
        assert ax.get_ylim() == pytest.approx((lo - 0.05 * (1.5 - lo), 1.5 + 0.05 * (1.5 - lo)))
        check_axes(name, ax)


class TestAxisLimits:
    def test_expected_cases_exist(self) -> None:
        assert set(EXPECTED_OUT_OF_RANGE) <= {case_id(c) for c in CONFIGS}

    def test_other_phases_draw_nothing(self, figures, monkeypatch, tmp_path: Path) -> None:
        # Test mezí os spouští jen PLOT_PHASES; ostatní fáze žádný graf nekreslí.
        monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
        others = [phase for phase in app.PHASES if phase not in PLOT_PHASES]
        assert len(others) + len(PLOT_PHASES) == len(app.PHASES)
        for phase in others:
            try:
                phase(load(None), tmp_path)
            except NotImplementedError:
                pass        # nedoplněný studentský úkol
        assert not figures and not plt.get_fignums()

    @pytest.mark.parametrize("integrator", ["own", "dummy"])
    @pytest.mark.parametrize("case", CONFIGS, ids=case_id)
    def test_all_figures(self, case: Path | None, integrator: str, figures, monkeypatch,
                         tmp_path: Path) -> None:
        # Všechny grafy: průběhy bez poznámky leží celé v osách, poznámku „(mimo rozsah)“
        # mají s vlastním integrátorem právě vyjmenované průběhy, s DummyIntegrator
        # (přesné řešení na mřížce kroku) žádný.
        if integrator == "dummy":
            monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
        cfg = load(case)
        for phase in PLOT_PHASES:
            try:
                phase(cfg, tmp_path)
            except NotImplementedError:
                pass        # nedoplněný studentský úkol: graf fáze chybí
        assert {name for name, _ in figures} <= {COMPARE, CAPACITY}
        flagged, drawn = set(), set()
        for name, fig in figures:
            for ax in fig.axes:
                check_axes(name, ax)
                for ln in data_lines(ax):
                    label = str(ln.get_label()).removesuffix(OUT_OF_RANGE)
                    drawn.add((name, label))
                    if OUT_OF_RANGE in str(ln.get_label()):
                        flagged.add((name, label))
        expected = set()
        if integrator == "own":
            expected = EXPECTED_OUT_OF_RANGE.get(case_id(case), set())
            if all(own_integrator_works(m) for m in cfg.solver.methods):
                assert expected <= drawn, f"Očekávané průběhy chybí: {sorted(expected - drawn)}"
            expected &= drawn       # bez doplněného úkolu průběh chybí
        assert flagged == expected, (
            f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}, očekáváno {sorted(expected)}. "
            "Metoda s pevným krokem, která se odchýlí od přesného řešení, svědčí o chybě "
            "v pravé straně modelu nebo v integrátoru.")
