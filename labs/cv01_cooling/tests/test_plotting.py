# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 1
Soubor  : tests/test_plotting.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy výstupů běhu a grafů (D77): název podadresáře output/<experiment>/, uložená
    konfigurace a meze os. Každý vykreslený průběh, který nediverguje, leží celý v grafu
    a určuje meze; časová osa pokrývá celý vykreslený interval. Poznámku „(mimo rozsah)“
    smí mít jen diskrétní simulace, která diverguje nebo se výrazně odchýlí od
    analytického řešení (překročí jeho rozsah o víc než 100 % šířky); v konfiguracích
    v configs/ právě průběhy vyjmenované v EXPECTED_OUT_OF_RANGE.
    Testy nezávisí na stavu studentských úkolů: nedoplněný úkol jen ubere grafy. Každá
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
from cooling import app, plotting
from cooling.config import load_config
from cooling.output import BASE_RUN, CONFIG_NAME, prepare_run_dir, run_name, save_config
from cooling.plotting import OUT_OF_RANGE
import main as entry

matplotlib.use("Agg")  # grafy v testech se nezobrazují

CONFIGS = [None, *sorted((entry.HERE / "configs").glob("experiment_*.yaml"))]
TOL = 1e-9
SLACK = 1.3       # rozsah osy y smí být nejvýš o 30 % větší než rozsah dat (okraje 2 × 5 %)
FIGURE = "cv01_prubeh_teploty"
# Průběhy, které s vlastním integrátorem mají poznámku „(mimo rozsah)“: (graf, popisek bez
# poznámky). Eulerova metoda s krokem 5 h diverguje (1 − k·h = −1,5). S krokem 3 h kmitá
# kolem teploty okolí (1 − k·h = −0,5, nejnižší hodnota −20 °C, rozsah analytického řešení
# překročen o 51 %) a poznámku nemá: kmitání je jev, který experiment ukazuje. Ve všech
# ostatních konfiguracích a s DummyIntegrator žádný.
EXPECTED_OUT_OF_RANGE = {
    "experiment_step_5h": {(FIGURE, "Diskrétní simulace (Eulerova metoda, h = 5 h)")},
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
        assert run_name([Path("configs/experiment_step_1h.yaml")]) == "experiment_step_1h"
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
        for name in ("cv01_stary.png", CONFIG_NAME, "poznamka.txt"):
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
        plotting.finish_figure(fig, cfg.plotting, tmp_path / "base", "cv01_test")
        assert (tmp_path / "base" / "cv01_test.png").is_file()


class TestFitAxes:
    def test_diverging_fixed_step_is_clipped(self) -> None:
        # Přesné řešení (nevykreslené) jen rozhoduje o divergenci; meze dají vykreslené
        # průběhy, které nedivergují, i průběh mírně mimo rozsah reference (v toleranci).
        t = np.linspace(0.0, 2.0, 201)
        ref = 100 + 20 * np.sin(2 * np.pi * t)
        fig, ax = plt.subplots()
        lines = ax.plot(t, ref + 0.1, label="RK4")
        lines += ax.plot(t, ref + 1.5, label="RK2")          # 3,75 % rozsahu nad referencí
        lines += ax.plot(t, ref * np.exp(3 * t), label="Euler")
        lines += ax.plot(t, np.where(t > 1.5, np.inf, ref), label="Euler 2")
        plotting.fit_axes(ax, lines, [(t, ref)])
        assert ax.get_xlim() == (0.0, 2.0)
        assert ax.get_ylim() == pytest.approx((80.1 - 2.07, 121.5 + 2.07))
        assert [ln.get_label() for ln in ax.get_lines()] == \
            ["RK4", "RK2", "Euler (mimo rozsah)", "Euler 2 (mimo rozsah)"]
        check_axes("syntetický graf", ax)
        plt.close(fig)

    @pytest.mark.parametrize("excess, flagged", [(0.6, False), (1.5, True)])
    def test_divergence_threshold(self, excess: float, flagged: bool) -> None:
        # Práh DIVERGENCE_TOL = 100 % šířky rozsahu přesného řešení: průběh 60 % šířky pod
        # rozsahem poznámku nedostane a určuje meze, průběh 150 % pod ním ji dostane.
        t = np.linspace(0.0, 2.0, 201)
        ref = 100 + 20 * np.sin(2 * np.pi * t)                  # rozsah 80–120, šířka 40
        fig, ax = plt.subplots()
        lines = ax.plot(t, ref, label="analytické")
        lines += ax.plot(t, ref - excess * 40, label="Euler")
        plotting.fit_axes(ax, lines[1:], [(t, ref)])
        assert ax.get_lines()[1].get_label() == "Euler" + (OUT_OF_RANGE if flagged else "")
        bottom = 80 - (0 if flagged else excess * 40)
        assert ax.get_ylim() == pytest.approx((bottom - 0.05 * (120 - bottom),
                                               120 + 0.05 * (120 - bottom)))
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_reference_does_not_set_limits(self) -> None:
        # Nevykreslené přesné řešení meze neurčuje, ani když je širší než vykreslená data.
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        lines = ax.plot(t, 100 + 10 * t, label="Euler")
        plotting.fit_axes(ax, lines, [(t, 50 + 100 * t)])
        assert ax.get_ylim() == pytest.approx((99.5, 110.5))
        assert ax.get_lines()[0].get_label() == "Euler"
        plt.close(fig)

    def test_limits_from_drawn_lines(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [5.0, 15.0], label="a")
        ax.axhline(1000.0, gid=plotting.GUIDE)
        plotting.fit_axes(ax)
        assert ax.get_ylim() == pytest.approx((4.5, 15.5))
        assert ax.get_lines()[0].get_label() == "a"
        plt.close(fig)

    def test_constant_data(self) -> None:
        # Konstantní průběh (např. τ(0) = τp) dostane okraj 5 % své hodnoty.
        fig, ax = plt.subplots()
        ax.plot([0.0, 10.0], [20.0, 20.0], label="a")
        plotting.fit_axes(ax)
        assert ax.get_ylim() == pytest.approx((19.0, 21.0))
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_all_diverging_uses_reference(self) -> None:
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        lines = ax.plot(t, 1e6 * np.exp(10 * t), label="Euler")
        plotting.fit_axes(ax, lines, [(t, 100 + 10 * t)])
        assert ax.get_ylim() == pytest.approx((99.5, 110.5))
        assert ax.get_lines()[0].get_label() == "Euler (mimo rozsah)"
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_comparison_uses_analytical_solution(self, figures, tmp_path: Path) -> None:
        # Graf srovnání předá funkci fit_axes analytické řešení jako přesné: diskrétní
        # simulace s neomezeným růstem (konečné hodnoty) se ořízne, ostatní průběhy ne.
        cfg = load(None)
        t = np.linspace(0.0, 10.0, 11)
        t_ana = np.linspace(0.0, 10.0, 1001)
        tau_ana = 20 + 80 * np.exp(-0.5 * t_ana)
        plotting.plot_comparison(cfg.plotting, tmp_path, "Eulerova metoda", 1.0, t,
                                 20 + 80 * (-1.5) ** t, t_ana, tau_ana, t_ana, tau_ana, "RK45")
        (_, fig), = figures
        ax, = fig.axes
        assert [str(ln.get_label()) for ln in ax.get_lines()] == [
            "Diskrétní simulace (Eulerova metoda, h = 1 h)" + OUT_OF_RANGE,
            "Analytické řešení", "solve_ivp (RK45)"]
        lo = tau_ana.min()
        assert ax.get_ylim() == pytest.approx((lo - 0.05 * (100 - lo), 100 + 0.05 * (100 - lo)))
        check_axes(FIGURE, ax)


class TestAxisLimits:
    def test_expected_cases_exist(self) -> None:
        assert set(EXPECTED_OUT_OF_RANGE) <= {case_id(c) for c in CONFIGS}

    @pytest.mark.parametrize("integrator", ["own", "dummy"])
    @pytest.mark.parametrize("case", CONFIGS, ids=case_id)
    def test_all_figures(self, case: Path | None, integrator: str, figures, monkeypatch,
                         tmp_path: Path) -> None:
        # Všechny grafy všech fází: průběhy bez poznámky leží celé v osách, poznámku
        # „(mimo rozsah)“ mají s vlastním integrátorem právě vyjmenované průběhy,
        # s DummyIntegrator (přesné řešení na mřížce kroku) žádný.
        if integrator == "dummy":
            monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
        cfg = load(case)
        for phase in app.PHASES:
            try:
                phase(cfg, tmp_path)
            except NotImplementedError:
                pass        # nedoplněný studentský úkol: graf fáze chybí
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
            if figures and own_integrator_works(cfg.solver.method):
                assert expected <= drawn, f"Očekávané průběhy chybí: {sorted(expected - drawn)}"
            expected &= drawn       # bez doplněného úkolu průběh chybí
        assert flagged == expected, (
            f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}, očekáváno {sorted(expected)}. "
            "Diskrétní simulace, která se odchýlí od analytického řešení, svědčí o chybě "
            "v pravé straně modelu nebo v integrátoru.")
