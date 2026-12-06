# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 5
Soubor  : tests/test_plotting.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy výstupů běhu a grafů (D77): název podadresáře output/<experiment>/, uložená
    konfigurace a meze os. Každý vykreslený průběh, který nediverguje, leží celý v grafu
    a určuje meze; časová osa pokrývá celý vykreslený interval. Poznámku „(mimo rozsah)“
    smí mít jen průběh vlastního integrátoru, který diverguje, tj. překročí rozsah přesného
    řešení o víc než jeho šířku (práh 100 %, D78); v základní konfiguraci a ve všech
    experimentech v configs/ žádný, v záměrně nestabilním případě (Euler, h = 2,5 h)
    právě vyjmenované průběhy.
    Testy nezávisí na stavu studentských úkolů: nedoplněný úkol jen ubere grafy
    a bez doplněného integrators.py se vykreslí jen řešení solve_ivp (bez poznámky).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from pharmacokinetics import app, plotting
from pharmacokinetics.config import load_config
from pharmacokinetics.output import (BASE_RUN, CONFIG_NAME, prepare_run_dir, run_name,
                                     save_config)
from pharmacokinetics.plotting import OUT_OF_RANGE, Curve, Panel
import main as entry

matplotlib.use("Agg")  # grafy v testech se nezobrazují

CONFIGS = [None, *sorted((entry.HERE / "configs").glob("experiment_*.yaml"))]
TOL = 1e-9
SLACK = 1.3       # rozsah osy y smí být nejvýš o 30 % větší než rozsah dat (okraje 2 × 5 %)

# Záměrně divergující případ: Eulerova metoda je stabilní jen pro h < 2/ke (bolus, infúze,
# ke = 1 h^-1) a h < 2/k12 (sval, k12 = 2 h^-1); s h = 2,5 h oscilace rostou, solve_ivp
# i analytické řešení jsou přesné.
UNSTABLE = "solver:\n  method: euler\n  h: 2.5\n"
# Průběhy, které smějí mít poznámku „(mimo rozsah)“: (případ, graf, popisek bez poznámky).
# Ve všech ostatních grafech a ve všech konfigurovaných experimentech žádný.
EXPECTED_OUT_OF_RANGE = {
    "euler_h_2_5": {("cv05_bolus_infuze", "c(t) (Euler, h = 2,5 h)"),
                    ("cv05_opakovana_infuze", "c(t) (Euler, h = 2,5 h)"),
                    ("cv05_intramuskularni", "c_pl (Euler, h = 2,5 h)"),
                    ("cv05_intramuskularni", "c_sv (Euler, h = 2,5 h)")},
}
CASES = [*CONFIGS, "euler_h_2_5"]


def case_id(case: Path | str | None) -> str:
    return "base" if case is None else case if isinstance(case, str) else case.stem


def load(overlay: Path | None):
    return load_config(*entry.CONFIG_FILES, *([overlay] if overlay else []))


def own_integrator_works(method: str) -> bool:
    """Vlastní integrátor (integrators.py) zadané metody je doplněný a lze ho použít.

    Bez něj fáze vykreslí jen řešení solve_ivp a žádný průběh nediverguje.
    """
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
    """Ověří meze jedné osy grafu podle pravidel D77."""
    lines = data_lines(ax)
    assert lines, f"{name}: graf bez dat"
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    inside = [ln for ln in lines if OUT_OF_RANGE not in str(ln.get_label())]
    clipped = [ln for ln in lines if ln not in inside]
    for ln in clipped:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert not np.all(np.isfinite(y)) or y.min() < y0 or y.max() > y1, \
            f"{name}: {ln.get_label()} je v rozsahu, a přesto má poznámku"
    if not inside:      # divergují všechny průběhy osy: meze z přesné reference
        return
    xs = np.concatenate([np.asarray(ln.get_xdata(), dtype=float) for ln in lines])
    xs = xs[np.isfinite(xs)]
    span = xs.max() - xs.min()
    # Časová osa: celý vykreslený interval, bez přidaného okraje.
    assert x0 <= xs.min() + TOL and x1 >= xs.max() - TOL, f"{name}: osa x ořezává data"
    assert x0 >= xs.min() - 0.02 * span and x1 <= xs.max() + 0.02 * span, \
        f"{name}: osa x je širší než data"
    log = ax.get_yscale() == "log"
    ys = []
    for ln in inside:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert np.all(np.isfinite(y)), f"{name}: {ln.get_label()} má neplatné hodnoty"
        if log:     # nekladné hodnoty logaritmická osa nezobrazí
            y = y[y > 0]
        assert y.min() >= y0 - TOL and y.max() <= y1 + TOL, \
            f"{name}: {ln.get_label()} přesahuje meze osy y {y0:g} … {y1:g}"
        ys.append(y)
    ys = np.concatenate(ys)
    if log:     # logaritmická osa: rozsah logaritmů
        ys, y0, y1 = np.log10(ys), np.log10(y0), np.log10(y1)
    assert y1 - y0 <= SLACK * (ys.max() - ys.min()) + TOL, \
        f"{name}: osa y {y0:g} … {y1:g} je výrazně širší než data {ys.min():g} … {ys.max():g}"


class TestRunOutput:
    def test_run_name(self) -> None:
        assert run_name([]) == BASE_RUN == "base"
        assert run_name([Path("configs/experiment_meronem_1g.yaml")]) == \
            "experiment_meronem_1g"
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
        overlay.write_text("solver:\n  h: 0.001\n", encoding="utf-8")
        before = sorted(entry.HERE.iterdir())
        assert entry.main([str(overlay)]) == 1
        assert "Chyba konfigurace" in capsys.readouterr().out
        assert sorted(entry.HERE.iterdir()) == before
        assert not (tmp_path / "output").exists()

    def test_prepare_removes_previous_run(self, tmp_path: Path) -> None:
        old = tmp_path / "base"
        old.mkdir()
        for name in ("cv05_stary.png", CONFIG_NAME, "poznamka.txt"):
            (old / name).write_text("x", encoding="utf-8")
        out_dir = prepare_run_dir(tmp_path, "base")
        assert out_dir == old
        assert sorted(p.name for p in out_dir.iterdir()) == ["poznamka.txt"]

    @pytest.mark.parametrize("overlay", CONFIGS, ids=lambda p: p.stem if p else "base")
    def test_saved_config_loads_back(self, overlay: Path | None, tmp_path: Path) -> None:
        cfg = load(overlay)
        save_config(cfg, tmp_path / CONFIG_NAME)
        assert load_config(tmp_path / CONFIG_NAME) == cfg

    def test_tests_do_not_write_to_lab(self) -> None:
        # Pojistka z conftest.py: main.py v testech ukládá do dočasného adresáře.
        assert entry.OUTPUT_ROOT != entry.HERE / "output"

    def test_figure_saved_to_run_dir(self, tmp_path: Path) -> None:
        cfg = load(None)
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [0.0, 1.0])
        plotting.finish_figure(fig, cfg.plotting, tmp_path / "base", "cv05_test")
        assert (tmp_path / "base" / "cv05_test.png").is_file()


class TestFitAxes:
    def test_diverging_fixed_step_is_clipped(self) -> None:
        # Přesná reference (nevykreslená) jen rozhoduje o divergenci; meze dají vykreslené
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
        # Práh DIVERGENCE_TOL = 100 % šířky rozsahu přesné reference (D78): průběh 60 % šířky
        # nad rozsahem poznámku nedostane a určuje meze, průběh 150 % nad ním ji dostane.
        t = np.linspace(0.0, 2.0, 201)
        ref = 100 + 20 * np.sin(2 * np.pi * t)                  # rozsah 80–120, šířka 40
        fig, ax = plt.subplots()
        lines = ax.plot(t, ref, label="RK4")
        lines += ax.plot(t, ref + excess * 40, label="Euler")
        plotting.fit_axes(ax, lines, [(t, ref)])
        assert ax.get_lines()[1].get_label() == "Euler" + (OUT_OF_RANGE if flagged else "")
        top = 120 + (0 if flagged else excess * 40)
        assert ax.get_ylim() == pytest.approx((80 - 0.05 * (top - 80), top + 0.05 * (top - 80)))
        check_axes("syntetický graf", ax)
        plt.close(fig)

    def test_reference_does_not_set_limits(self) -> None:
        # Nevykreslená reference meze neurčuje, ani když je širší než vykreslená data
        # (např. nepřesné solve_ivp): bez divergence se nic neořízne.
        t = np.linspace(0.0, 1.0, 101)
        fig, ax = plt.subplots()
        lines = ax.plot(t, 100 + 10 * t, label="RK4")
        plotting.fit_axes(ax, lines, [(t, 50 + 100 * t)])
        assert ax.get_ylim() == pytest.approx((99.5, 110.5))
        assert ax.get_lines()[0].get_label() == "RK4"
        plt.close(fig)

    def test_limits_from_drawn_lines(self) -> None:
        fig, ax = plt.subplots()
        ax.plot([0.0, 1.0], [5.0, 15.0], label="a")
        ax.axhline(1000.0, gid=plotting.GUIDE)
        plotting.fit_axes(ax)
        assert ax.get_ylim() == pytest.approx((4.5, 15.5))
        assert ax.get_lines()[0].get_label() == "a"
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


class TestPlotPanels:
    def test_panels(self, figures, tmp_path: Path) -> None:
        # Panel s divergujícím průběhem vlastního integrátoru (oscilace kolem přesného
        # řešení, zde syntetický průběh 1/(1 + t)³) a tabulkou; prázdný panel se vynechá;
        # detail od 3 h ukáže jen konec průběhů a meze z něj.
        t = np.linspace(0.0, 8.0, 81)
        exact = 1.0 / (1.0 + t) ** 3
        unstable = exact + 0.01 * (-2.0) ** np.arange(t.size) * (t > 4)
        curves = [Curve(t, unstable, "c (Euler)", "numerical", "blue"),
                  Curve(t, exact, "c (solve_ivp)", "reference", "red"),
                  *plotting.table_curves([1.0, 6.0], [0.3, 0.002], [0.4, 0.002], "green")]
        panels = [Panel("Celý průběh", "c [mg/l]", curves, [(t, exact)]),
                  Panel("Prázdný", "c [mg/l]"),
                  Panel("Detail", "c [mg/l]", curves[1:], [(t, exact)], t_from=3.0)]
        plotting.plot_panels(load(None).plotting, tmp_path, "cv05_test", "Test", panels)
        (name, fig), = figures
        assert name == "cv05_test" and len(fig.axes) == 2
        full, detail = fig.axes
        assert [str(ln.get_label()) for ln in full.get_lines()] == [
            "c (Euler)" + OUT_OF_RANGE, "c (solve_ivp)", "Tabulka zadání", "_nolegend_"]
        assert full.get_lines()[3].get_marker() == "o"          # bod: dolní = horní mez
        assert detail.get_xlim() == (3.0, 8.0)
        assert detail.get_ylim()[1] < 0.02                    # meze z konce průběhu
        assert full.get_xlabel() == detail.get_xlabel() == "t [h]"
        for ax in fig.axes:
            check_axes("cv05_test", ax)
        assert detail.yaxis.get_major_formatter()(0.025, 0).count(",") == 1

    def test_log_detail(self, figures, tmp_path: Path) -> None:
        # Detail v logaritmické ose (Penicilin G, N4 review WP-3.5): meze z kladných hodnot
        # s okrajem 5 % rozsahu logaritmů, popisky v násobcích 1, 2 a 5 s desetinnou čárkou;
        # tabulka v čase konce simulace se neořízne okrajem osy; nulová hodnota průběhu
        # meze logaritmické osy neurčuje.
        t = np.linspace(0.0, 8.0, 81)
        exact = 1.0 / (1.0 + t) ** 3
        curves = [Curve(t, exact, "c (solve_ivp)", "reference", "red"),
                  Curve(t, np.where(t < 7.5, exact, 0.0), "c (RK4)", "numerical", "blue"),
                  *plotting.table_curves([6.0, 8.0], [0.002, 0.0012], [0.004, 0.0016],
                                         "green")]
        panels = [Panel("Detail", "c [mg/l]", curves, [(t, exact)], t_from=3.0, log_y=True)]
        plotting.plot_panels(load(None).plotting, tmp_path, "cv05_test", "Test", panels)
        (_, fig), = figures
        (ax,) = fig.axes
        assert ax.get_yscale() == "log"
        y0, y1 = ax.get_ylim()
        lo, hi = 0.0012, 1.0 / 4.0 ** 3
        pad = 0.05 * np.log10(hi / lo)
        assert (np.log10(y0), np.log10(y1)) == pytest.approx(
            (np.log10(lo) - pad, np.log10(hi) + pad))
        check_axes("cv05_test", ax)
        labels = [ax.yaxis.get_major_formatter()(v, 0) for v in (0.002, 0.005, 0.01)]
        assert labels == ["0,002", "0,005", "0,01"]
        table = [ln for ln in ax.get_lines() if ln.get_label() == "Tabulka zadání"]
        assert table and not table[0].get_clip_on()

    def test_table_labels(self) -> None:
        # Rozmezí = tabulka zadání (Penicilin G); jednotlivé hodnoty = naměřené hodnoty
        # (cefazolin, SPC); body a úsečky tabulky se okrajem osy neořezávají.
        ranges = plotting.table_curves([1.0], [2.0], [3.0], "green")
        points = plotting.table_curves([1.0, 2.0], [2.0, 1.0], [2.0, 1.0], "green")
        assert ranges[0].label == "Tabulka zadání" and ranges[0].kind == "table"
        assert {c.label for c in points} == {"Naměřené hodnoty"}
        assert plotting.STYLES["table"]["clip_on"] is False
        assert plotting.STYLES["points"]["clip_on"] is False

    def test_no_panels_no_figure(self, figures, tmp_path: Path) -> None:
        plotting.plot_panels(load(None).plotting, tmp_path, "cv05_test", "Test",
                             [Panel("Prázdný", "c")])
        assert figures == []


class TestAxisLimits:
    @pytest.mark.parametrize("case", CASES, ids=case_id)
    def test_all_figures(self, case: Path | str | None, figures, tmp_path: Path) -> None:
        # Všechny grafy všech fází: průběhy bez poznámky leží celé v osách, poznámku
        # „(mimo rozsah)“ mají právě vyjmenované divergující průběhy.
        if isinstance(case, str):
            overlay = tmp_path / "unstable.yaml"
            overlay.write_text(UNSTABLE, encoding="utf-8")
            cfg = load(overlay)
        else:
            cfg = load(case)
        for phase in app.PHASES:
            try:
                phase(cfg, tmp_path)
            except NotImplementedError:
                pass        # nedoplněný studentský úkol: graf fáze chybí
        flagged = set()
        for name, fig in figures:
            for ax in fig.axes:
                check_axes(name, ax)
                flagged |= {(name, str(ln.get_label()).removesuffix(OUT_OF_RANGE))
                            for ln in data_lines(ax) if OUT_OF_RANGE in str(ln.get_label())}
        drawn = {name for name, _ in figures}
        expected = set()
        if own_integrator_works(cfg.solver.method):     # jinak graf jen z solve_ivp
            expected = {(n, label)
                        for n, label in EXPECTED_OUT_OF_RANGE.get(case_id(case), set())
                        if n in drawn}       # bez doplněného úkolu graf chybí
        assert flagged == expected, (
            f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}, očekáváno {sorted(expected)}. "
            "Průběh vlastního integrátoru, který překročí rozsah přesného řešení, svědčí "
            "o chybě v pravé straně modelu nebo v integrátoru.")
