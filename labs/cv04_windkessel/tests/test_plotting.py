# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 4
Soubor  : tests/test_plotting.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy výstupů běhu a grafů (D77): název podadresáře output/<experiment>/, uložená
    konfigurace a meze os. Každý vykreslený průběh, který nediverguje, leží celý v grafu
    a určuje meze; časová osa pokrývá celý vykreslený interval. Poznámku „(mimo rozsah)“
    smí mít jen průběh vlastního integrátoru, který diverguje, tj. překročí rozsah přesného
    řešení o víc než jeho šířku (práh 100 %, D78); v základní konfiguraci a ve všech
    experimentech v configs/ žádný, v záměrně nestabilním případě (Euler, h = 0,015 s)
    právě průběhy dvoubuněčného modelu.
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

from conftest import DummyIntegrator, load_npz
from windkessel import app, plotting
from windkessel.config import load_config
from windkessel.output import (BASE_RUN, CONFIG_NAME, prepare_run_dir, run_name,
                               save_config)
from windkessel.plotting import OUT_OF_RANGE
import main as entry

matplotlib.use("Agg")  # grafy v testech se nezobrazují

CONFIGS = [None, *sorted((entry.HERE / "configs").glob("experiment_*.yaml"))]
TOL = 1e-9
SLACK = 1.3       # rozsah osy y smí být nejvýš o 30 % větší než rozsah dat (okraje 2 × 5 %)
student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

# Záměrně divergující případ: Eulerova metoda je pro dvoubuněčný model stabilní jen pro
# h < 0,0125 s; s h = 0,015 s kmity rostou (P1 řádově 10⁵ mmHg), solve_ivp je přesný.
UNSTABLE = "solver:\n  method: euler\n  h: 0.015\n"
# Průběhy, které smějí mít poznámku „(mimo rozsah)“: (případ, graf, popisek bez poznámky).
# Ve všech ostatních grafech a ve všech konfigurovaných experimentech žádný.
EXPECTED_OUT_OF_RANGE = {
    "euler_h_0_015": {("cv04_celularni_model", "Q12(t) spojkou"),
                      ("cv04_celularni_model", "P1(t), buňka 1 (aorta)"),
                      ("cv04_celularni_model", "P2(t), buňka 2 (periferie)")},
}
CASES = [*CONFIGS, "euler_h_0_015"]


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
    ys = []
    for ln in inside:
        y = np.asarray(ln.get_ydata(), dtype=float)
        assert np.all(np.isfinite(y)), f"{name}: {ln.get_label()} má neplatné hodnoty"
        assert y.min() >= y0 - TOL and y.max() <= y1 + TOL, \
            f"{name}: {ln.get_label()} přesahuje meze osy y {y0:g} … {y1:g}"
        ys.append(y)
    ys = np.concatenate(ys)
    assert y1 - y0 <= SLACK * (ys.max() - ys.min()) + 2.1, \
        f"{name}: osa y {y0:g} … {y1:g} je výrazně širší než data {ys.min():g} … {ys.max():g}"


class TestRunOutput:
    def test_run_name(self) -> None:
        assert run_name([]) == BASE_RUN == "base"
        assert run_name([Path("configs/experiment_step_0_01.yaml")]) == "experiment_step_0_01"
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
        for name in ("cv04_stary.png", CONFIG_NAME, "poznamka.txt"):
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
        plotting.finish_figure(fig, cfg.plotting, tmp_path / "base", "cv04_test")
        assert (tmp_path / "base" / "cv04_test.png").is_file()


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

    def test_backflow_with_diverging_integrator(self, figures, tmp_path: Path) -> None:
        # Graf zpětného toku: průběh vlastního integrátoru, který se od přesné reference
        # vzdálí o víc než práh, se ořízne a dostane poznámku; druhý průběh je celý.
        period = 0.8
        t = np.linspace(0.0, 4 * period, 3201)
        q = np.maximum(0.0, np.sin(2 * np.pi * t / period))
        p = 100 + 20 * np.cos(2 * np.pi * t / period)
        curves = [("WK3", "bez zpětného toku", t, q, p, period),
                  ("WK4", "bez zpětného toku", t, q, p + 1e3 * (t > 3.2 * period), period)]
        plotting.plot_backflow(load(None).plotting, tmp_path, curves, [(t, p, period)])
        (_, fig), = figures
        labels = [str(ln.get_label()) for ln in data_lines(fig.axes[1])]
        assert labels == ["P(t), 3WK bez zpětného toku",
                          "P(t), 4WK bez zpětného toku" + OUT_OF_RANGE]
        for ax in fig.axes:
            check_axes("cv04_zpetny_tok", ax)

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

    def test_cells_with_diverging_integrator(self, figures, tmp_path: Path) -> None:
        # Referenční řešení dvoubuněčného modelu a „vlastní integrátor“, jehož kmity rostou
        # (nestabilní krok): tlak P1 se ořízne a dostane poznámku, P2 je celý vidět.
        r = load_npz("reference_cv04")
        t, period = r["t"], 1.0 / float(r["hr_cell"])
        ref = {"P1": r["P1_cell"], "P2": r["P2_cell"], "Q12": r["Q12_cell"]}
        q = np.maximum(0.0, float(r["qm_cell"]) * np.sin(2 * np.pi * t / period))
        unstable = dict(ref, Q=q, P1=ref["P1"] + 0.01 * np.exp(t) * np.sin(80 * t))
        plotting.plot_cells(load(None).plotting, tmp_path, t, unstable, period,
                            reference=(t, ref))
        (_, fig), = figures
        ax_q, ax_p = fig.axes
        labels = [str(ln.get_label()) for ln in ax_p.get_lines()]
        assert labels == ["P1(t), buňka 1 (aorta) (mimo rozsah)", "P2(t), buňka 2 (periferie)"]
        for ax in (ax_q, ax_p):
            check_axes("cv04_celularni_model", ax)


@pytest.mark.usefixtures("cached_model_runs")   # zrychlení, viz conftest.py
class TestBackflowReference:
    @student_task
    @pytest.mark.parametrize("overlay, accurate", [(None, True),
                                                   ("experiment_reference_no_max_step.yaml",
                                                    False)])
    def test_reference_passed_to_plot(self, overlay: str | None, accurate: bool,
                                      monkeypatch, tmp_path: Path) -> None:
        # Fáze zpětného toku předá grafu přesnou referenci ke každému průběhu vlastního
        # integrátoru (rozpoznání divergence); nepřesnou referenci (bez max_step) nepředá.
        calls = []
        monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
        monkeypatch.setattr(app, "plot_backflow",
                            lambda plot_cfg, out_dir, curves, reference: calls.append(
                                (curves, list(reference))))
        cfg = load(entry.HERE / "configs" / overlay if overlay else None)
        app.phase_backflow(cfg, tmp_path)
        if not calls:
            raise NotImplementedError("Úkol: graf zpětného toku nevznikl (nedoplněné úkoly).")
        (curves, reference), = calls
        if not accurate:
            assert reference == []
            return
        assert len(reference) == len(curves) > 0
        for (*_, t, _, p, period), (t_ref, p_ref, period_ref) in zip(curves, reference):
            assert period_ref == period
            assert t_ref[-1] == pytest.approx(t[-1])
            assert np.all(np.isfinite(p_ref)) and p_ref.size > 1


@pytest.mark.usefixtures("cached_model_runs")   # zrychlení, viz conftest.py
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
                        if n in drawn}       # bez doplněného úkolu 8 graf chybí
        assert flagged == expected, (
            f"Poznámku „(mimo rozsah)“ mají {sorted(flagged)}, očekáváno {sorted(expected)}. "
            "Průběh vlastního integrátoru, který překročí rozsah přesného řešení, svědčí "
            "o chybě v pravé straně modelu nebo v integrátoru.")
