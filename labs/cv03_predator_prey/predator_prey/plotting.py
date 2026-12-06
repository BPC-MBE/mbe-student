"""Grafy; čísla v grafech mají desetinnou čárku.

Meze os (D77, ``fit_axes``) určují vykreslené průběhy, které nedivergují: řešení
``solve_ivp``, rovnovážný stav, počty automatu a průběhy metod s pevným krokem (vlastní
integrátor), pokud nedivergují. Průběh metody s pevným krokem se považuje za divergující,
má-li neplatné hodnoty nebo překročí-li rozsah přesného řešení (``solve_ivp`` s malou
tolerancí, nevykreslené) o víc než ``DIVERGENCE_TOL`` šířky tohoto rozsahu. Takový průběh
meze neurčuje, je oříznutý a v legendě má poznámku „(mimo rozsah)“. Práh 100 % je zvolený
měřením (WP-3.7): spirála Eulerovy metody s výchozím krokem 0,1 roku (úkol cvičení)
překročí rozsah o 46 % a zůstane celá vidět, s krokem 0,5 roku o 382 %. Nevykreslené přesné řešení meze
neurčuje; jen když divergují všechny vykreslené průběhy, meze dá jeho rozsah. Časová osa
vždy pokrývá celý vykreslený interval; ve fázovém a Cobweb diagramu (``phase=True``) jsou
obě osy stavové a průběhy (fázové smyčky) v nich leží celé. Pevné meze os se nepoužívají.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch

from .automaton import BORDER, EMPTY, SHEEP, WOLF
from .config import PlotConfig

Series = tuple[np.ndarray, np.ndarray]  # časy t (m,) a stavy y (m, d)
Reference = tuple[np.ndarray, np.ndarray]  # přesné řešení (x, y) jedné osy grafu
AXIS_MARGIN = 0.05            # okraj stavové osy: podíl rozsahu dat
DIVERGENCE_TOL = 1.0          # divergence: překročení rozsahu reference o víc než jeho šířku
OUT_OF_RANGE = " (mimo rozsah)"
GUIDE = "guide"               # gid pomocných čar, meze neovlivní


def fmt_g(value: float, digits: int = 3) -> str:
    """Vrátí číslo v obecném tvaru s desetinnou čárkou (např. 0,1) pro popisky grafů."""
    return f"{value:.{digits}g}".replace(".", ",")


def year_unit(value: float) -> str:
    """Vrátí tvar slova „rok“ za číslem (1 rok, 2 roky, 5 let, 0,1 roku)."""
    if value != int(value):
        return "roku"
    n = abs(int(value))
    if n == 1:
        return "rok"
    return "roky" if 2 <= n <= 4 else "let"


class CommaFormatter(ticker.ScalarFormatter):
    """Popisky os s desetinnou čárkou."""

    def __init__(self) -> None:
        super().__init__(useOffset=False, useMathText=False)

    def __call__(self, x: float, pos: int | None = None) -> str:
        return super().__call__(x, pos).replace(".", ",")


def style_axes(ax: plt.Axes, plot_cfg: PlotConfig, xlabel: str, ylabel: str,
               title: str) -> None:
    """Nastaví popisky os, titulek, mřížku a desetinnou čárku na osách."""
    ax.set_xlabel(xlabel, fontsize=plot_cfg.font_size)
    ax.set_ylabel(ylabel, fontsize=plot_cfg.font_size)
    ax.set_title(title, fontsize=plot_cfg.font_size)
    ax.xaxis.set_major_formatter(CommaFormatter())
    ax.yaxis.set_major_formatter(CommaFormatter())
    ax.grid(True)


def finish_figure(fig: plt.Figure, plot_cfg: PlotConfig, out_dir: Path, name: str) -> None:
    """Uloží graf do ``out_dir`` (zapíná ``plotting.save``, soubor se přepíše), zobrazí ho
    v interaktivním prostředí a zavře."""
    fig.tight_layout()
    if plot_cfg.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.png", dpi=plot_cfg.dpi)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def _finite(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    return y[np.isfinite(y)]


def _span(lo: float, hi: float) -> tuple[float, float]:
    """Rozšíří interval o okraj; nulový rozsah (konstanta) dostane okraj podle velikosti."""
    pad = AXIS_MARGIN * (hi - lo) if hi > lo else AXIS_MARGIN * (abs(hi) or 1.0)
    return lo - pad, hi + pad


def _envelope(values: Iterable[np.ndarray]) -> tuple[float, float] | None:
    data = [v for v in (_finite(v) for v in values) if v.size]
    if not data:
        return None
    return float(min(v.min() for v in data)), float(max(v.max() for v in data))


def diverges(y: np.ndarray, envelope: tuple[float, float] | None) -> bool:
    """True, má-li průběh neplatné hodnoty nebo překročí-li rozsah ``envelope`` přesného
    řešení o víc než ``DIVERGENCE_TOL`` jeho šířky."""
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        return True
    if envelope is None or not y.size:
        return False
    lo, hi = envelope
    tol = DIVERGENCE_TOL * (hi - lo if hi > lo else (abs(hi) or 1.0))
    return bool(y.min() < lo - tol or y.max() > hi + tol)


def fit_axes(ax: plt.Axes, fixed_step: Sequence[matplotlib.lines.Line2D] = (),
             reference: Iterable[Reference] = (), phase: bool = False) -> None:
    """Nastaví meze os podle vykreslených průběhů, které nedivergují (D77).

    ``fixed_step``: čáry metod s pevným krokem (vlastní integrátor); ostatní vykreslené
    čáry (kromě pomocných s ``gid`` ``GUIDE``) jsou přesné nebo referenční a meze určují
    vždy. ``reference``: data (x, y) přesného řešení, podle kterých se pozná divergence.
    Divergující čára meze neurčuje a dostane v legendě poznámku „(mimo rozsah)“.
    ``phase``: osa x je stavová (fázový a Cobweb diagram), divergence se posuzuje v obou
    osách a obě dostanou okraj ``AXIS_MARGIN``; jinak je osa x časová a pokrývá právě
    všechna vykreslená data (bez okraje).
    """
    fixed = set(fixed_step)
    reference = list(reference)
    env_y = _envelope(y for _, y in reference)
    env_x = _envelope(x for x, _ in reference) if phase else None
    xs_all, xs, ys = [], [], []
    for line in ax.get_lines():
        if line.get_gid() == GUIDE:
            continue
        x, y = _finite(line.get_xdata()), _finite(line.get_ydata())
        if not x.size:
            continue
        xs_all.append(x)
        if line in fixed and (diverges(line.get_ydata(), env_y)
                              or phase and diverges(line.get_xdata(), env_x)):
            line.set_label(str(line.get_label()) + OUT_OF_RANGE)
        elif y.size:
            xs.append(x)
            ys.append(y)
    if not xs_all:
        return
    if ys:
        y_lim = _span(float(min(y.min() for y in ys)), float(max(y.max() for y in ys)))
        x_lim = _span(float(min(x.min() for x in xs)), float(max(x.max() for x in xs)))
    elif env_y is not None and (env_x is not None or not phase):  # divergují všechny průběhy
        y_lim = _span(*env_y)
        x_lim = _span(*env_x) if phase else (0.0, 0.0)
    else:
        return
    if not phase:
        xs_cat = np.concatenate(xs_all)
        x_lim = (float(xs_cat.min()), float(xs_cat.max()))
    ax.set_xlim(*x_lim)
    ax.set_ylim(*y_lim)


def plot_time_courses(plot_cfg: PlotConfig, out_dir: Path, series: dict[str, Series],
                      labels: dict[str, str], exact: Series | None = None) -> None:
    """Vykreslí časové průběhy kořisti P a dravce Q, jeden graf pro každou metodu.

    Klíč ``reference`` je řešení ``solve_ivp``, ostatní klíče metody s pevným krokem;
    ``exact``: přesné řešení (t, y) pro rozpoznání divergence (``fit_axes``).
    """
    colors = plot_cfg.colors
    n = len(series)
    fig, axes = plt.subplots(n, 1, figsize=(plot_cfg.figsize[0], 2.6 * n + 0.6),
                             squeeze=False, sharex=True)
    exact_ref = [] if exact is None else [(exact[0], exact[1][:, i]) for i in (0, 1)]
    for ax, (key, (t, y)) in zip(axes[:, 0], series.items()):
        lines = ax.plot(t, y[:, 0], color=colors.get("prey", "red"), label="Kořist P")
        lines += ax.plot(t, y[:, 1], color=colors.get("predator", "blue"), label="Dravec Q")
        fit_axes(ax, () if key == "reference" else lines, exact_ref)
        style_axes(ax, plot_cfg, "t [roky]" if ax is axes[-1, 0] else "", "Počet jedinců [–]",
                   f"Populace: {labels[key]}")
        ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper right")
    finish_figure(fig, plot_cfg, out_dir, "cv03_casove_prubehy")


def plot_phase(plot_cfg: PlotConfig, out_dir: Path, series: dict[str, Series],
               labels: dict[str, str], equilibrium: tuple[float, float] | None,
               exact: Series | None = None) -> None:
    """Vykreslí fázový diagram (P na ose x, Q na ose y) všech metod a rovnovážný stav
    (``exact``: přesné řešení (t, y) pro rozpoznání divergence, ``fit_axes``)."""
    colors = plot_cfg.colors
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    fixed = []
    for key, (_, y) in series.items():
        style = "--" if key == "reference" else "-"
        lines = ax.plot(y[:, 0], y[:, 1], style, color=colors.get(key, "black"),
                        label=labels[key])
        if key != "reference":
            fixed += lines
    if equilibrium is not None:
        ax.plot(*equilibrium, "k+", markersize=12, markeredgewidth=2,
                label=f"Rovnovážný stav ({fmt_g(equilibrium[0], 4)}; "
                      f"{fmt_g(equilibrium[1], 4)})")
    fit_axes(ax, fixed, [] if exact is None else [(exact[1][:, 0], exact[1][:, 1])],
             phase=True)
    style_axes(ax, plot_cfg, "Kořist P [–]", "Dravec Q [–]", "Fázový diagram")
    # pod grafem, aby legenda nezakryla trajektorie
    ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=2)
    finish_figure(fig, plot_cfg, out_dir, "cv03_fazovy_diagram")


def plot_cobweb(plot_cfg: PlotConfig, out_dir: Path, series: dict[str, Series],
                labels: dict[str, str], exact: Series | None = None) -> None:
    """Vykreslí Cobweb diagram: P(n+1) proti P(n) a Q(n+1) proti Q(n) pro každou metodu
    (``exact``: přesné řešení (t, y) pro rozpoznání divergence, ``fit_axes``)."""
    colors = plot_cfg.colors
    fig, axes = plt.subplots(1, 2, figsize=(plot_cfg.figsize[0] * 1.3, plot_cfg.figsize[1]))
    for col, (ax, name, symbol) in enumerate(zip(axes, ("Kořist", "Dravec"), ("P", "Q"))):
        fixed = []
        for key, (_, y) in series.items():
            fixed += ax.plot(y[:-1, col], y[1:, col], color=colors.get(key, "black"),
                             label=labels[key])
        # Obě osy jsou hodnoty téže veličiny: rozsah přesného řešení platí pro obě.
        fit_axes(ax, fixed, [] if exact is None else [(exact[1][:, col], exact[1][:, col])],
                 phase=True)
        style_axes(ax, plot_cfg, f"{symbol}(n) [–]", f"{symbol}(n+1) [–]",
                   f"Cobweb diagram: {name.lower()} {symbol}")
        ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper left")
    finish_figure(fig, plot_cfg, out_dir, "cv03_cobweb")


def plot_sweep(plot_cfg: PlotConfig, out_dir: Path, curves: list[tuple[float, np.ndarray]],
               parameter: str, exact: Sequence[np.ndarray] = ()) -> None:
    """Vykreslí fázové diagramy pro různé hodnoty jedné veličiny (jedna křivka na hodnotu,
    vlastní integrátor; ``exact``: přesná řešení y (m, 2) týchž případů, ``fit_axes``)."""
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    cmap = plt.get_cmap("viridis")
    fixed = []
    for i, (value, y) in enumerate(curves):
        fixed += ax.plot(y[:, 0], y[:, 1], color=cmap(i / max(1, len(curves) - 1)),
                         label=f"{parameter} = {fmt_g(value)}")
    fit_axes(ax, fixed, [(y[:, 0], y[:, 1]) for y in exact], phase=True)
    name = {"P0": "P(0)", "Q0": "Q(0)"}.get(parameter, parameter)
    style_axes(ax, plot_cfg, "Kořist P [–]", "Dravec Q [–]", f"Fázový diagram: změna {name}")
    ax.legend(fontsize=plot_cfg.font_size - 3, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    finish_figure(fig, plot_cfg, out_dir, "cv03_parametry")


def plot_three_species(plot_cfg: PlotConfig, out_dir: Path, variant: str, title: str,
                       numerical: Series | None, numerical_label: str,
                       reference: Series | None, ref_label: str,
                       exact: Series | None = None) -> None:
    """Vykreslí trojdruhový model: časové průběhy T, P, Q a tři fázové diagramy
    (``exact``: přesné řešení (t, y) pro rozpoznání divergence vlastního integrátoru,
    ``fit_axes``)."""
    colors = plot_cfg.colors
    names = ("Tráva T", "Ovce P", "Vlci Q")
    keys = ("grass", "prey", "predator")
    fig, axes = plt.subplots(2, 2, figsize=(plot_cfg.figsize[0] * 1.3,
                                            plot_cfg.figsize[1] * 1.6))
    ax = axes[0, 0]
    fixed = []
    for i, (name, key) in enumerate(zip(names, keys)):
        if numerical is not None:
            fixed += ax.plot(numerical[0], numerical[1][:, i], color=colors.get(key, "black"),
                             label=f"{name} ({numerical_label})")
        if reference is not None:
            every = max(1, len(reference[0]) // 60)
            ax.plot(reference[0], reference[1][:, i], "o", color=colors.get(key, "black"),
                    markersize=4, fillstyle="none", markevery=every,
                    label=f"{name} (solve_ivp, {ref_label})")
    fit_axes(ax, fixed, [] if exact is None else [(exact[0], exact[1][:, i]) for i in range(3)])
    style_axes(ax, plot_cfg, "t [roky]", "Počet [–]", "Časové průběhy")
    ax.legend(fontsize=plot_cfg.font_size - 4, loc="center right")
    pairs = ((0, 1), (0, 2), (1, 2))
    for ax, (i, j) in zip((axes[0, 1], axes[1, 0], axes[1, 1]), pairs):
        fixed = []
        for data, style, key in ((numerical, "-", "numerical"), (reference, "--", "reference")):
            if data is not None:
                lines = ax.plot(data[1][:, i], data[1][:, j], style,
                                color=colors.get(key, "black"),
                                label=numerical_label if key == "numerical"
                                else f"solve_ivp ({ref_label})")
                if key == "numerical":
                    fixed += lines
        fit_axes(ax, fixed, [] if exact is None else [(exact[1][:, i], exact[1][:, j])],
                 phase=True)
        style_axes(ax, plot_cfg, f"{names[i]} [–]", f"{names[j]} [–]",
                   f"Fázový diagram {names[i][-1]}–{names[j][-1]}")
        ax.legend(fontsize=plot_cfg.font_size - 4, loc="best")
    fig.suptitle(title, fontsize=plot_cfg.font_size + 2)
    finish_figure(fig, plot_cfg, out_dir, f"cv03_trojdruhovy_{variant}")


AUTOMATON_COLORS = {EMPTY: "white", SHEEP: "royalblue", WOLF: "red", BORDER: "dimgray"}


def plot_automaton(plot_cfg: PlotConfig, out_dir: Path, initial: np.ndarray,
                   final: np.ndarray, sheep: np.ndarray, wolves: np.ndarray,
                   last_iteration: int) -> None:
    """Vykreslí počáteční a koncový stav prostoru automatu a počty ovcí a vlků v čase."""
    colors = plot_cfg.colors
    values = sorted(AUTOMATON_COLORS)
    cmap = ListedColormap([AUTOMATON_COLORS[v] for v in values])
    norm = BoundaryNorm([v - 0.5 for v in values] + [values[-1] + 0.5], cmap.N)
    fig, axes = plt.subplots(1, 3, figsize=(plot_cfg.figsize[0] * 1.6, plot_cfg.figsize[1]),
                             gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for ax, grid, title in ((axes[0], initial, "Počáteční stav"),
                            (axes[1], final, f"Stav po iteraci {last_iteration}")):
        ax.imshow(grid, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=plot_cfg.font_size)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [Patch(facecolor=AUTOMATON_COLORS[v], edgecolor="black", label=label)
               for v, label in ((EMPTY, "prázdné"), (SHEEP, "ovce"), (WOLF, "vlk"),
                                (BORDER, "okraj"))]
    axes[1].legend(handles=handles, fontsize=plot_cfg.font_size - 3, loc="upper center",
                   bbox_to_anchor=(0.5, -0.02), ncol=2)
    ax = axes[2]
    iterations = np.arange(len(sheep))
    ax.plot(iterations, sheep, color=colors.get("sheep", "blue"), label="Ovce")
    ax.plot(iterations, wolves, color=colors.get("wolves", "red"), label="Vlci")
    fit_axes(ax)        # počty automatu jsou přesné
    style_axes(ax, plot_cfg, "Iterace [–]", "Počet jedinců [–]", "Populační automat")
    ax.legend(fontsize=plot_cfg.font_size - 2, loc="best")
    finish_figure(fig, plot_cfg, out_dir, "cv03_automat")
