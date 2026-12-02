"""Grafy; čísla v grafech mají desetinnou čárku."""

from __future__ import annotations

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
    """Uloží graf (zapíná ``plotting.save``), zobrazí ho v interaktivním prostředí a zavře."""
    fig.tight_layout()
    if plot_cfg.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=plot_cfg.dpi)
        print(f"Graf uložen: graphs/{path.name}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def limit_range(ax: plt.Axes, axis: str, values: list[np.ndarray],
                trusted: list[np.ndarray]) -> None:
    """Omezí osu na rozsah spolehlivých průběhů, když metoda s pevným krokem diverguje.

    Bez omezení by jediná nekonečná nebo obrovská hodnota (nestabilní výpočet s příliš
    velkým krokem) zploštila všechny ostatní průběhy.
    """
    if not trusted or not values:
        return
    lo = min(float(np.min(v)) for v in trusted)
    hi = max(float(np.max(v)) for v in trusted)
    span = max(hi - lo, 1e-12)
    bad = any(not np.all(np.isfinite(v)) or np.max(np.abs(v - (lo + hi) / 2)) > 2 * span
              for v in values)
    if bad:
        (ax.set_xlim if axis == "x" else ax.set_ylim)(lo - 0.3 * span, hi + 0.3 * span)


def plot_time_courses(plot_cfg: PlotConfig, out_dir: Path, series: dict[str, Series],
                      labels: dict[str, str]) -> None:
    """Vykreslí časové průběhy kořisti P a dravce Q, jeden graf pro každou metodu."""
    colors = plot_cfg.colors
    n = len(series)
    fig, axes = plt.subplots(n, 1, figsize=(plot_cfg.figsize[0], 2.6 * n + 0.6),
                             squeeze=False, sharex=True)
    trusted = [y for key, (_, y) in series.items() if key == "reference"]
    for ax, (key, (t, y)) in zip(axes[:, 0], series.items()):
        ax.plot(t, y[:, 0], color=colors.get("prey", "red"), label="Kořist P")
        ax.plot(t, y[:, 1], color=colors.get("predator", "blue"), label="Dravec Q")
        limit_range(ax, "y", [y], [v for v in trusted if v is not y])
        style_axes(ax, plot_cfg, "t [roky]" if ax is axes[-1, 0] else "", "Počet jedinců [–]",
                   f"Populace: {labels[key]}")
        ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper right")
    finish_figure(fig, plot_cfg, out_dir, "cv03_casove_prubehy")


def plot_phase(plot_cfg: PlotConfig, out_dir: Path, series: dict[str, Series],
               labels: dict[str, str], equilibrium: tuple[float, float] | None) -> None:
    """Vykreslí fázový diagram (P na ose x, Q na ose y) všech metod a rovnovážný stav."""
    colors = plot_cfg.colors
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    for key, (_, y) in series.items():
        style = "--" if key == "reference" else "-"
        ax.plot(y[:, 0], y[:, 1], style, color=colors.get(key, "black"), label=labels[key])
    if equilibrium is not None:
        ax.plot(*equilibrium, "k+", markersize=12, markeredgewidth=2,
                label=f"Rovnovážný stav ({fmt_g(equilibrium[0], 4)}; "
                      f"{fmt_g(equilibrium[1], 4)})")
    trusted = [y for key, (_, y) in series.items() if key == "reference"]
    limit_range(ax, "x", [y[:, 0] for _, y in series.values()], [y[:, 0] for y in trusted])
    limit_range(ax, "y", [y[:, 1] for _, y in series.values()], [y[:, 1] for y in trusted])
    style_axes(ax, plot_cfg, "Kořist P [–]", "Dravec Q [–]", "Fázový diagram")
    # pod grafem, aby legenda nezakryla trajektorie
    ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              ncol=2)
    finish_figure(fig, plot_cfg, out_dir, "cv03_fazovy_diagram")


def plot_cobweb(plot_cfg: PlotConfig, out_dir: Path, series: dict[str, Series],
                labels: dict[str, str]) -> None:
    """Vykreslí Cobweb diagram: P(n+1) proti P(n) a Q(n+1) proti Q(n) pro každou metodu."""
    colors = plot_cfg.colors
    fig, axes = plt.subplots(1, 2, figsize=(plot_cfg.figsize[0] * 1.3, plot_cfg.figsize[1]))
    for col, (ax, name, symbol) in enumerate(zip(axes, ("Kořist", "Dravec"), ("P", "Q"))):
        for key, (_, y) in series.items():
            ax.plot(y[:-1, col], y[1:, col], color=colors.get(key, "black"), label=labels[key])
        style_axes(ax, plot_cfg, f"{symbol}(n) [–]", f"{symbol}(n+1) [–]",
                   f"Cobweb diagram: {name.lower()} {symbol}")
        ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper left")
    finish_figure(fig, plot_cfg, out_dir, "cv03_cobweb")


def plot_sweep(plot_cfg: PlotConfig, out_dir: Path, curves: list[tuple[float, np.ndarray]],
               parameter: str) -> None:
    """Vykreslí fázové diagramy pro různé hodnoty jedné veličiny (jedna křivka na hodnotu)."""
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    cmap = plt.get_cmap("viridis")
    for i, (value, y) in enumerate(curves):
        ax.plot(y[:, 0], y[:, 1], color=cmap(i / max(1, len(curves) - 1)),
                label=f"{parameter} = {fmt_g(value)}")
    name = {"P0": "P(0)", "Q0": "Q(0)"}.get(parameter, parameter)
    style_axes(ax, plot_cfg, "Kořist P [–]", "Dravec Q [–]", f"Fázový diagram: změna {name}")
    ax.legend(fontsize=plot_cfg.font_size - 3, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    finish_figure(fig, plot_cfg, out_dir, "cv03_parametry")


def plot_three_species(plot_cfg: PlotConfig, out_dir: Path, variant: str, title: str,
                       numerical: Series | None, numerical_label: str,
                       reference: Series | None, ref_label: str) -> None:
    """Vykreslí trojdruhový model: časové průběhy T, P, Q a tři fázové diagramy."""
    colors = plot_cfg.colors
    names = ("Tráva T", "Ovce P", "Vlci Q")
    keys = ("grass", "prey", "predator")
    fig, axes = plt.subplots(2, 2, figsize=(plot_cfg.figsize[0] * 1.3,
                                            plot_cfg.figsize[1] * 1.6))
    ax = axes[0, 0]
    for i, (name, key) in enumerate(zip(names, keys)):
        if numerical is not None:
            ax.plot(numerical[0], numerical[1][:, i], color=colors.get(key, "black"),
                    label=f"{name} ({numerical_label})")
        if reference is not None:
            every = max(1, len(reference[0]) // 60)
            ax.plot(reference[0], reference[1][:, i], "o", color=colors.get(key, "black"),
                    markersize=4, fillstyle="none", markevery=every,
                    label=f"{name} (solve_ivp, {ref_label})")
    style_axes(ax, plot_cfg, "t [roky]", "Počet [–]", "Časové průběhy")
    ax.legend(fontsize=plot_cfg.font_size - 4, loc="center right")
    pairs = ((0, 1), (0, 2), (1, 2))
    for ax, (i, j) in zip((axes[0, 1], axes[1, 0], axes[1, 1]), pairs):
        for data, style, key in ((numerical, "-", "numerical"), (reference, "--", "reference")):
            if data is not None:
                ax.plot(data[1][:, i], data[1][:, j], style, color=colors.get(key, "black"),
                        label=numerical_label if key == "numerical" else f"solve_ivp ({ref_label})")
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
    style_axes(ax, plot_cfg, "Iterace [–]", "Počet jedinců [–]", "Populační automat")
    ax.legend(fontsize=plot_cfg.font_size - 2, loc="best")
    finish_figure(fig, plot_cfg, out_dir, "cv03_automat")
