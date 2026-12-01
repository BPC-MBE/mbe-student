"""Grafy; čísla v grafech mají desetinnou čárku."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from .config import PlotConfig

Series = tuple[np.ndarray, np.ndarray]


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


def finish_figure(fig: plt.Figure, plot_cfg: PlotConfig, out_dir: Path, name: str) -> None:
    """Uloží graf (zapíná ``plotting.save``), zobrazí ho v interaktivním prostředí a zavře."""
    if plot_cfg.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{name}.png"
        fig.savefig(path, dpi=plot_cfg.dpi)
        print(f"Graf uložen: graphs/{path.name}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def limit_y_range(ax: plt.Axes, numerical: dict[str, Series],
                  trusted: list[Series | None]) -> None:
    """Omezí osu y na rozsah spojitého řešení, když metoda s pevným krokem diverguje.

    Bez omezení by jediná nekonečná nebo obrovská hodnota (nestabilní metoda s příliš
    velkým krokem) zploštila všechny ostatní průběhy.
    """
    values = [s[1] for s in trusted if s is not None]
    if not values or not numerical:
        return
    lo = min(float(np.min(v)) for v in values)
    hi = max(float(np.max(v)) for v in values)
    span = max(hi - lo, 1e-12)
    bad = any(not np.all(np.isfinite(p)) or np.max(np.abs(p - (lo + hi) / 2)) > 2 * span
              for _, p in numerical.values())
    if bad:
        ax.set_ylim(lo - 0.5 * span, hi + 0.5 * span)


def _population_figure(plot_cfg: PlotConfig, title: str, numerical: dict[str, Series],
                       labels: dict[str, str], h: float, line: Series | None,
                       line_key: str, line_label: str, reference: Series | None,
                       ref_label: str, legend_below: bool = False) -> plt.Figure:
    """Vykreslí populaci: body metod s pevným krokem, jednu čáru a body solve_ivp."""
    colors = plot_cfg.colors
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    for method, (t, p) in numerical.items():
        ax.plot(t, p, "x", color=colors.get(method, "black"), markersize=6,
                markeredgewidth=1.5, label=f"{labels[method]} (h = {fmt_g(h)} {year_unit(h)})")
    if line is not None:
        ax.plot(line[0], line[1], "-", color=colors.get(line_key, "blue"), linewidth=2,
                label=line_label)
    if reference is not None:
        # Nejvýše asi 120 značek: s omezeným krokem řešiče (max_step) má výstup tisíce bodů.
        every = max(1, len(reference[0]) // 120)
        ax.plot(reference[0], reference[1], "o", color=colors.get("reference", "cyan"),
                markersize=5, fillstyle="none", markevery=every,
                label=f"solve_ivp ({ref_label})")
    limit_y_range(ax, numerical, [line, reference])
    ax.set_xlabel("t [roky]", fontsize=plot_cfg.font_size)
    ax.set_ylabel("Počet jedinců P [–]", fontsize=plot_cfg.font_size)
    ax.set_title(title, fontsize=plot_cfg.font_size + 2)
    ax.xaxis.set_major_formatter(CommaFormatter())
    ax.yaxis.set_major_formatter(CommaFormatter())
    ax.grid(True)
    if legend_below:  # pod grafem, aby legenda nezakryla kmitající průběhy
        ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.14), ncol=2)
    else:  # vpravo dole jako v MATLABu ('Location', 'se')
        ax.legend(fontsize=plot_cfg.font_size - 2, loc="lower right")
    fig.tight_layout()
    return fig


def plot_comparison(plot_cfg: PlotConfig, out_dir: Path, numerical: dict[str, Series],
                    labels: dict[str, str], h: float, analytical: Series | None,
                    reference: Series | None, ref_label: str) -> None:
    """Vykreslí do jednoho grafu metody s pevným krokem, analytické řešení a solve_ivp."""
    fig = _population_figure(plot_cfg, "Populace: srovnání numerických metod", numerical,
                             labels, h, analytical, "analytical", "Analytické řešení",
                             reference, ref_label)
    finish_figure(fig, plot_cfg, out_dir, "cv02_srovnani_metod")


def plot_variable_capacity(plot_cfg: PlotConfig, out_dir: Path, numerical: dict[str, Series],
                           labels: dict[str, str], h: float, capacity: Series | None,
                           reference: Series | None, ref_label: str) -> None:
    """Vykreslí populaci s proměnnou kapacitou K(t) a průběh kapacity."""
    fig = _population_figure(plot_cfg, "Populace s proměnnou kapacitou K(t)", numerical,
                             labels, h, capacity, "capacity", "Kapacita K(t)",
                             reference, ref_label, legend_below=True)
    finish_figure(fig, plot_cfg, out_dir, "cv02_promenna_kapacita")
