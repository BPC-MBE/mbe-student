"""Grafy; čísla v grafech mají desetinnou čárku."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from .config import PlotConfig


def fmt_g(value: float, digits: int = 3) -> str:
    """Vrátí číslo v obecném tvaru s desetinnou čárkou (např. 0,1) pro popisky grafů."""
    return f"{value:.{digits}g}".replace(".", ",")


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


def plot_comparison(plot_cfg: PlotConfig, out_dir: Path, method_label: str, h: float,
                    t_num: np.ndarray, tau_num: np.ndarray,
                    t_ana: np.ndarray, tau_ana: np.ndarray,
                    t_ref: np.ndarray, tau_ref: np.ndarray, ref_label: str) -> None:
    """Vykreslí do jednoho grafu diskrétní simulaci, analytické řešení a solve_ivp."""
    colors = plot_cfg.colors
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    ax.plot(t_num, tau_num, "x", color=colors.get("numerical", "red"), markersize=6,
            markeredgewidth=1.5, label=f"Diskrétní simulace ({method_label}, h = {fmt_g(h)} h)")
    ax.plot(t_ana, tau_ana, "-", color=colors.get("analytical", "blue"), linewidth=2,
            label="Analytické řešení")
    ax.plot(t_ref, tau_ref, "o", color=colors.get("reference", "green"), markersize=5,
            fillstyle="none", label=f"solve_ivp ({ref_label})")
    ax.set_xlabel("t [h]", fontsize=plot_cfg.font_size)
    ax.set_ylabel("τ [°C]", fontsize=plot_cfg.font_size)
    ax.set_title("Průběh teploty tělesa", fontsize=plot_cfg.font_size + 2)
    ax.xaxis.set_major_formatter(CommaFormatter())
    ax.yaxis.set_major_formatter(CommaFormatter())
    ax.grid(True)
    ax.legend(fontsize=plot_cfg.font_size)
    fig.tight_layout()
    finish_figure(fig, plot_cfg, out_dir, "cv01_prubeh_teploty")
