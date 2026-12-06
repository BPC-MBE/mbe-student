"""Grafy; čísla v grafech mají desetinnou čárku.

Meze os (D77, ``fit_axes``) určují vykreslené průběhy, které nedivergují: analytické
řešení, řešení ``solve_ivp`` a diskrétní simulace vlastním integrátorem s pevným krokem,
pokud nediverguje. Diskrétní simulace se považuje za divergující, má-li neplatné hodnoty
nebo překročí-li rozsah analytického (přesného) řešení o víc než ``DIVERGENCE_TOL`` šířky
tohoto rozsahu. Takový průběh meze neurčuje, je oříznutý a v legendě má poznámku
„(mimo rozsah)“. Práh 100 % je zvolený měřením (WP-3.7): kmitání Eulerovy metody kolem
teploty okolí (krok 3 h, úkol cvičení) překročí rozsah o 51 % a zůstane celé vidět,
divergence s krokem 5 h o 1040 %. Časová osa vždy pokrývá celý vykreslený interval. Pevné meze os se
nepoužívají.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from .config import PlotConfig

Reference = tuple[np.ndarray, np.ndarray]  # přesné řešení (t, y) pro test divergence
AXIS_MARGIN = 0.05            # okraj osy y: podíl rozsahu dat
DIVERGENCE_TOL = 1.0          # divergence: překročení rozsahu reference o víc než jeho šířku
OUT_OF_RANGE = " (mimo rozsah)"
GUIDE = "guide"               # gid pomocných čar, meze neovlivní


def fmt_g(value: float, digits: int = 3) -> str:
    """Vrátí číslo v obecném tvaru s desetinnou čárkou (např. 0,1) pro popisky grafů."""
    return f"{value:.{digits}g}".replace(".", ",")


class CommaFormatter(ticker.ScalarFormatter):
    """Popisky os s desetinnou čárkou."""

    def __init__(self) -> None:
        super().__init__(useOffset=False, useMathText=False)

    def __call__(self, x: float, pos: int | None = None) -> str:
        return super().__call__(x, pos).replace(".", ",")


def _finite(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    return y[np.isfinite(y)]


def _span(lo: float, hi: float) -> tuple[float, float]:
    """Rozšíří interval o okraj; nulový rozsah (konstanta) dostane okraj podle velikosti."""
    pad = AXIS_MARGIN * (hi - lo) if hi > lo else AXIS_MARGIN * (abs(hi) or 1.0)
    return lo - pad, hi + pad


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
             reference: Iterable[Reference] = ()) -> None:
    """Nastaví meze os podle vykreslených průběhů, které nedivergují (D77).

    ``fixed_step``: čáry vlastního integrátoru s pevným krokem; ostatní vykreslené čáry
    (kromě pomocných s ``gid`` ``GUIDE``) jsou přesné nebo referenční a meze určují vždy.
    ``reference``: data přesného řešení, podle kterých se pozná divergence. Divergující
    čára meze neurčuje a dostane v legendě poznámku „(mimo rozsah)“. Časová osa pokrývá
    právě všechna vykreslená data (bez okraje), osa y data s okrajem ``AXIS_MARGIN``.
    """
    fixed = set(fixed_step)
    ref = [y for y in (_finite(y) for _, y in reference) if y.size]
    envelope = ((float(min(y.min() for y in ref)), float(max(y.max() for y in ref)))
                if ref else None)
    xs, ys = [], []
    for line in ax.get_lines():
        if line.get_gid() == GUIDE:
            continue
        x, y = _finite(line.get_xdata()), _finite(line.get_ydata())
        if not x.size:
            continue
        xs.append(x)
        if line in fixed and diverges(line.get_ydata(), envelope):
            line.set_label(str(line.get_label()) + OUT_OF_RANGE)
        elif y.size:
            ys.append(y)
    if not xs:
        return
    if ys:
        lo, hi = _span(float(min(y.min() for y in ys)), float(max(y.max() for y in ys)))
    elif envelope is not None:      # všechny vykreslené průběhy divergují
        lo, hi = _span(*envelope)
    else:
        return
    xs_all = np.concatenate(xs)
    ax.set_xlim(float(xs_all.min()), float(xs_all.max()))
    ax.set_ylim(lo, hi)


def finish_figure(fig: plt.Figure, plot_cfg: PlotConfig, out_dir: Path, name: str) -> None:
    """Uloží graf do ``out_dir`` (zapíná ``plotting.save``, soubor se přepíše), zobrazí ho
    v interaktivním prostředí a zavře."""
    if plot_cfg.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.png", dpi=plot_cfg.dpi)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def plot_comparison(plot_cfg: PlotConfig, out_dir: Path, method_label: str, h: float,
                    t_num: np.ndarray, tau_num: np.ndarray,
                    t_ana: np.ndarray, tau_ana: np.ndarray,
                    t_ref: np.ndarray, tau_ref: np.ndarray, ref_label: str) -> None:
    """Vykreslí do jednoho grafu diskrétní simulaci, analytické řešení a solve_ivp.

    Meze os určuje ``fit_axes``; o divergenci diskrétní simulace rozhoduje analytické řešení.
    """
    colors = plot_cfg.colors
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    fixed = ax.plot(t_num, tau_num, "x", color=colors.get("numerical", "red"), markersize=6,
                    markeredgewidth=1.5,
                    label=f"Diskrétní simulace ({method_label}, h = {fmt_g(h)} h)")
    ax.plot(t_ana, tau_ana, "-", color=colors.get("analytical", "blue"), linewidth=2,
            label="Analytické řešení")
    ax.plot(t_ref, tau_ref, "o", color=colors.get("reference", "green"), markersize=5,
            fillstyle="none", label=f"solve_ivp ({ref_label})")
    fit_axes(ax, fixed, [(t_ana, tau_ana)])      # analytické řešení je přesné
    ax.set_xlabel("t [h]", fontsize=plot_cfg.font_size)
    ax.set_ylabel("τ [°C]", fontsize=plot_cfg.font_size)
    ax.set_title("Průběh teploty tělesa", fontsize=plot_cfg.font_size + 2)
    ax.xaxis.set_major_formatter(CommaFormatter())
    ax.yaxis.set_major_formatter(CommaFormatter())
    ax.grid(True)
    ax.legend(fontsize=plot_cfg.font_size)
    fig.tight_layout()
    finish_figure(fig, plot_cfg, out_dir, "cv01_prubeh_teploty")
