"""Grafy; čísla v grafech mají desetinnou čárku.

Meze os (D77, ``fit_axes``) určují vykreslené průběhy, které nedivergují: analytické
řešení, kapacita K(t), řešení ``solve_ivp`` a průběhy metod s pevným krokem (vlastní
integrátor), pokud nedivergují. Průběh metody s pevným krokem se považuje za divergující,
má-li neplatné hodnoty nebo překročí-li rozsah přesného řešení (``solve_ivp`` s malou
tolerancí, nevykreslené) o víc než ``DIVERGENCE_TOL`` šířky tohoto rozsahu. Takový průběh
meze neurčuje, je oříznutý a v legendě má poznámku „(mimo rozsah)“. Práh 100 % je zvolený
měřením (WP-3.7): kmitání Eulerovy metody v okolí kapacity (krok 2,5 roku, úkol cvičení)
překročí rozsah o 25 % a zůstane celé vidět; divergující metody mají neplatné nebo
řádově větší hodnoty. Nevykreslené přesné řešení meze
neurčuje; jen když divergují všechny vykreslené průběhy, meze dá jeho rozsah. Časová osa
vždy pokrývá celý vykreslený interval. Pevné meze os se nepoužívají.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from .config import PlotConfig

Series = tuple[np.ndarray, np.ndarray]
AXIS_MARGIN = 0.05            # okraj osy y: podíl rozsahu dat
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


def finish_figure(fig: plt.Figure, plot_cfg: PlotConfig, out_dir: Path, name: str) -> None:
    """Uloží graf do ``out_dir`` (zapíná ``plotting.save``, soubor se přepíše), zobrazí ho
    v interaktivním prostředí a zavře."""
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
             reference: Iterable[Series] = ()) -> None:
    """Nastaví meze os podle vykreslených průběhů, které nedivergují (D77).

    ``fixed_step``: čáry metod s pevným krokem (vlastní integrátor); ostatní vykreslené
    čáry (kromě pomocných s ``gid`` ``GUIDE``) jsou přesné nebo referenční a meze určují
    vždy. ``reference``: data přesného řešení, podle kterých se pozná divergence.
    Divergující čára meze neurčuje a dostane v legendě poznámku „(mimo rozsah)“. Časová
    osa pokrývá právě všechna vykreslená data (bez okraje), osa y data s okrajem
    ``AXIS_MARGIN``.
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


def _population_figure(plot_cfg: PlotConfig, title: str, numerical: dict[str, Series],
                       labels: dict[str, str], h: float, line: Series | None,
                       line_key: str, line_label: str, reference: Series | None,
                       ref_label: str, exact: Series | None,
                       legend_below: bool = False) -> plt.Figure:
    """Vykreslí populaci: body metod s pevným krokem, jednu čáru a body solve_ivp.

    ``exact``: přesné řešení (nevykreslené), podle kterého ``fit_axes`` pozná divergenci
    metod s pevným krokem.
    """
    colors = plot_cfg.colors
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    fixed = []
    for method, (t, p) in numerical.items():
        fixed += ax.plot(t, p, "x", color=colors.get(method, "black"), markersize=6,
                         markeredgewidth=1.5,
                         label=f"{labels[method]} (h = {fmt_g(h)} {year_unit(h)})")
    if line is not None:
        ax.plot(line[0], line[1], "-", color=colors.get(line_key, "blue"), linewidth=2,
                label=line_label)
    if reference is not None:
        # Nejvýše asi 120 značek: s omezeným krokem řešiče (max_step) má výstup tisíce bodů.
        every = max(1, len(reference[0]) // 120)
        ax.plot(reference[0], reference[1], "o", color=colors.get("reference", "cyan"),
                markersize=5, fillstyle="none", markevery=every,
                label=f"solve_ivp ({ref_label})")
    fit_axes(ax, fixed, [] if exact is None else [exact])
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
                    reference: Series | None, ref_label: str,
                    exact: Series | None = None) -> None:
    """Vykreslí do jednoho grafu metody s pevným krokem, analytické řešení a solve_ivp
    (``exact``: přesné řešení pro rozpoznání divergence, ``fit_axes``)."""
    fig = _population_figure(plot_cfg, "Populace: srovnání numerických metod", numerical,
                             labels, h, analytical, "analytical", "Analytické řešení",
                             reference, ref_label, exact)
    finish_figure(fig, plot_cfg, out_dir, "cv02_srovnani_metod")


def plot_variable_capacity(plot_cfg: PlotConfig, out_dir: Path, numerical: dict[str, Series],
                           labels: dict[str, str], h: float, capacity: Series | None,
                           reference: Series | None, ref_label: str,
                           exact: Series | None = None) -> None:
    """Vykreslí populaci s proměnnou kapacitou K(t) a průběh kapacity (``exact``: přesné
    řešení pro rozpoznání divergence, ``fit_axes``)."""
    fig = _population_figure(plot_cfg, "Populace s proměnnou kapacitou K(t)", numerical,
                             labels, h, capacity, "capacity", "Kapacita K(t)",
                             reference, ref_label, exact, legend_below=True)
    finish_figure(fig, plot_cfg, out_dir, "cv02_promenna_kapacita")
