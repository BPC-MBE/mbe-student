"""Grafy; čísla v grafech mají desetinnou čárku.

Meze os (D77, ``fit_axes``) určují vykreslené průběhy, které nedivergují: řešení
``solve_ivp``, analytické řešení, tabulka zadání, terapeutické rozmezí a průběhy vlastního
integrátoru s pevným krokem, které nedivergují. Průběh vlastního integrátoru se považuje
za divergující, má-li neplatné hodnoty nebo překročí-li rozsah přesného řešení (analytické
řešení po úsecích nebo ``solve_ivp`` s omezeným krokem, i nevykreslené) o víc než
``DIVERGENCE_TOL`` šířky tohoto rozsahu. Takový průběh meze neurčuje, je oříznutý
a v legendě má poznámku „(mimo rozsah)“. Práh 100 % je společný všem cvičením (D78):
odchylka stabilní, ale nepřesné metody zůstane celá vidět (Eulerova metoda s krokem
0,1 h se u opakované infúze léčiva Meronem 1 g liší od přesného řešení nejvýše o 2,7 %
rozsahu), nestabilní krok (Eulerova metoda s krokem 2,5 h, kdy |1 − ke·h| > 1) jej
překročí několikanásobně.
Nevykreslená reference meze neurčuje; jen když divergují všechny vykreslené průběhy
osy, meze dá její rozsah. Časová osa vždy pokrývá celý vykreslený interval. Pevné meze
os se nepoužívají. Na logaritmické ose (``Panel.log_y``) se okraj počítá z rozsahu
logaritmů kladných hodnot.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from .config import PlotConfig

Reference = tuple[np.ndarray, np.ndarray]  # přesná reference (t, y) pro test divergence
AXIS_MARGIN = 0.05            # okraj osy y: podíl rozsahu dat
DIVERGENCE_TOL = 1.0          # divergence: překročení rozsahu reference o víc než jeho šířku
OUT_OF_RANGE = " (mimo rozsah)"
GUIDE = "guide"               # gid pomocných čar, meze neovlivní

# Styl průběhů podle druhu: vlastní integrátor (pevný krok), solve_ivp, analytické
# řešení, tabulka zadání (meze koncentrace), body tabulky a vodorovná mez rozmezí.
# Data tabulky se neořezávají okrajem os (clip_on): bod nebo úsečka v čase konce simulace
# leží na pravém okraji časové osy (bez okraje, D77) a byla by vidět jen z poloviny.
STYLES = {
    "numerical": {"linestyle": "-", "linewidth": 2.0},
    "reference": {"linestyle": "--", "linewidth": 1.5},
    "analytical": {"linestyle": ":", "linewidth": 2.0},
    "table": {"linestyle": "-", "linewidth": 3.0, "solid_capstyle": "butt", "clip_on": False},
    "points": {"linestyle": "none", "marker": "o", "markersize": 6, "clip_on": False},
    "fitdata": {"linestyle": "none", "marker": "x", "markersize": 9, "markeredgewidth": 2,
                "clip_on": False},
    "limit": {"linestyle": "-.", "linewidth": 1.2},
    "step": {"linestyle": "-", "linewidth": 1.5, "drawstyle": "steps-post"},
}


def fmt_g(value: float, digits: int = 3) -> str:
    """Vrátí číslo v obecném tvaru s desetinnou čárkou (např. 0,1) pro popisky grafů."""
    return f"{value:.{digits}g}".replace(".", ",")


class CommaFormatter(ticker.ScalarFormatter):
    """Popisky os s desetinnou čárkou."""

    def __init__(self) -> None:
        super().__init__(useOffset=False, useMathText=False)

    def __call__(self, x: float, pos: int | None = None) -> str:
        return super().__call__(x, pos).replace(".", ",")


def log_label(x: float, pos: int | None = None) -> str:
    """Popisek logaritmické osy s desetinnou čárkou (0,05; 0,1; 2; 10)."""
    return f"{x:.10g}".replace(".", ",")


def _finite(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float).ravel()
    return y[np.isfinite(y)]


def _span(lo: float, hi: float) -> tuple[float, float]:
    """Rozšíří interval o okraj; nulový rozsah (konstanta) dostane okraj podle velikosti."""
    pad = AXIS_MARGIN * (hi - lo) if hi > lo else AXIS_MARGIN * (abs(hi) or 1.0)
    return lo - pad, hi + pad


def _log_span(lo: float, hi: float) -> tuple[float, float]:
    """Okraj logaritmické osy: ``AXIS_MARGIN`` rozsahu logaritmů (kladné lo, hi)."""
    low, high = _span(float(np.log10(lo)), float(np.log10(hi)))
    return 10.0 ** low, 10.0 ** high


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
             reference: Iterable[Reference] = (), log: bool = False) -> None:
    """Nastaví meze os podle vykreslených průběhů, které nedivergují (D77).

    ``fixed_step``: čáry vlastního integrátoru s pevným krokem; ostatní vykreslené čáry
    (kromě pomocných s ``gid`` ``GUIDE``) jsou přesné, referenční nebo data zadání a meze
    určují vždy. ``reference``: data přesného řešení, podle kterých se pozná divergence.
    Divergující čára meze neurčuje a dostane v legendě poznámku „(mimo rozsah)“. Časová
    osa pokrývá právě všechna vykreslená data (bez okraje), osa y data s okrajem
    ``AXIS_MARGIN``. ``log``: osa y je logaritmická; meze určují kladné hodnoty a okraj
    je ``AXIS_MARGIN`` rozsahu jejich logaritmů (o divergenci se rozhoduje stejně).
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
        if log:
            y = y[y > 0]
        if line in fixed and diverges(line.get_ydata(), envelope):
            line.set_label(str(line.get_label()) + OUT_OF_RANGE)
        elif y.size:
            ys.append(y)
    if not xs:
        return
    span = _log_span if log else _span
    if ys:
        lo, hi = span(float(min(y.min() for y in ys)), float(max(y.max() for y in ys)))
    elif envelope is not None and (not log or envelope[0] > 0):   # všechny divergují
        lo, hi = span(*envelope)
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


@dataclass
class Curve:
    """Jeden vykreslený průběh: data, popisek, druh (klíč ``STYLES``) a barva.

    Druh ``numerical`` je průběh vlastního integrátoru s pevným krokem (o divergenci
    rozhoduje ``fit_axes``); ``table`` a ``points`` jsou data zadání a popisek se uvádí
    jen jednou za graf.
    """

    t: np.ndarray
    y: np.ndarray
    label: str
    kind: str
    color: str


@dataclass
class Panel:
    """Jedna osa grafu: nadpis, popisek osy y, průběhy a přesné řešení pro divergenci.

    ``t_from`` > 0 vykreslí jen část průběhů od tohoto času (detail konce průběhu);
    ``log_y`` = True dá ose y logaritmické měřítko (exponenciální pokles je přímka a malé
    koncentrace na konci průběhu jsou čitelné).
    """

    title: str
    ylabel: str
    curves: list[Curve] = field(default_factory=list)
    exact: list[Reference] = field(default_factory=list)
    t_from: float = 0.0
    log_y: bool = False


def _window(t: np.ndarray, y: np.ndarray, t_from: float) -> tuple[np.ndarray, np.ndarray]:
    """Vrátí část průběhu od času ``t_from``."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    mask = t >= t_from - 1e-12
    return t[mask], y[mask]


def plot_panels(plot_cfg: PlotConfig, out_dir: Path, name: str, title: str,
                panels: Sequence[Panel]) -> None:
    """Vykreslí osy pod sebou a uloží graf ``name``; legenda je vpravo vedle osy.

    Prázdné osy (bez průběhů, např. nedoplněný úkol) se vynechají; nezbude-li žádná,
    graf nevznikne.
    """
    panels = [p for p in panels if p.curves]
    if not panels:
        return
    width, height = plot_cfg.figsize
    fig, axes = plt.subplots(len(panels), 1, squeeze=False,
                             figsize=(width, height * (0.6 + 0.4 * len(panels))))
    for ax, panel in zip(axes[:, 0], panels):
        fixed, labelled = [], set()
        if panel.log_y:
            ax.set_yscale("log")
        for curve in panel.curves:
            t, y = _window(curve.t, curve.y, panel.t_from)
            if not t.size:
                continue
            label = curve.label if curve.label not in labelled else "_nolegend_"
            labelled.add(curve.label)
            line, = ax.plot(t, y, color=curve.color, label=label, **STYLES[curve.kind])
            if curve.kind == "numerical":
                fixed.append(line)
        fit_axes(ax, fixed, [_window(t, y, panel.t_from) for t, y in panel.exact],
                 log=panel.log_y)
        ax.set_title(panel.title, fontsize=plot_cfg.font_size)
        ax.set_ylabel(panel.ylabel, fontsize=plot_cfg.font_size)
        ax.set_xlabel("t [h]", fontsize=plot_cfg.font_size)
        ax.xaxis.set_major_formatter(CommaFormatter())
        if panel.log_y:     # popisky v násobcích 1, 2 a 5 řádu (rozsah pod řád: hustší)
            low, high = ax.get_ylim()
            subs = ((1.0, 2.0, 5.0) if high >= 10.0 * low
                    else (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0))
            ax.yaxis.set_major_locator(ticker.LogLocator(base=10.0, subs=subs))
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(log_label))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
            ax.grid(True, which="minor", alpha=0.3)
        else:
            ax.yaxis.set_major_formatter(CommaFormatter())
        ax.grid(True)
        ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper left",
                  bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.suptitle(title, fontsize=plot_cfg.font_size + 2)
    fig.tight_layout()
    finish_figure(fig, plot_cfg, out_dir, name)


def table_curves(t: Sequence[float], low: Sequence[float], high: Sequence[float],
                 color: str, label: str | None = None) -> list[Curve]:
    """Vrátí průběhy pro tabulku zadání: svislou úsečku rozmezí v každém čase, nebo bod,
    je-li dolní a horní mez shodná (naměřená hodnota). Výchozí popisek: „Tabulka zadání“,
    má-li tabulka rozmezí, jinak „Naměřené hodnoty“."""
    if label is None:
        ranges = any(lo != hi for lo, hi in zip(low, high))
        label = "Tabulka zadání" if ranges else "Naměřené hodnoty"
    curves = []
    for ti, lo, hi in zip(t, low, high):
        if lo == hi:
            curves.append(Curve(np.array([ti]), np.array([lo]), label, "points", color))
        else:
            curves.append(Curve(np.array([ti, ti]), np.array([lo, hi]), label, "table",
                                color))
    return curves
