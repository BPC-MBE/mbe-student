"""Grafy; čísla v grafech mají desetinnou čárku.

Meze os (D77, ``fit_axes``) určují jen vykreslené průběhy, které nedivergují: přesný průtok
Q(t), objem, vykreslené řešení ``solve_ivp`` a průběhy vlastního integrátoru s pevným
krokem, které nedivergují. Průběh vlastního integrátoru se považuje za divergující, má-li
neplatné hodnoty nebo překročí-li rozsah přesné reference (``solve_ivp`` s omezeným krokem
a tolerancí, i nevykreslené) o víc než ``DIVERGENCE_TOL`` šířky tohoto rozsahu. Takový
průběh meze neurčuje, je oříznutý a v legendě má poznámku „(mimo rozsah)“. Práh 100 % je
společný všem cvičením (D78): odchylka stabilní, ale nepřesné metody zůstane celá vidět
(Eulerova metoda dvoubuněčného modelu s krokem 0,01 s překročí rozsah o 31 %), nestabilní
krok 0,015 s jej překročí o víc než 10⁵ %. Nevykreslená reference meze neurčuje; jen když
divergují všechny vykreslené průběhy osy, meze dá její rozsah. Časová osa vždy pokrývá
celý vykreslený interval. Pevné meze os se nepoužívají.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import ticker

from .config import PlotConfig

Series = tuple[np.ndarray, np.ndarray]  # časy t (m,) a stavy y (m, d)
Reference = tuple[np.ndarray, np.ndarray]  # přesná reference (x, y) pro test divergence
L_PER_S_TO_L_PER_MIN = 60.0
ML_PER_L = 1000.0
AXIS_MARGIN = 0.05            # okraj osy y: podíl rozsahu dat
DIVERGENCE_TOL = 1.0          # divergence: překročení rozsahu reference o víc než jeho šířku
OUT_OF_RANGE = " (mimo rozsah)"
GUIDE = "guide"               # gid pomocných čar (osa nuly, konec systoly), meze neovlivní


def fmt_g(value: float, digits: int = 3) -> str:
    """Vrátí číslo v obecném tvaru s desetinnou čárkou (např. 0,001) pro popisky grafů."""
    return f"{value:.{digits}g}".replace(".", ",")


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


def _finite(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok]


def _span(lo: float, hi: float) -> tuple[float, float]:
    """Rozšíří interval o okraj; nulový rozsah (konstanta) dostane okraj podle velikosti."""
    pad = AXIS_MARGIN * (hi - lo) if hi > lo else max(AXIS_MARGIN * abs(hi), 1.0)
    return lo - pad, hi + pad


def diverges(y: np.ndarray, envelope: tuple[float, float] | None) -> bool:
    """True, má-li průběh neplatné hodnoty nebo překročí-li rozsah ``envelope`` přesné
    reference o víc než ``DIVERGENCE_TOL`` jeho šířky."""
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)):
        return True
    if envelope is None or not y.size:
        return False
    lo, hi = envelope
    tol = DIVERGENCE_TOL * (hi - lo if hi > lo else max(abs(hi), 1.0))
    return bool(y.min() < lo - tol or y.max() > hi + tol)


def fit_axes(ax: plt.Axes, fixed_step: Sequence[matplotlib.lines.Line2D] = (),
             reference: Iterable[Reference] = ()) -> None:
    """Nastaví meze os podle vykreslených průběhů, které nedivergují (D77).

    ``fixed_step``: čáry vlastního integrátoru s pevným krokem; ostatní vykreslené čáry
    (kromě pomocných s ``gid`` ``GUIDE``) jsou přesné nebo referenční a meze určují vždy.
    ``reference``: data přesné reference (``solve_ivp`` s omezeným krokem a tolerancí),
    podle kterých se pozná divergence; nepřesnou referenci volající nepředává. Divergující
    čára meze neurčuje a dostane v legendě poznámku „(mimo rozsah)“. Časová osa pokrývá
    právě všechna vykreslená data (bez okraje), osa y data s okrajem ``AXIS_MARGIN``.
    """
    fixed = set(fixed_step)
    ref = [y for _, y in (_finite(x, y) for x, y in reference) if y.size]
    envelope = ((float(min(y.min() for y in ref)), float(max(y.max() for y in ref)))
                if ref else None)
    xs, ys = [], []
    for line in ax.get_lines():
        if line.get_gid() == GUIDE:
            continue
        x, y = _finite(line.get_xdata(), line.get_ydata())
        if not x.size:
            continue
        xs.append(x)
        if line in fixed and diverges(line.get_ydata(), envelope):
            line.set_label(str(line.get_label()) + OUT_OF_RANGE)
        else:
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
    fig.tight_layout()
    if plot_cfg.save:
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{name}.png", dpi=plot_cfg.dpi)
    if matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def plot_model(plot_cfg: PlotConfig, out_dir: Path, name: str, title: str,
               numerical: Series | None, outputs: dict[str, np.ndarray] | None,
               reference: Series | None, ref_outputs: dict[str, np.ndarray] | None,
               numerical_label: str, ref_label: str, accurate_reference: bool = True) -> None:
    """Vykreslí průtok Q(t) a tlak v aortě P(t) modelu (u 3WK a 4WK i tlak P2(t)).

    ``accurate_reference``: řešení ``solve_ivp`` je přesné (omezený krok a tolerance)
    a slouží k rozpoznání divergence vlastního integrátoru (``fit_axes``).
    """
    if outputs is None and ref_outputs is None:
        return
    colors = plot_cfg.colors
    fig, (ax_q, ax_p) = plt.subplots(2, 1, figsize=(plot_cfg.figsize[0],
                                                    plot_cfg.figsize[1] * 1.3),
                                     sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    fixed: list[matplotlib.lines.Line2D] = []
    reference_p: list[Reference] = []
    if outputs is not None:
        t = numerical[0]
        ax_q.plot(t, outputs["Q"] * L_PER_S_TO_L_PER_MIN, color=colors.get("flow", "black"))
        fixed += ax_p.plot(t, outputs["P"], color=colors.get("pressure", "blue"),
                           label=f"P(t), {numerical_label}")
        if "P2" in outputs:
            fixed += ax_p.plot(t, outputs["P2"], "--", color=colors.get("pressure2", "green"),
                               label=f"P2(t), {numerical_label}")
    if ref_outputs is not None:
        t_ref = reference[0]
        if outputs is None:
            ax_q.plot(t_ref, ref_outputs["Q"] * L_PER_S_TO_L_PER_MIN,
                      color=colors.get("flow", "black"))
        every = max(1, len(t_ref) // 150)
        ax_p.plot(t_ref, ref_outputs["P"], "o", color=colors.get("reference", "red"),
                  markersize=3, fillstyle="none", markevery=every,
                  label=f"P(t), solve_ivp ({ref_label})")
        if accurate_reference:
            reference_p = [(t_ref, ref_outputs[k]) for k in ("P", "P2") if k in ref_outputs]
    fit_axes(ax_q)
    fit_axes(ax_p, fixed, reference_p)
    style_axes(ax_q, plot_cfg, "", "Q [l/min]", f"{title}: průtok z levé komory")
    style_axes(ax_p, plot_cfg, "t [s]", "P [mmHg]", "Tlak v aortě")
    ax_p.legend(fontsize=plot_cfg.font_size - 3, loc="lower right")
    finish_figure(fig, plot_cfg, out_dir, f"cv04_{name}")


def plot_volume(plot_cfg: PlotConfig, out_dir: Path, t: np.ndarray, q: np.ndarray,
                v: np.ndarray, stroke: float, period: float) -> None:
    """Vykreslí průtok Q(t) a objem V(t) v prvních třech periodách a tepový objem."""
    colors = plot_cfg.colors
    mask = t <= 3 * period + 1e-12
    fig, (ax_q, ax_v) = plt.subplots(2, 1, figsize=plot_cfg.figsize, sharex=True)
    ax_q.plot(t[mask], q[mask] * L_PER_S_TO_L_PER_MIN, color=colors.get("flow", "black"))
    ax_v.plot(t[mask], v[mask] * ML_PER_L, color=colors.get("volume", "purple"),
              label="V(t) = ∫ Q dt")
    ax_v.axvline(period, color="gray", linestyle=":", gid=GUIDE)
    ax_v.plot([period], [stroke * ML_PER_L], "o", color=colors.get("reference", "red"),
              label=f"TO = V(1/TF) = {fmt_g(stroke * ML_PER_L, 4)} ml")
    for ax in (ax_q, ax_v):     # průtok i objem jsou přesné
        fit_axes(ax)
    style_axes(ax_q, plot_cfg, "", "Q [l/min]", "Dvouprvkový model: průtok z levé komory")
    style_axes(ax_v, plot_cfg, "t [s]", "V [ml]", "Objem krve vypuzený od začátku simulace")
    ax_v.legend(fontsize=plot_cfg.font_size - 2, loc="upper left")
    finish_figure(fig, plot_cfg, out_dir, "cv04_objem")


def plot_vasodilation(plot_cfg: PlotConfig, out_dir: Path,
                      curves: list[tuple[str, np.ndarray, np.ndarray]],
                      reference: Sequence[Reference] = ()) -> None:
    """Vykreslí tlak v aortě P(t) v původním stavu, při vazodilataci a po regulaci
    (vlastní integrátor; ``reference``: přesná reference týchž případů, ``fit_axes``)."""
    styles = ("-", "--", "-")
    keys = ("pressure", "vasodilation", "regulation")
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    fixed = []
    for (label, t, p), style, key in zip(curves, styles, keys):
        fixed += ax.plot(t, p, style, color=plot_cfg.colors.get(key, "black"), label=label)
    fit_axes(ax, fixed, reference)
    style_axes(ax, plot_cfg, "t [s]", "P [mmHg]",
               "Dvouprvkový model: vazodilatace a odpověď regulačních mechanismů")
    ax.legend(fontsize=plot_cfg.font_size - 2, loc="lower right")
    finish_figure(fig, plot_cfg, out_dir, "cv04_vazodilatace")


def _last_period(t: np.ndarray, period: float) -> tuple[np.ndarray, float]:
    """Maska poslední celé periody a její začátek."""
    start = (np.floor(t[-1] / period + 1e-9) - 1) * period
    return (t >= start - 1e-12) & (t <= start + period + 1e-12), start


def plot_cycles(plot_cfg: PlotConfig, out_dir: Path,
                cycles: list[tuple[str, np.ndarray, np.ndarray, float]],
                reference: Sequence[tuple[np.ndarray, np.ndarray, float]] = ()) -> None:
    """Vykreslí tlak v aortě v poslední celé periodě srdečního cyklu pro více modelů
    (vlastní integrátor; ``reference``: přesná reference (t, P, perioda), ``fit_axes``)."""
    styles = {"WK2": "--", "WK3": ":", "WK4": "-"}
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    fixed = []
    for label, t, p, period in cycles:
        mask, start = _last_period(t, period)
        fixed += ax.plot(t[mask] - start, p[mask], styles.get(label, "-"),
                         color=plot_cfg.colors.get(label.lower(), "black"),
                         label=f"P(t), {label[2]}WK")
    windows = []
    for t, p, period in reference:
        mask, start = _last_period(t, period)
        windows.append((t[mask] - start, p[mask]))
    fit_axes(ax, fixed, windows)
    style_axes(ax, plot_cfg, "čas od začátku poslední celé periody [s]", "P [mmHg]",
               "Srovnání modelů: tlak v aortě v jedné periodě")
    ax.legend(fontsize=plot_cfg.font_size - 2, loc="upper right")
    finish_figure(fig, plot_cfg, out_dir, "cv04_srovnani_modelu")


def _around_systole_end(t: np.ndarray, period: float, before: float,
                        after: float) -> tuple[np.ndarray, float]:
    """Maska okolí konce systoly v poslední celé periodě a čas konce systoly."""
    ts = (np.floor(t[-1] / period + 1e-9) - 0.5) * period
    return (t >= ts - before - 1e-12) & (t <= ts + after + 1e-12), ts


def plot_backflow(plot_cfg: PlotConfig, out_dir: Path,
                  curves: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray, float]],
                  reference: Sequence[tuple[np.ndarray, np.ndarray, float]] = (),
                  before: float = 0.1, after: float = 0.2) -> None:
    """Vykreslí průtok a tlak v aortě v okolí konce systoly (poslední celá perioda) pro
    3WK a 4WK bez zpětného toku a se zpětným tokem (rozšiřující úkol 7). Tlak počítá
    vlastní integrátor; ``reference``: přesná reference (t, P, perioda), ``fit_axes``."""
    fig, (ax_q, ax_p) = plt.subplots(2, 1, figsize=(plot_cfg.figsize[0],
                                                    plot_cfg.figsize[1] * 1.3),
                                     sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    flows_drawn: set[str] = set()
    fixed = []
    for model, label, t, q, p, period in curves:
        mask, ts = _around_systole_end(t, period, before, after)
        x = (t[mask] - ts) * ML_PER_L
        style = "-" if label == "se zpětným tokem" else "--"
        if label not in flows_drawn:
            flows_drawn.add(label)
            ax_q.plot(x, q[mask] * L_PER_S_TO_L_PER_MIN, style,
                      color=plot_cfg.colors.get("flow", "black"), label=f"Q(t) {label}")
        fixed += ax_p.plot(x, p[mask], style,
                           color=plot_cfg.colors.get(model.lower(), "black"),
                           label=f"P(t), {model[2]}WK {label}")
    windows = []
    for t, p, period in reference:
        mask, ts = _around_systole_end(t, period, before, after)
        windows.append(((t[mask] - ts) * ML_PER_L, p[mask]))
    fit_axes(ax_q)
    fit_axes(ax_p, fixed, windows)
    for ax in (ax_q, ax_p):
        ax.axvline(0.0, color="gray", linestyle=":", gid=GUIDE)
    ax_q.axhline(0.0, color="gray", linewidth=0.8, gid=GUIDE)
    style_axes(ax_q, plot_cfg, "", "Q [l/min]", "Průtok z levé komory v okolí konce systoly")
    style_axes(ax_p, plot_cfg, "čas od konce systoly v poslední celé periodě [ms]",
               "P [mmHg]", "Tlak v aortě: dikrotický zářez při zpětném toku")
    ax_q.legend(fontsize=plot_cfg.font_size - 3, loc="upper right")
    ax_p.legend(fontsize=plot_cfg.font_size - 3, loc="upper right")
    finish_figure(fig, plot_cfg, out_dir, "cv04_zpetny_tok")


def _last_periods(t: np.ndarray, period: float, periods: int) -> np.ndarray:
    stop = np.floor(t[-1] / period + 1e-9) * period
    return (t >= stop - periods * period - 1e-12) & (t <= stop + 1e-12)


def plot_cells(plot_cfg: PlotConfig, out_dir: Path, t: np.ndarray,
               outputs: dict[str, np.ndarray], period: float, periods: int = 2,
               reference: tuple[np.ndarray, dict[str, np.ndarray]] | None = None,
               fixed_step: bool = True) -> None:
    """Vykreslí průtok Q(t), průtok spojkou Q12(t) a tlaky P1 (aorta) a P2 (periferie)
    dvoubuněčného modelu v posledních celých periodách (rozšiřující úkol 8).

    ``fixed_step``: výstupy počítal vlastní integrátor s pevným krokem; ``reference``:
    přesná reference (t, výstupy) k rozpoznání divergence (``fit_axes``).
    """
    colors = plot_cfg.colors
    mask = _last_periods(t, period, periods)
    fig, (ax_q, ax_p) = plt.subplots(2, 1, figsize=(plot_cfg.figsize[0],
                                                    plot_cfg.figsize[1] * 1.3),
                                     sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    ax_q.plot(t[mask], outputs["Q"][mask] * L_PER_S_TO_L_PER_MIN,
              color=colors.get("flow", "black"), label="Q(t) z levé komory")
    q12 = ax_q.plot(t[mask], outputs["Q12"][mask] * L_PER_S_TO_L_PER_MIN, "--",
                    color=colors.get("periphery", "green"), label="Q12(t) spojkou")
    p_lines = ax_p.plot(t[mask], outputs["P1"][mask], color=colors.get("aorta", "blue"),
                        label="P1(t), buňka 1 (aorta)")
    p_lines += ax_p.plot(t[mask], outputs["P2"][mask], color=colors.get("periphery", "green"),
                         label="P2(t), buňka 2 (periferie)")
    reference_q: list[Reference] = []
    reference_p: list[Reference] = []
    if reference is not None:
        t_ref, out_ref = reference
        m_ref = _last_periods(t_ref, period, periods)
        reference_q = [(t_ref[m_ref], out_ref["Q12"][m_ref] * L_PER_S_TO_L_PER_MIN)]
        reference_p = [(t_ref[m_ref], out_ref[k][m_ref]) for k in ("P1", "P2")]
    fit_axes(ax_q, q12 if fixed_step else (), reference_q)
    fit_axes(ax_p, p_lines if fixed_step else (), reference_p)
    style_axes(ax_q, plot_cfg, "", "Q [l/min]", "Dvoubuněčný (celulární) model: průtoky")
    style_axes(ax_p, plot_cfg, "t [s]", "P [mmHg]", "Tlak v aortě a na periferii")
    ax_q.legend(fontsize=plot_cfg.font_size - 3, loc="upper right")
    ax_p.legend(fontsize=plot_cfg.font_size - 3, loc="upper right")
    finish_figure(fig, plot_cfg, out_dir, "cv04_celularni_model")
