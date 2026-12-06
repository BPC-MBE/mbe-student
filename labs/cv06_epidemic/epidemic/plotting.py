"""Grafy; čísla v grafech mají desetinnou čárku.

Meze os (D77, ``fit_axes``) určují vykreslené průběhy, které nedivergují: řešení
``solve_ivp``, přesné křivky (fázová rovina, β(t)), počty automatu a průběhy vlastního
integrátoru s pevným krokem, pokud nedivergují. Průběh vlastního integrátoru se považuje
za divergující, má-li neplatné hodnoty (na logaritmické ose i záporné; nuly se nekreslí)
nebo překročí-li rozsah přesné reference (``solve_ivp`` s omezeným krokem a tolerancí,
i nevykreslené) o víc než ``DIVERGENCE_TOL`` šířky tohoto rozsahu (D78; na logaritmické ose se rozsah
měří v řádech). Takový průběh meze neurčuje, je oříznutý a v legendě má poznámku
„(mimo rozsah)“. Nevykreslená reference meze neurčuje; jen když divergují všechny
vykreslené průběhy osy, meze dá její rozsah. Časová osa vždy pokrývá celý vykreslený
interval; ve fázové rovině a v grafu statistiky (``phase=True``) dostanou okraj obě osy.
Pevné meze os se nepoužívají.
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

from .automaton import CITY_NAMES, EMPTY, INFECTED, RECOVERED, SUSCEPTIBLE, Layout
from .config import PlotConfig

Series = tuple[np.ndarray, np.ndarray]     # časy t (m,) a stavy y (m, d)
Reference = tuple[np.ndarray, np.ndarray]  # přesná reference (x, y) jedné osy grafu
AXIS_MARGIN = 0.05            # okraj osy y: podíl rozsahu dat
DIVERGENCE_TOL = 1.0          # divergence: překročení rozsahu reference o víc než jeho šířku
OUT_OF_RANGE = " (mimo rozsah)"
GUIDE = "guide"               # gid pomocných čar (rovnováha, práh), meze neovlivní
STATE_LABELS = {"S": "S (náchylní)", "E": "E (v inkubační době)", "I": "I (nakažení)",
                "R": "R (vyřazení)"}
CELL_COLORS = {EMPTY: "white", SUSCEPTIBLE: "#9ecae1", INFECTED: "#d62728",
               RECOVERED: "#2ca02c"}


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
    """Nastaví popisky os, titulek, mřížku a desetinnou čárku na lineárních osách."""
    ax.set_xlabel(xlabel, fontsize=plot_cfg.font_size)
    ax.set_ylabel(ylabel, fontsize=plot_cfg.font_size)
    ax.set_title(title, fontsize=plot_cfg.font_size)
    for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
        if scale == "linear":
            axis.set_major_formatter(CommaFormatter())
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


def _values(y: np.ndarray, log: bool) -> np.ndarray:
    """Platné hodnoty pro meze osy: konečné, na logaritmické ose kladné a v řádech."""
    y = np.asarray(y, dtype=float).ravel()
    if log:
        y = y[np.isfinite(y) & (y > 0)]
        return np.log10(y)
    return y[np.isfinite(y)]


def _span(lo: float, hi: float) -> tuple[float, float]:
    """Rozšíří interval o okraj; nulový rozsah (konstanta) dostane okraj podle velikosti."""
    pad = AXIS_MARGIN * (hi - lo) if hi > lo else AXIS_MARGIN * (abs(hi) or 1.0)
    return lo - pad, hi + pad


def _envelope(values: Iterable[np.ndarray], log: bool) -> tuple[float, float] | None:
    data = [v for v in (_values(v, log) for v in values) if v.size]
    if not data:
        return None
    return float(min(v.min() for v in data)), float(max(v.max() for v in data))


def diverges(y: np.ndarray, envelope: tuple[float, float] | None, log: bool = False) -> bool:
    """True, má-li průběh neplatné hodnoty (na logaritmické ose i záporné) nebo překročí-li
    rozsah ``envelope`` přesné reference o víc než ``DIVERGENCE_TOL`` jeho šířky
    (``envelope`` na logaritmické ose v řádech, tj. log10)."""
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)) or (log and np.any(y < 0)):
        return True
    if log:
        y = y[y > 0]          # nulové hodnoty (vymření) se na logaritmické ose nekreslí
    if envelope is None or not y.size:
        return False
    if log:
        y = np.log10(y)
    lo, hi = envelope
    tol = DIVERGENCE_TOL * (hi - lo if hi > lo else (abs(hi) or 1.0))
    return bool(y.min() < lo - tol or y.max() > hi + tol)


def fit_axes(ax: plt.Axes, fixed_step: Sequence[matplotlib.lines.Line2D] = (),
             reference: Iterable[Reference] = (), phase: bool = False) -> None:
    """Nastaví meze os podle vykreslených průběhů, které nedivergují (D77, D78).

    ``fixed_step``: čáry vlastního integrátoru s pevným krokem; ostatní vykreslené čáry
    (kromě pomocných s ``gid`` ``GUIDE``) jsou přesné nebo referenční a meze určují vždy.
    ``reference``: data (x, y) přesné reference, podle kterých se pozná divergence.
    Divergující čára meze neurčuje a dostane v legendě poznámku „(mimo rozsah)“.
    ``phase``: osa x není časová (fázová rovina, kategorie), dostane okraj ``AXIS_MARGIN``;
    jinak pokrývá právě všechna vykreslená data. Logaritmická osa y se posuzuje v řádech.
    """
    log = ax.get_yscale() == "log"
    fixed = set(fixed_step)
    envelope = _envelope((y for _, y in reference), log)
    xs_all, xs, ys = [], [], []
    for line in ax.get_lines():
        if line.get_gid() == GUIDE:
            continue
        x, y = _values(line.get_xdata(), False), _values(line.get_ydata(), log)
        if not x.size:
            continue
        xs_all.append(x)
        if line in fixed and diverges(line.get_ydata(), envelope, log):
            line.set_label(str(line.get_label()) + OUT_OF_RANGE)
        elif y.size:
            xs.append(x)
            ys.append(y)
    if not xs_all:
        return
    if ys:
        y_lim = _span(float(min(y.min() for y in ys)), float(max(y.max() for y in ys)))
        x_lim = _span(float(min(x.min() for x in xs)), float(max(x.max() for x in xs)))
    elif envelope is not None and not phase:      # divergují všechny průběhy osy
        y_lim, x_lim = _span(*envelope), (0.0, 0.0)
    else:
        return
    if not phase:
        xs_cat = np.concatenate(xs_all)
        x_lim = (float(xs_cat.min()), float(xs_cat.max()))
    ax.set_xlim(*x_lim)
    ax.set_ylim(*((10 ** y_lim[0], 10 ** y_lim[1]) if log else y_lim))


def _draw_states(ax: plt.Axes, plot_cfg: PlotConfig, states: Sequence[str],
                 numerical: Series | None, reference: Series | None, numerical_label: str,
                 ref_label: str, t_max: float | None = None,
                 only: Sequence[str] | None = None) -> list[matplotlib.lines.Line2D]:
    """Vykreslí stavy vlastním integrátorem (plné čáry) a solve_ivp (kroužky); vrátí čáry
    vlastního integrátoru. ``t_max`` omezí časový interval, ``only`` vybere stavy."""
    colors = plot_cfg.colors
    fixed = []
    for k, name in enumerate(states):
        if only is not None and name not in only:
            continue
        if numerical is not None:
            t, y = numerical
            mask = t <= t_max + 1e-9 if t_max is not None else slice(None)
            fixed += ax.plot(t[mask], y[mask, k], color=colors.get(name, "black"),
                             label=f"{STATE_LABELS[name]}, {numerical_label}")
        if reference is not None:
            t, y = reference
            mask = t <= t_max + 1e-9 if t_max is not None else slice(None)
            every = max(1, int(np.count_nonzero(np.ones_like(t)[mask])) // 60)
            ax.plot(t[mask], y[mask, k], "o", color=colors.get(name, "black"), markersize=4,
                    fillstyle="none", markevery=every,
                    label=f"{STATE_LABELS[name]}, solve_ivp ({ref_label})")
    return fixed


def _references(reference: Series | None, states: Sequence[str], t_max: float | None = None,
                only: Sequence[str] | None = None) -> list[Reference]:
    """Data přesné reference (t, složka) pro rozpoznání divergence (``fit_axes``)."""
    if reference is None:
        return []
    t, y = reference
    mask = t <= t_max + 1e-9 if t_max is not None else slice(None)
    return [(t[mask], y[mask, k]) for k, name in enumerate(states)
            if only is None or name in only]


def plot_model(plot_cfg: PlotConfig, out_dir: Path, name: str, title: str,
               states: Sequence[str], numerical: Series | None, reference: Series | None,
               numerical_label: str, ref_label: str, accurate: bool,
               guides: dict[str, float] | None = None,
               detail_end: float | None = None) -> None:
    """Vykreslí průběhy stavů modelu (vlastní integrátor a solve_ivp).

    ``accurate``: řešení solve_ivp je přesná reference (rozpoznání divergence vlastního
    integrátoru, ``fit_axes``). ``guides``: vodorovné čáry (např. rovnovážný stav) s popisem.
    ``detail_end``: druhý graf s detailem začátku simulace do tohoto času [den].
    """
    if numerical is None and reference is None:
        return
    panels = 2 if detail_end is not None else 1
    fig, axes = plt.subplots(panels, 1, figsize=(plot_cfg.figsize[0],
                                                 plot_cfg.figsize[1] * (1 + 0.7 * (panels - 1))))
    axes = np.atleast_1d(axes)
    for ax, t_max in zip(axes, (None, detail_end)):
        fixed = _draw_states(ax, plot_cfg, states, numerical, reference, numerical_label,
                             ref_label, t_max)
        for label, value in (guides or {}).items():
            ax.axhline(value, color=plot_cfg.colors.get("threshold", "gray"), linestyle="--",
                       linewidth=1, gid=GUIDE)
            ax.annotate(label, (1.0, value), xycoords=("axes fraction", "data"),
                        xytext=(-4, 3), textcoords="offset points", ha="right",
                        fontsize=plot_cfg.font_size - 4, color="dimgray")
        fit_axes(ax, fixed, _references(reference, states, t_max) if accurate else ())
        sub = title if t_max is None else f"{title}: prvních {fmt_g(t_max, 4)} dní"
        style_axes(ax, plot_cfg, "t [den]", "počet osob", sub)
    axes[0].legend(fontsize=plot_cfg.font_size - 4, loc="center right", ncol=2 if
                   len(states) > 3 and numerical is not None and reference is not None else 1)
    finish_figure(fig, plot_cfg, out_dir, f"cv06_{name}")


def plot_phase_plane(plot_cfg: PlotConfig, out_dir: Path,
                     curves: list[tuple[float, np.ndarray, np.ndarray]],
                     threshold: float | None) -> None:
    """Vykreslí trajektorie modelu SIR ve fázové rovině S–I (přesné křivky z prvního
    integrálu) pro různá S(0) a prahovou hodnotu S = a/r."""
    fig, ax = plt.subplots(figsize=plot_cfg.figsize)
    cmap = plt.get_cmap("viridis")
    for k, (s0, s, i) in enumerate(curves):
        ax.plot(s, i, color=cmap(k / max(1, len(curves) - 1) * 0.9),
                label=f"S(0) = {fmt_g(s0, 4)}")
    if threshold is not None:
        ax.axvline(threshold, color=plot_cfg.colors.get("threshold", "gray"), linestyle="--",
                   gid=GUIDE)
        ax.annotate(f"S = a/r = {fmt_g(threshold, 5)}", (threshold, 1.0),
                    xycoords=("data", "axes fraction"), xytext=(4, -14),
                    textcoords="offset points", fontsize=plot_cfg.font_size - 3,
                    color="dimgray")
    fit_axes(ax, phase=True)        # křivky jsou přesné
    style_axes(ax, plot_cfg, "S [osoby]", "I [osoby]",
               "Model SIR: trajektorie ve fázové rovině S–I")
    ax.legend(fontsize=plot_cfg.font_size - 3, loc="upper left")
    finish_figure(fig, plot_cfg, out_dir, "cv06_sir_fazova_rovina")


def plot_seasonal(plot_cfg: PlotConfig, out_dir: Path, t_beta: np.ndarray,
                  beta: np.ndarray | None, numerical: Series | None,
                  reference: Series | None, numerical_label: str, ref_label: str,
                  accurate: bool) -> None:
    """Vykreslí sezónní přenos β(t), stavy S, I, R a počet nakažených v logaritmickém
    měřítku (model SIRS se sezónním přenosem)."""
    states = ("S", "I", "R")
    # Legendy jsou vpravo mimo osy (průběhy vyplňují celou šířku os), graf je proto širší.
    fig, (ax_b, ax_s, ax_i) = plt.subplots(
        3, 1, sharex=True, figsize=(plot_cfg.figsize[0] * 1.45, plot_cfg.figsize[1] * 1.8),
        gridspec_kw={"height_ratios": [1, 2, 2]})
    if beta is not None:
        ax_b.plot(t_beta, beta, color=plot_cfg.colors.get("beta", "purple"))
    fit_axes(ax_b)
    style_axes(ax_b, plot_cfg, "", "β [osoba⁻¹·den⁻¹]", "Sezónní přenos β(t)")
    fixed = _draw_states(ax_s, plot_cfg, states, numerical, reference, numerical_label,
                         ref_label)
    fit_axes(ax_s, fixed, _references(reference, states) if accurate else ())
    style_axes(ax_s, plot_cfg, "", "počet osob", "Model SIRS se sezónním přenosem")
    ax_s.legend(fontsize=plot_cfg.font_size - 4, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                borderaxespad=0.0)
    ax_i.set_yscale("log")
    fixed = _draw_states(ax_i, plot_cfg, states, numerical, reference, numerical_label,
                         ref_label, only=("I",))
    ax_i.axhline(1.0, color=plot_cfg.colors.get("threshold", "gray"), linestyle="--",
                 linewidth=1, gid=GUIDE)
    fit_axes(ax_i, fixed, _references(reference, states, only=("I",)) if accurate else ())
    style_axes(ax_i, plot_cfg, "t [den]", "I [osoby]",
               "Počet nakažených (logaritmické měřítko; čárkovaně 1 osoba)")
    ax_i.legend(fontsize=plot_cfg.font_size - 4, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                borderaxespad=0.0)
    finish_figure(fig, plot_cfg, out_dir, "cv06_sirs_sezonni")


def _draw_layout(ax: plt.Axes, layout: Layout, train: bool) -> None:
    """Zakreslí obrysy měst, nádraží a trať rychlovlaku."""
    for name in CITY_NAMES:
        r0, r1, c0, c1 = layout.cities[name]
        ax.add_patch(plt.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0 + 1, r1 - r0 + 1,
                                   fill=False, edgecolor="black", linewidth=0.8))
        ax.text(c0 - 0.5, r0 - 1.0, name, ha="left", va="bottom", fontsize=9,
                fontweight="bold")
    centers = []
    for name, mask in layout.stations.items():
        rows, cols = np.nonzero(mask)
        ax.add_patch(plt.Rectangle((cols.min() - 0.5, rows.min() - 0.5), np.ptp(cols) + 1,
                                   np.ptp(rows) + 1, fill=False, edgecolor="black",
                                   linewidth=1.2))
        centers.append((cols.mean(), rows.min() - 0.5))
    if train and len(centers) == 2:
        (x0, y0), (x1, y1) = centers
        ax.plot([x0, x0, x1, x1], [y0, 1.0, 1.0, y1], ":", color="black", linewidth=1,
                gid=GUIDE)


def plot_automaton_snapshots(plot_cfg: PlotConfig, out_dir: Path, layout: Layout,
                             snapshots: dict[int, np.ndarray], train: bool,
                             closed_at: int, cure_step: int) -> None:
    """Vykreslí mřížku automatu ve vybraných krocích (snímky)."""
    values = sorted(CELL_COLORS)
    cmap = ListedColormap([CELL_COLORS[v] for v in values])
    norm = BoundaryNorm([v - 0.5 for v in values] + [values[-1] + 0.5], cmap.N)
    steps = sorted(snapshots)
    ncols = 2 if len(steps) > 1 else 1
    nrows = (len(steps) + ncols - 1) // ncols
    rows, cols = layout.shape
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(plot_cfg.figsize[0] * 1.3,
                                      plot_cfg.figsize[0] * 1.3 / ncols * rows / cols * nrows
                                      + 1.2))
    for ax, k in zip(axes.flat, steps):
        ax.imshow(snapshots[k], cmap=cmap, norm=norm, interpolation="nearest")
        _draw_layout(ax, layout, train and not (0 <= closed_at < k))
        notes = []
        if 0 <= closed_at < k:
            notes.append("silnice a vlak uzavřeny")
        if 0 <= cure_step < k:
            notes.append("lék")
        ax.set_title(f"krok {k}" + (f" ({', '.join(notes)})" if notes else ""),
                     fontsize=plot_cfg.font_size - 2)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in list(axes.flat)[len(steps):]:
        ax.axis("off")
    handles = [Patch(facecolor=CELL_COLORS[v], edgecolor="black", label=label)
               for v, label in ((EMPTY, "prázdná buňka"), (SUSCEPTIBLE, "S (náchylná osoba)"),
                                (INFECTED, "I (nakažená)"), (RECOVERED, "R (imunní)"))]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=plot_cfg.font_size - 3)
    fig.suptitle("Celulární automat: šíření nákazy mezi městy A, B, C "
                 "(rámečky: města a nádraží, tečkovaně: rychlovlak)",
                 fontsize=plot_cfg.font_size - 1)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    finish_figure(fig, plot_cfg, out_dir, "cv06_automat_snimky")


def plot_automaton_cities(plot_cfg: PlotConfig, out_dir: Path, counts: dict[str, np.ndarray],
                          last_step: int, closed_at: int, cure_step: int) -> None:
    """Vykreslí počty S, I, R v jednotlivých městech v závislosti na kroku automatu."""
    colors = plot_cfg.colors
    fig, axes = plt.subplots(len(CITY_NAMES), 1, sharex=True,
                             figsize=(plot_cfg.figsize[0], plot_cfg.figsize[1] * 1.5))
    steps = np.arange(last_step + 1)
    for ax, name in zip(axes, CITY_NAMES):
        for k, state in enumerate(("S", "I", "R")):
            ax.plot(steps, counts[name][:last_step + 1, k], color=colors.get(state, "black"),
                    label=STATE_LABELS[state])
        for step, text in ((closed_at, "uzavření"), (cure_step, "lék")):
            if 0 <= step <= last_step:
                ax.axvline(step, color="black", linestyle=":", gid=GUIDE)
                ax.annotate(text, (step, 1.0), xycoords=("data", "axes fraction"),
                            xytext=(3, -12), textcoords="offset points",
                            fontsize=plot_cfg.font_size - 4)
        fit_axes(ax)        # počty automatu jsou přesné
        style_axes(ax, plot_cfg, "krok" if name == CITY_NAMES[-1] else "", "počet osob",
                   f"Město {name}")
    axes[0].legend(fontsize=plot_cfg.font_size - 4, loc="center right")
    finish_figure(fig, plot_cfg, out_dir, "cv06_automat_mesta")


def plot_automaton_statistics(plot_cfg: PlotConfig, out_dir: Path,
                              scenarios: list[tuple[str, np.ndarray, np.ndarray]],
                              steps: int) -> None:
    """Vykreslí statistiku přes běhy s různým seedem: podíl běhů, ve kterých nákaza
    zasáhla město C do daného kroku, a podíl osob, které nákazu prodělaly.

    ``scenarios``: (název, krok zasažení města C pro každý běh (−1 = nezasaženo), podíl
    nakažených pro každý běh).
    """
    fig, (ax_c, ax_a) = plt.subplots(1, 2, figsize=(plot_cfg.figsize[0] * 1.3,
                                                    plot_cfg.figsize[1]))
    cmap = plt.get_cmap("tab10")
    k = np.arange(steps + 1)
    for j, (label, reached, attack) in enumerate(scenarios):
        runs = len(reached)
        hit = np.sort(reached[reached >= 0])
        share = np.searchsorted(hit, k, side="right") / runs * 100
        ax_c.step(k, share, where="post", color=cmap(j), label=label)
        jitter = (np.arange(runs) - (runs - 1) / 2) / max(runs, 1) * 0.5
        ax_a.plot(j + jitter, attack * 100, "o", color=cmap(j), markersize=4,
                  fillstyle="none", label=label)
        ax_a.plot([j - 0.3, j + 0.3], [np.mean(attack) * 100] * 2, color=cmap(j), linewidth=2)
    fit_axes(ax_c)
    style_axes(ax_c, plot_cfg, "krok", "běhy se zasaženým městem C [%]",
               "Zasažení města C do daného kroku")
    ax_c.legend(fontsize=plot_cfg.font_size - 4, loc="lower right")
    fit_axes(ax_a, phase=True)
    style_axes(ax_a, plot_cfg, "scénář", "nákazu prodělalo [% osob]",
               "Celkový podíl nakažených (čára: průměr)")
    ax_a.set_xticks(range(len(scenarios)))
    ax_a.set_xticklabels([label for label, _, _ in scenarios],
                         fontsize=plot_cfg.font_size - 4)
    finish_figure(fig, plot_cfg, out_dir, "cv06_automat_statistika")
