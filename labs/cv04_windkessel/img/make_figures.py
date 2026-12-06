"""Obrázky README cvičení 4: náhradní obvody modelů Windkessel a piktogramy analogií.

Skript nakreslí (matplotlib) obrázky, které v prezentaci cvičení 4 (legacy, 2022/2026) jsou
jako rastr nebo EPS bez skriptu:

- ``wk2_schema.png``  náhradní obvod dvouprvkového modelu (prezentace s. 10, ``2wk.eps``),
- ``wk3_schema.png``  náhradní obvod tříprvkového modelu (s. 11, ``3wk.eps``),
- ``wk4_schema.png``  náhradní obvod čtyřprvkového modelu (v prezentaci není; zapojení
  podle modelu v Simulinku a přednášky 6: inertance L paralelně s odporem R1),
- ``cell2_schema.png`` náhradní obvod dvoubuněčného (celulárního) modelu (v originálu
  není; rozšiřující úkol podle rozhodnutí vlastníka D75),
- ``analogy_*.png``   piktogramy 2. sloupce tabulky analogií (s. 7, ``konverze.png``):
  elektrický odpor, trubice, tepelná stěna, tlumič, difúzní membrána.

Popisky jsou převzaté z originálu; jedinou změnou je řádek b) tabulky analogií, kde originál
označuje oba konce trubice p₁ a obrázek má p₁ a p₂ (oprava chyby originálu schválená
vlastníkem, docs/wp_log/WP-3.4.md).

Spuštění z kořene cvičení (stačí numpy a matplotlib, balík cvičení se nepoužívá):

    python img/make_figures.py

PNG se ukládají bez data a verze programu v metadatech, opakované spuštění proto dá
bajtově stejné soubory. Generátor studentské verze a kontrola publikace odmítnou soubor,
v jehož surovém obsahu je posloupnost bajtů podobná markeru řešení (STYLE.md §3.4, §7.1);
skript to po uložení ověří a v takovém případě skončí chybou (pomůže jiná velikost obrázku).
"""

from __future__ import annotations

from pathlib import Path

import re
import sys

import matplotlib

matplotlib.rcdefaults()  # nezávislost na místním matplotlibrc
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, Polygon, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
DPI = 150
LW = 1.6
PNG_METADATA = {"Software": None}
# Vzory řádků podobných markeru (tools/make_student.py: COMMENT_MARKER_RE, MARKER_LIKE_RE).
MARKER_PATTERNS = (re.compile(rb"#[ \t]*(>{2,}|<{2,})[ \t]*\w"),
                   re.compile(rb"(>{2,}|<{2,})[ \t]*(stub|solut|soluc|soln)", re.IGNORECASE))


def save(fig: plt.Figure, name: str) -> None:
    """Uloží obrázek jako PNG bez proměnných metadat a zavře ho."""
    fig.savefig(HERE / name, dpi=DPI, metadata=PNG_METADATA, facecolor="white")
    plt.close(fig)
    data = (HERE / name).read_bytes()
    if any(p.search(data) for p in MARKER_PATTERNS):
        sys.exit(f"img/{name}: surový obsah obsahuje vzor markeru; změňte velikost obrázku.")
    print(f"img/{name}")


def canvas(width: float, height: float, xlim: tuple[float, float],
           ylim: tuple[float, float]) -> tuple[plt.Figure, plt.Axes]:
    """Vrátí obrázek s osami bez rámečku a se stejným měřítkem v obou směrech."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def wire(ax: plt.Axes, *points: tuple[float, float]) -> None:
    """Nakreslí vodič lomenou čarou přes zadané body."""
    xs, ys = zip(*points)
    ax.plot(xs, ys, color="black", lw=LW, solid_capstyle="round")


def node(ax: plt.Axes, x: float, y: float) -> None:
    """Nakreslí uzel (plný kruh)."""
    ax.add_patch(Circle((x, y), 0.07, color="black", zorder=3))


def terminal(ax: plt.Axes, x: float, y: float) -> None:
    """Nakreslí svorku (prázdný kruh)."""
    ax.add_patch(Circle((x, y), 0.09, facecolor="white", edgecolor="black", lw=LW, zorder=3))


def resistor(ax: plt.Axes, x: float, y: float, vertical: bool, label: str,
             label_side: str) -> None:
    """Nakreslí rezistor (obdélník) se středem v (x, y) a popiskem."""
    w, h = (0.28, 0.8) if vertical else (0.8, 0.28)
    ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, facecolor="white",
                           edgecolor="black", lw=LW, zorder=2))
    offsets = {"right": (0.3, 0, "left", "center"), "left": (-0.3, 0, "right", "center"),
               "below": (0, -0.35, "center", "top"), "above": (0, 0.35, "center", "bottom")}
    dx, dy, ha, va = offsets[label_side]
    ax.text(x + dx, y + dy, label, ha=ha, va=va, fontsize=13)


def capacitor(ax: plt.Axes, x: float, y_top: float, y_bottom: float, label: str) -> None:
    """Nakreslí svislý kondenzátor mezi y_top a y_bottom s popiskem vpravo."""
    mid = (y_top + y_bottom) / 2
    gap = 0.09
    wire(ax, (x, y_top), (x, mid + gap))
    wire(ax, (x, mid - gap), (x, y_bottom))
    for y in (mid + gap, mid - gap):
        ax.plot([x - 0.32, x + 0.32], [y, y], color="black", lw=LW * 2)
    ax.text(x + 0.4, mid + 0.15, label, ha="left", va="center", fontsize=13)


def inductor(ax: plt.Axes, x0: float, x1: float, y: float, label: str) -> None:
    """Nakreslí vodorovnou cívku (čtyři oblouky) mezi x0 a x1 s popiskem nad ní."""
    n = 4
    width = (x1 - x0) / n
    for k in range(n):
        s = np.linspace(0, np.pi, 40)
        xs = x0 + k * width + width / 2 * (1 - np.cos(s))
        ax.plot(xs, y + width / 2 * np.sin(s), color="black", lw=LW)
    ax.text((x0 + x1) / 2, y + width / 2 + 0.15, label, ha="center", va="bottom", fontsize=13)


def current_source(ax: plt.Axes, x: float, y: float, label: str) -> None:
    """Nakreslí zdroj proudu (kruh s čarou kolmou na vodič) s popiskem vlevo."""
    ax.add_patch(Circle((x, y), 0.32, facecolor="white", edgecolor="black", lw=LW, zorder=2))
    ax.plot([x - 0.32, x + 0.32], [y, y], color="black", lw=LW, zorder=3)
    ax.text(x - 0.45, y, label, ha="right", va="center", fontsize=13)


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float],
          label: str = "", offset: tuple[float, float] = (0.0, 0.18), ha: str = "center",
          lw: float = 1.0, fontsize: float = 13) -> None:
    """Nakreslí šipku (směr proudu nebo napětí) s popiskem."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, lw=lw,
                                 color="black", shrinkA=0, shrinkB=0))
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx + offset[0], my + offset[1], label, ha=ha, va="center", fontsize=fontsize)


def draw_wk2() -> None:
    """Dvouprvkový model: zdroj průtoku Q(t), kondenzátor C a odpor R paralelně."""
    fig, ax = canvas(5.2, 2.9, (-1.2, 6.0), (-0.6, 3.4))
    top, bottom = 2.6, 0.0
    current_source(ax, 0.0, 1.3, "$Q(t)$")
    wire(ax, (0.0, 1.62), (0.0, top), (4.5, top), (4.5, 1.7))
    wire(ax, (0.0, 0.98), (0.0, bottom), (4.5, bottom), (4.5, 0.9))
    node(ax, 2.4, top)
    node(ax, 2.4, bottom)
    capacitor(ax, 2.4, top, bottom, "$C$")
    resistor(ax, 4.5, 1.3, True, "$R$", "left")
    arrow(ax, (1.2, top + 0.25), (2.1, top + 0.25), "$Q(t)$")
    arrow(ax, (2.8, top + 0.25), (3.7, top + 0.25), "$Q_1(t)$")
    arrow(ax, (2.15, 2.25), (2.15, 1.65), "$Q_2(t)$", offset=(-0.15, 0.0), ha="right")
    arrow(ax, (5.2, 2.2), (5.2, 0.4), "$P(t)$", offset=(0.15, 0.0), ha="left")
    save(fig, "wk2_schema.png")


def draw_wk3() -> None:
    """Tříprvkový model: zdroj Q(t), odpor R1 v sérii, kondenzátor C a odpor R paralelně."""
    fig, ax = canvas(6.4, 2.9, (-1.2, 7.6), (-0.6, 3.4))
    top, bottom = 2.6, 0.0
    current_source(ax, 0.0, 1.3, "$Q(t)$")
    wire(ax, (0.0, 1.62), (0.0, top), (1.9, top))
    resistor(ax, 2.3, top, False, "$R_1$", "below")
    wire(ax, (2.7, top), (6.2, top), (6.2, 1.7))
    wire(ax, (0.0, 0.98), (0.0, bottom), (6.2, bottom), (6.2, 0.9))
    terminal(ax, 1.0, top)
    terminal(ax, 1.0, bottom)
    node(ax, 4.0, top)
    node(ax, 4.0, bottom)
    capacitor(ax, 4.0, top, bottom, "$C$")
    resistor(ax, 6.2, 1.3, True, "$R$", "right")
    arrow(ax, (1.0, 2.2), (1.0, 0.4), "$P(t)$", offset=(0.15, 0.0), ha="left")
    arrow(ax, (2.9, top + 0.25), (3.7, top + 0.25), "$Q(t)$")
    arrow(ax, (4.4, top + 0.25), (5.3, top + 0.25), "$Q_1(t)$")
    arrow(ax, (3.75, 2.25), (3.75, 1.65), "$Q_2(t)$", offset=(-0.15, 0.0), ha="right")
    arrow(ax, (5.0, 2.2), (5.0, 0.4), "$P_2(t)$", offset=(0.15, 0.0), ha="left")
    save(fig, "wk3_schema.png")


def draw_wk4() -> None:
    """Čtyřprvkový model: R1 paralelně s inertancí L, za nimi C a R paralelně."""
    fig, ax = canvas(6.8, 3.85, (-1.2, 8.2), (-0.6, 4.6))
    top, bottom, upper = 2.4, 0.0, 3.4
    current_source(ax, 0.0, 1.2, "$Q(t)$")
    wire(ax, (0.0, 1.52), (0.0, top), (1.6, top))
    wire(ax, (1.6, upper), (1.6, top))
    wire(ax, (1.6, top), (2.2, top))
    resistor(ax, 2.6, top, False, "$R_1$", "below")
    wire(ax, (3.0, top), (3.6, top))
    wire(ax, (1.6, upper), (2.0, upper))
    inductor(ax, 2.0, 3.2, upper, "$L$")
    wire(ax, (3.2, upper), (3.6, upper), (3.6, top))
    node(ax, 1.6, top)
    node(ax, 3.6, top)
    wire(ax, (3.6, top), (6.8, top), (6.8, 1.6))
    wire(ax, (0.0, 0.88), (0.0, bottom), (6.8, bottom), (6.8, 0.8))
    terminal(ax, 1.0, top)
    terminal(ax, 1.0, bottom)
    node(ax, 4.8, top)
    node(ax, 4.8, bottom)
    capacitor(ax, 4.8, top, bottom, "$C$")
    resistor(ax, 6.8, 1.2, True, "$R$", "right")
    arrow(ax, (1.0, 2.0), (1.0, 0.4), "$P(t)$", offset=(0.15, 0.0), ha="left")
    arrow(ax, (2.15, upper + 0.8), (3.05, upper + 0.8), "$Q_L(t)$",
          offset=(0.0, 0.25))
    arrow(ax, (3.85, top + 0.25), (4.55, top + 0.25), "$Q(t)$")
    arrow(ax, (5.2, top + 0.25), (6.0, top + 0.25), "$Q_1(t)$")
    arrow(ax, (4.55, 2.05), (4.55, 1.45), "$Q_2(t)$", offset=(-0.15, 0.0), ha="right")
    arrow(ax, (5.75, 2.0), (5.75, 0.4), "$P_2(t)$", offset=(0.15, 0.0), ha="left")
    save(fig, "wk4_schema.png")


def draw_cell2() -> None:
    """Dvoubuněčný model: buňka 1 (C1, P1), spojka R12 a L (průtok Q12), buňka 2 (C2, Rp)."""
    fig, ax = canvas(8.2, 3.6, (-1.5, 9.9), (-1.1, 3.6))
    top, bottom = 2.4, 0.0
    current_source(ax, 0.0, 1.2, "$Q(t)$")
    wire(ax, (0.0, 1.52), (0.0, top), (3.0, top))
    wire(ax, (0.0, 0.88), (0.0, bottom), (8.7, bottom), (8.7, 0.8))
    terminal(ax, 1.0, top)
    terminal(ax, 1.0, bottom)
    node(ax, 2.2, top)
    node(ax, 2.2, bottom)
    capacitor(ax, 2.2, top, bottom, "$C_1$")
    resistor(ax, 3.4, top, False, "$R_{12}$", "below")
    wire(ax, (3.8, top), (4.2, top))
    inductor(ax, 4.2, 5.4, top, "$L$")
    wire(ax, (5.4, top), (8.7, top), (8.7, 1.6))
    node(ax, 6.3, top)
    node(ax, 6.3, bottom)
    capacitor(ax, 6.3, top, bottom, "$C_2$")
    resistor(ax, 8.7, 1.2, True, "$R_p$", "right")
    arrow(ax, (1.0, 2.0), (1.0, 0.4), "$P_1(t)$", offset=(0.15, 0.0), ha="left")
    arrow(ax, (3.9, top + 0.75), (5.1, top + 0.75), "$Q_{12}(t)$", offset=(0.0, 0.25))
    arrow(ax, (7.5, 2.0), (7.5, 0.4), "$P_2(t)$", offset=(0.15, 0.0), ha="left")
    for x0, x1, text in ((-1.35, 3.0, "buňka 1: aorta"), (5.8, 9.7, "buňka 2: periferie")):
        ax.add_patch(Rectangle((x0, -0.45), x1 - x0, top + 0.75, fill=False, lw=1.0,
                               ls="--", edgecolor="gray"))
        ax.text((x0 + x1) / 2, -0.75, text, ha="center", va="center", fontsize=12,
                color="dimgray")
    save(fig, "cell2_schema.png")


def pictogram() -> tuple[plt.Figure, plt.Axes]:
    """Vrátí plátno piktogramu tabulky analogií."""
    return canvas(2.0, 1.1, (0.0, 4.0), (0.0, 2.2))


def label(ax: plt.Axes, x: float, y: float, text: str, sub: str) -> None:
    """Napíše kurzívou veličinu s dolním indexem (např. U₁)."""
    ax.text(x, y, f"${text}_{{{sub}}}$", ha="center", va="center", fontsize=15)


def draw_analogies() -> None:
    """Piktogramy 2. sloupce tabulky analogií (prezentace s. 7) v pořadí a) až e)."""
    # a) elektrický: rezistor s vývody, napětí U1, U2, proud I
    fig, ax = pictogram()
    ax.add_patch(Rectangle((1.2, 0.75), 1.6, 0.5, facecolor="0.65", edgecolor="black", lw=LW))
    ax.plot([0.4, 1.2], [1.0, 1.0], color="black", lw=LW * 1.5)
    ax.plot([2.8, 3.6], [1.0, 1.0], color="black", lw=LW * 1.5)
    label(ax, 0.6, 1.45, "U", "1")
    label(ax, 3.4, 1.45, "U", "2")
    arrow(ax, (1.6, 1.6), (2.4, 1.6), lw=2.0)
    ax.text(2.4, 1.9, "$I$", ha="center", va="center", fontsize=15)
    save(fig, "analogy_electric.png")

    # b) fluidický: trubice (válec), tlaky p1 a p2 (originál: p1 a p1, opraveno), průtok q
    fig, ax = pictogram()
    ax.add_patch(Rectangle((0.9, 0.75), 2.2, 0.6, facecolor="0.8", edgecolor="none"))
    ax.plot([0.9, 3.1], [1.35, 1.35], color="black", lw=LW)
    ax.plot([0.9, 3.1], [0.75, 0.75], color="black", lw=LW)
    ax.add_patch(Ellipse((3.1, 1.05), 0.25, 0.6, facecolor="0.7", edgecolor="black", lw=LW))
    ax.add_patch(Ellipse((0.9, 1.05), 0.25, 0.6, facecolor="0.95", edgecolor="black", lw=LW))
    ax.plot([0.5, 0.9], [1.05, 1.05], color="black", lw=LW * 1.5)
    arrow(ax, (3.2, 1.05), (3.8, 1.05), lw=2.0)
    ax.text(3.6, 1.5, "$q$", ha="center", va="center", fontsize=15)
    label(ax, 0.8, 0.35, "p", "1")
    label(ax, 3.0, 0.35, "p", "2")
    save(fig, "analogy_fluidic.png")

    # c) tepelný: stěna, teploty T1, T2, tepelný tok q
    fig, ax = pictogram()
    ax.add_patch(Polygon([(1.6, 0.3), (2.2, 0.35), (2.3, 1.9), (1.9, 2.0), (1.55, 1.8)],
                         facecolor="0.6", edgecolor="black", lw=1.0))
    ax.plot([0.9, 1.6], [1.15, 1.15], color="black", lw=LW)
    arrow(ax, (2.0, 1.15), (3.0, 1.15), lw=LW)
    arrow(ax, (2.6, 1.95), (3.7, 1.95), lw=2.0)
    ax.text(2.6, 1.55, "$q$", ha="center", va="center", fontsize=15)
    label(ax, 1.0, 0.6, "T", "1")
    label(ax, 3.2, 0.6, "T", "2")
    save(fig, "analogy_thermal.png")

    # d) mechanický: tlumič (píst ve válci), síly F1, F2, rychlost v
    fig, ax = pictogram()
    ax.plot([0.5, 1.3], [1.0, 1.0], color="black", lw=LW * 1.5)
    ax.plot([1.3, 1.3, 2.8], [0.7, 1.3, 1.3], color="black", lw=LW)
    ax.plot([1.3, 2.8], [0.7, 0.7], color="black", lw=LW)
    ax.plot([2.2, 2.2], [0.8, 1.2], color="0.4", lw=LW * 1.5)
    ax.plot([1.6, 2.2, 2.2, 1.6], [1.2, 1.2, 0.8, 0.8], color="0.4", lw=LW)
    ax.plot([2.2, 3.5], [1.0, 1.0], color="0.4", lw=LW * 1.5)
    arrow(ax, (2.3, 1.7), (3.0, 1.7), lw=2.0)
    ax.text(3.2, 1.95, "$v$", ha="center", va="center", fontsize=15)
    label(ax, 0.5, 0.55, "F", "1")
    label(ax, 3.6, 0.55, "F", "2")
    save(fig, "analogy_mechanical.png")

    # e) difúzní: prostředí s membránou, koncentrace c1, c2, difúzní tok J
    fig, ax = pictogram()
    ax.add_patch(Rectangle((0.5, 0.5), 3.0, 1.2, facecolor="0.8", edgecolor="none"))
    ax.plot([0.5, 3.5], [1.7, 1.7], color="black", lw=LW * 1.5)
    ax.plot([0.5, 3.5], [0.5, 0.5], color="black", lw=LW * 1.5)
    s = np.linspace(0.5, 1.7, 30)
    ax.plot(2.0 + 0.08 * np.sin((s - 0.5) * np.pi / 1.2), s, color="black", lw=LW * 1.5)
    arrow(ax, (1.6, 1.1), (2.5, 1.1), lw=LW)
    ax.text(2.3, 1.45, "$J$", ha="center", va="center", fontsize=15, fontweight="bold")
    label(ax, 1.1, 0.95, "c", "1")
    label(ax, 2.9, 0.95, "c", "2")
    save(fig, "analogy_diffusion.png")


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavuserif"
    draw_wk2()
    draw_wk3()
    draw_wk4()
    draw_cell2()
    draw_analogies()


if __name__ == "__main__":
    main()
