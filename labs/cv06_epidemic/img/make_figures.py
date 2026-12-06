"""Obrázky README cvičení 6: kompartmentová schémata modelů a rozmístění měst automatu.

Skript nakreslí (matplotlib) obrázky, které v prezentaci cvičení 6 (legacy, 2022/2026) jsou
jako diagramy TikZ, případně v originálu nejsou:

- ``sir_schema.png``    schéma modelu SIR (prezentace s. 7): S → I → R, rychlosti r, a,
- ``sirs_schema.png``   schéma modelu SIRS (s. 9): navíc návrat R → S rychlostí b,
- ``seirs_schema.png``  schéma modelu SEIRS bez demografie (s. 10; v prezentaci navíc skupina
  D a přirozená úmrtnost d, které se ve cvičení vypouštějí, D79),
- ``automaton_layout.png`` rozmístění měst A, B, C, silnic a rychlovlaku celulárního automatu
  (rozšiřující úkol, D79; v originálu není). Rozměry odpovídají ``configs/base.yaml``
  (mřížka 40 × 80, města 24 × 20 buněk, silnice šířky 3, nádraží 3 × 3 uprostřed A a C).

Spuštění z kořene cvičení (stačí matplotlib, balík cvičení se nepoužívá):

    python img/make_figures.py

PNG se ukládají bez data a verze programu v metadatech, opakované spuštění proto dá
bajtově stejné soubory. Generátor studentské verze a kontrola publikace odmítnou soubor,
v jehož surovém obsahu je posloupnost bajtů podobná markeru řešení (STYLE.md §3.4, §7.1);
skript to po uložení ověří a v takovém případě skončí chybou (pomůže jiná velikost obrázku).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.rcdefaults()  # nezávislost na místním matplotlibrc
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
DPI = 150
LW = 1.6
PNG_METADATA = {"Software": None}
# Vzory řádků podobných markeru (tools/make_student.py: COMMENT_MARKER_RE, MARKER_LIKE_RE).
MARKER_PATTERNS = (re.compile(rb"#[ \t]*(>{2,}|<{2,})[ \t]*\w"),
                   re.compile(rb"(>{2,}|<{2,})[ \t]*(stub|solut|soluc|soln)", re.IGNORECASE))
COLORS = {"S": "#c6dbef", "E": "#fdd0a2", "I": "#fcbba1", "R": "#c7e9c0"}
BOX_W, BOX_H = 1.0, 0.8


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


def box(ax: plt.Axes, x: float, y: float, name: str, text: str) -> None:
    """Nakreslí skupinu (kompartment) se středem v (x, y), zkratkou a popisem pod ní."""
    ax.add_patch(FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=COLORS[name], edgecolor="black", lw=LW))
    ax.text(x, y, name, ha="center", va="center", fontsize=18, fontweight="bold")
    ax.text(x, y - BOX_H / 2 - 0.12, text, ha="center", va="top", fontsize=10)


def flow(ax: plt.Axes, points: list[tuple[float, float]], label: str,
         label_at: tuple[float, float]) -> None:
    """Nakreslí tok mezi skupinami lomenou čarou se šipkou na konci a popiskem."""
    for start, end in zip(points[:-2], points[1:-1]):
        ax.plot([start[0], end[0]], [start[1], end[1]], color="black", lw=LW)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=16,
                                 lw=LW, color="black", shrinkA=0, shrinkB=0))
    ax.text(*label_at, label, ha="center", va="center", fontsize=13,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))


def chain(ax: plt.Axes, names: list[tuple[str, str]], rates: list[str]) -> list[float]:
    """Nakreslí skupiny v řadě a toky mezi sousedními; vrátí x středů skupin."""
    xs = [2.2 * k for k in range(len(names))]
    for x, (name, text) in zip(xs, names):
        box(ax, x, 0.0, name, text)
    for x0, x1, rate in zip(xs[:-1], xs[1:], rates):
        flow(ax, [(x0 + BOX_W / 2, 0.0), (x1 - BOX_W / 2, 0.0)], rate,
             ((x0 + x1) / 2, 0.22))
    return xs


def draw_sir() -> None:
    fig, ax = canvas(6.0, 1.9, (-0.8, 5.2), (-1.0, 0.9))
    chain(ax, [("S", "náchylní"), ("I", "nakažení"), ("R", "vyřazení")], ["r·S·I", "a·I"])
    save(fig, "sir_schema.png")


def draw_sirs() -> None:
    fig, ax = canvas(6.0, 2.6, (-0.8, 5.2), (-1.0, 1.6))
    xs = chain(ax, [("S", "náchylní"), ("I", "nakažení"), ("R", "vyřazení")], ["r·S·I", "a·I"])
    top = BOX_H / 2 + 0.6
    flow(ax, [(xs[2], BOX_H / 2), (xs[2], top), (xs[0], top), (xs[0], BOX_H / 2)], "b·R",
         ((xs[0] + xs[2]) / 2, top))
    save(fig, "sirs_schema.png")


def draw_seirs() -> None:
    fig, ax = canvas(8.2, 2.6, (-0.8, 7.4), (-1.0, 1.6))
    xs = chain(ax, [("S", "náchylní"), ("E", "v inkubační době"), ("I", "nakažení"),
                    ("R", "vyřazení")], ["r·S·I", "g·E", "a·I"])
    top = BOX_H / 2 + 0.6
    flow(ax, [(xs[3], BOX_H / 2), (xs[3], top), (xs[0], top), (xs[0], BOX_H / 2)], "b·R",
         ((xs[0] + xs[3]) / 2, top))
    save(fig, "seirs_schema.png")


def draw_layout() -> None:
    """Rozmístění měst (buňky): řádky 8–31, sloupce 2–21, 30–49, 58–77; silnice v řádcích
    18–20; nádraží A a C v řádcích 18–20 a sloupcích 10–12 a 66–68."""
    fig, ax = canvas(8.0, 4.3, (-1, 81), (41.5, -3.5))
    ax.add_patch(Rectangle((0, 0), 80, 40, facecolor="#f4f4f4", edgecolor="black", lw=1.0))
    for name, c0 in (("A", 2), ("B", 30), ("C", 58)):
        ax.add_patch(Rectangle((c0, 8), 20, 24, facecolor=COLORS["S"], edgecolor="black",
                               lw=LW))
        ax.text(c0 + 10, 6.8, f"město {name}", ha="center", va="bottom", fontsize=12)
    for c0, c1 in ((22, 30), (50, 58)):
        ax.add_patch(Rectangle((c0, 18), c1 - c0, 3, facecolor="#969696", edgecolor="black",
                               lw=1.0))
    ax.text(26, 22.2, "silnice", ha="center", va="top", fontsize=10)
    ax.text(54, 22.2, "silnice", ha="center", va="top", fontsize=10)
    for c0 in (10, 66):
        ax.add_patch(Rectangle((c0, 18), 3, 3, facecolor="black", edgecolor="black"))
    ax.plot([11.5, 11.5, 67.5, 67.5], [21, 36.5, 36.5, 21], color="black", lw=LW, ls=":")
    ax.text(39.5, 37.0, "rychlovlak A–C (mezi nádražími)", ha="center", va="top", fontsize=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(11.5, 17.2, "nádraží", ha="center", va="bottom", fontsize=10)
    ax.text(67.5, 17.2, "nádraží", ha="center", va="bottom", fontsize=10)
    ax.text(4.5, 10.5, "start", ha="left", va="center", fontsize=10, color="#b2182b")
    ax.plot([4], [10], marker="o", color="#b2182b", ms=5)
    save(fig, "automaton_layout.png")


def main() -> None:
    draw_sir()
    draw_sirs()
    draw_seirs()
    draw_layout()


if __name__ == "__main__":
    main()
