"""Obrázky README cvičení 5: schéma farmakokinetiky a schémata modelů.

Skript nakreslí (matplotlib) obrázky, které v prezentaci cvičení 5 (legacy, 2022/2026)
nejsou, nebo jsou jako rastr bez zdroje:

- ``pk_schema.png``     zjednodušené schéma podání, absorpce, distribuce a eliminace léčiva
  (prezentace s. 6, ``farmakokinetika_schema.eps``, rastr bez uvedeného zdroje; převzaty
  cesty podání, orgány a cesty eliminace, vynechány šipky distribuce mezi orgány),
- ``one_compartment.png`` jednokompartmentový model (s. 13–14): přívod k0 (infúze) nebo
  dávka M0 (nitrožilní injekce), eliminace ke·M,
- ``im_model.png``      model sval → plazma po nitrosvalové injekci (s. 15–16).

Spuštění z kořene cvičení (stačí numpy a matplotlib, balík cvičení se nepoužívá):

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
DPI = 150
LW = 1.6
FONT = 11
PNG_METADATA = {"Software": None}
# Vzory řádků podobných markeru (tools/make_student.py: COMMENT_MARKER_RE, MARKER_LIKE_RE).
MARKER_PATTERNS = (re.compile(rb"#[ \t]*(>{2,}|<{2,})[ \t]*\w"),
                   re.compile(rb"(>{2,}|<{2,})[ \t]*(stub|solut|soluc|soln)", re.IGNORECASE))
PLASMA_COLOR = "#d0d0d0"
ORGAN_COLOR = "white"


def save(fig: plt.Figure, name: str) -> None:
    """Uloží obrázek jako PNG bez proměnných metadat a zavře ho."""
    fig.savefig(HERE / name, dpi=DPI, metadata=PNG_METADATA, facecolor="white")
    plt.close(fig)
    data = (HERE / name).read_bytes()
    if any(p.search(data) for p in MARKER_PATTERNS):
        sys.exit(f"img/{name}: surový obsah obsahuje vzor markeru; změňte velikost obrázku.")
    print(f"img/{name}")


def canvas(width: float, height: float) -> tuple[plt.Figure, plt.Axes]:
    """Vrátí obrázek s osami bez rámečku; souřadnice odpovídají palcům."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str,
        color: str = ORGAN_COLOR, bold: bool = False, size: float = FONT) -> None:
    """Nakreslí zaoblený rámeček se středem (x, y) a textem."""
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.08",
                                facecolor=color, edgecolor="black", lw=LW))
    ax.text(x, y, text, ha="center", va="center", fontsize=size,
            fontweight="bold" if bold else "normal")


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float],
          dashed: bool = False, both: bool = False) -> None:
    """Nakreslí šipku ze ``start`` do ``end`` (``both``: obousměrnou)."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>" if both else "-|>",
                                 mutation_scale=14, lw=LW, color="black",
                                 linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))


def label(ax: plt.Axes, x: float, y: float, text: str, **kw: object) -> None:
    """Napíše popisek."""
    ax.text(x, y, text, fontsize=FONT, **kw)


def draw_pk_schema() -> None:
    """Zjednodušené schéma podání, absorpce a distribuce a eliminace léčiva."""
    fig, ax = canvas(8.4, 6.0)
    for x, text in ((0.9, "podání"), (4.2, "absorpce a distribuce"), (7.5, "eliminace")):
        label(ax, x, 5.7, text, ha="center", va="center", fontweight="bold")
    ax.plot([0, 8.4], [5.45, 5.45], color="black", lw=1.0)
    for x in (1.8, 6.6):
        ax.plot([x, x], [0.1, 5.8], color="black", lw=1.0)
    box(ax, 4.2, 2.9, 1.5, 1.1, "PLAZMA", PLASMA_COLOR, bold=True)
    routes = (("perorální\nnebo rektální", 4.7, "střevo"), ("transdermální", 3.8, "kůže"),
              ("i.m.", 1.9, "sval"), ("inhalační", 0.8, "plíce"))
    for text, y, organ in routes:
        label(ax, 0.1, y, text, va="center")
        box(ax, 2.7, y, 1.0, 0.45, organ)
        arrow(ax, (1.55, y), (2.2, y), dashed=True)
    label(ax, 0.1, 2.9, "i.v.", va="center")
    arrow(ax, (1.55, 2.9), (3.45, 2.9), dashed=True)
    arrow(ax, (3.2, 4.5), (3.6, 3.45), dashed=True)      # střevo → plazma
    arrow(ax, (3.2, 3.7), (3.45, 3.25), dashed=True)     # kůže → plazma
    arrow(ax, (3.2, 2.0), (3.45, 2.5), dashed=True)      # sval → plazma
    arrow(ax, (3.2, 0.95), (3.7, 2.35), dashed=True)     # plíce → plazma
    box(ax, 5.5, 4.7, 1.0, 0.45, "játra")
    box(ax, 5.5, 1.45, 1.25, 0.45, "tkáně")
    arrow(ax, (4.6, 3.45), (5.2, 4.47), dashed=True, both=True)
    arrow(ax, (4.6, 2.35), (5.1, 1.68), dashed=True, both=True)
    box(ax, 5.95, 2.9, 1.0, 0.45, "ledviny")
    arrow(ax, (4.95, 2.9), (5.45, 2.9), dashed=True)
    for y, organ_x, organ_w, text in ((4.7, 5.5, 1.0, "žluč, stolice"),
                                      (2.9, 5.95, 1.0, "moč"),
                                      (0.8, 3.2, 1.0, "vydechovaný\nvzduch")):
        start = organ_x + organ_w / 2
        arrow(ax, (start if y != 0.8 else 3.2, y), (6.75, y), dashed=True)
        label(ax, 6.85, y, text, va="center")
    save(fig, "pk_schema.png")


def draw_one_compartment() -> None:
    """Jednokompartmentový model: přívod k0, dávka M0 a eliminace ke·M."""
    fig, ax = canvas(6.4, 2.2)
    box(ax, 3.2, 1.1, 2.0, 1.2, "plazma\n$V_d$,  $M(t)$,  $c = M/V_d$", PLASMA_COLOR)
    arrow(ax, (0.4, 1.1), (2.15, 1.1))
    label(ax, 1.25, 1.25, "$k_0(t)$\n(infúze)", ha="center", va="bottom")
    label(ax, 1.25, 0.95, "$M(0) = M_0$\n(nitrožilní injekce)", ha="center", va="top")
    arrow(ax, (4.25, 1.1), (6.0, 1.1))
    label(ax, 5.1, 1.25, "$k_e \\cdot M$\n(eliminace)", ha="center", va="bottom")
    save(fig, "one_compartment.png")


def draw_im_model() -> None:
    """Model sval → plazma po nitrosvalové injekci."""
    fig, ax = canvas(7.2, 2.0)
    box(ax, 1.4, 1.0, 1.9, 1.0, "sval\n$M_{sv}$,  $M_{sv}(0) = M$")
    box(ax, 4.4, 1.0, 1.9, 1.0, "plazma\n$V_d$,  $M_{pl}$", PLASMA_COLOR)
    arrow(ax, (2.4, 1.0), (3.4, 1.0))
    label(ax, 2.9, 1.12, "$k_{12} \\cdot M_{sv}$", ha="center", va="bottom")
    arrow(ax, (5.4, 1.0), (6.9, 1.0))
    label(ax, 6.15, 1.12, "$k_e \\cdot M_{pl}$", ha="center", va="bottom")
    label(ax, 6.15, 0.88, "(eliminace)", ha="center", va="top")
    save(fig, "im_model.png")


def main() -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["mathtext.fontset"] = "dejavuserif"
    draw_pk_schema()
    draw_one_compartment()
    draw_im_model()


if __name__ == "__main__":
    main()
