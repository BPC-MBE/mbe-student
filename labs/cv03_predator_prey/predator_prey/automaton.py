"""Populační celulární automat ovce–vlk (prezentace cvičení 3, s. 14;
mbe_cv03_populacni_automat.m).

Prostor je čtvercová mřížka N × N políček. Každé políčko je prázdné, nebo je na něm ovce
(kořist), nebo vlk (dravec). Mřížku obklopuje okraj, který není prázdný ani obsazený
zvířetem (v MATLABu hodnota 4); okraj zjednodušuje práci s okolím políček na kraji
prostoru. Okolí políčka tvoří čtyři sousední políčka (4-okolí): nahoře, dole, vlevo
a vpravo.

V jedné iteraci automatu se nejdřív projdou všichni vlci a potom všechny ovce:

- je-li v okolí vlka ovce, vlk ji uloví; s pravděpodobností p1 se vlk rozmnoží (na
  políčku ovce je nový vlk), jinak je políčko po ovci prázdné,
- není-li v okolí vlka ovce, vlk s pravděpodobností p2 uhyne,
- je-li v okolí ovce prázdné políčko, ovce se na něj s pravděpodobností p3 rozmnoží.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EMPTY, SHEEP, WOLF, BORDER = 0, 1, 2, 4  # hodnoty políček jako v MATLABu

# Pořadí sousedů v okolí políčka (řádek, sloupec) jako v MATLABu: nahoře, dole, vlevo, vpravo.
NEIGHBOUR_OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


@dataclass(frozen=True)
class AutomatonRun:
    """Výsledek simulace automatu."""

    initial: np.ndarray       # počáteční mřížka (N + 2) × (N + 2) včetně okraje
    final: np.ndarray         # mřížka po poslední iteraci
    sheep: np.ndarray         # počet ovcí: index 0 = počáteční stav, i = po iteraci i
    wolves: np.ndarray        # počet vlků, indexy jako u sheep
    stopped_at: int | None    # iterace, po které se stav už nemění (vymření, plný prostor)


def cells_in_order(grid: np.ndarray, value: int) -> list[tuple[int, int]]:
    """Vrátí souřadnice (řádek, sloupec) políček s danou hodnotou po sloupcích.

    Pořadí odpovídá funkci ``find`` v MATLABu: sloupce zleva doprava, v každém sloupci
    řádky shora dolů. Automat zpracovává zvířata postupně v tomto pořadí.
    """
    cols, rows = np.nonzero(grid.T == value)
    return [(int(r), int(c)) for r, c in zip(rows, cols)]


def neighbours(row: int, col: int) -> list[tuple[int, int]]:
    """Vrátí souřadnice 4-okolí políčka (řádek, sloupec): nahoře, dole, vlevo, vpravo."""
    return [(row + dr, col + dc) for dr, dc in NEIGHBOUR_OFFSETS]


def initial_grid(size: int, sheep: int, wolves_side: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Vrátí počáteční mřížku s okrajem: vlci ve čtverci uprostřed, ovce náhodně.

    Parametry:
        size: velikost prostoru N (mřížka bez okraje má N × N políček).
        sheep: počet ovcí; rozmístí se náhodně na prázdná políčka.
        wolves_side: strana čtverce vlků uprostřed prostoru (v MATLABu 7, tj. 49 vlků).
        rng: generátor náhodných čísel.

    Vrací:
        Mřížku (N + 2) × (N + 2) s hodnotami EMPTY, SHEEP, WOLF a okrajem BORDER.
    """
    space = np.full((size, size), EMPTY, dtype=np.int8)
    start = (size - wolves_side) // 2
    space[start:start + wolves_side, start:start + wolves_side] = WOLF
    free = np.flatnonzero(space == EMPTY)
    space.flat[rng.choice(free, size=sheep, replace=False)] = SHEEP
    return np.pad(space, 1, constant_values=BORDER)


def count(grid: np.ndarray, value: int) -> int:
    """Vrátí počet políček s danou hodnotou."""
    return int(np.count_nonzero(grid == value))


def wolves_step(grid: np.ndarray, p1: float, p2: float,
                rng: np.random.Generator) -> np.ndarray:
    """Vrátí mřížku po tahu všech vlků (první část iterace automatu).

    Vlci se zpracují postupně v pořadí ``cells_in_order(grid, WOLF)`` určeném na začátku
    tahu (vlk narozený v tomto tahu už netáhne). Pro každého vlka:

    - jsou-li v jeho 4-okolí (``neighbours``) ovce, vybere se jedna z nich náhodně se
      stejnou pravděpodobností; s pravděpodobností p1 (``rng.random() < p1``) se na jejím
      políčku objeví nový vlk, jinak je políčko prázdné,
    - není-li v okolí žádná ovce, vlk s pravděpodobností p2 uhyne (jeho políčko je prázdné).

    Změna se projeví ihned, takže další vlk už ulovenou ovci nevidí.

    Parametry:
        grid: mřížka s okrajem (hodnoty EMPTY, SHEEP, WOLF, BORDER); funkce ji nemění.
        p1: pravděpodobnost rozmnožení vlka po ulovení ovce.
        p2: pravděpodobnost úhynu vlka, který v okolí nemá ovci.
        rng: generátor náhodných čísel (``np.random.Generator``).

    Vrací:
        Novou mřížku po tahu vlků.
    """
    # assert  Ověřte, že se okraj mřížky (BORDER) nezměnil.
    # assert  Ověřte, že počet ovcí neklesl víc, než je počet vlků na začátku tahu.
    raise NotImplementedError("Úkol: Doplňte tah vlků v automatu (predator_prey/automaton.py).")


def sheep_step(grid: np.ndarray, p3: float, rng: np.random.Generator) -> np.ndarray:
    """Vrátí mřížku po tahu všech ovcí (druhá část iterace automatu).

    Ovce se zpracují postupně v pořadí ``cells_in_order(grid, SHEEP)`` určeném na začátku
    tahu (ovce narozená v tomto tahu už netáhne). Je-li ve 4-okolí ovce (``neighbours``)
    prázdné políčko, vybere se jedno z prázdných políček náhodně se stejnou
    pravděpodobností a s pravděpodobností p3 (``rng.random() < p3``) se na ně ovce
    rozmnoží. Změna se projeví ihned, takže obsazené políčko už další ovce nevidí jako
    prázdné.

    Parametry:
        grid: mřížka s okrajem (hodnoty EMPTY, SHEEP, WOLF, BORDER); funkce ji nemění.
        p3: pravděpodobnost rozmnožení ovce na prázdné políčko.
        rng: generátor náhodných čísel (``np.random.Generator``).

    Vrací:
        Novou mřížku po tahu ovcí.
    """
    # assert  Ověřte, že se počet vlků nezměnil.
    # assert  Ověřte, že počet ovcí nejvýše zdvojnásobil.
    raise NotImplementedError("Úkol: Doplňte tah ovcí v automatu (predator_prey/automaton.py).")


def checked_grid(result: object, grid: np.ndarray, name: str) -> np.ndarray:
    """Ověří, že tah automatu vrátil mřížku stejného tvaru; jinak vyvolá hlášku ``Úkol:``.

    Častá chyba je změna mřížky na místě bez ``return`` (funkce pak vrací None).
    """
    if not isinstance(result, np.ndarray) or result.shape != grid.shape:
        raise NotImplementedError(
            f"Úkol: Funkce {name} vrací {type(result).__name__}, ne mřížku np.ndarray "
            f"rozměru {grid.shape[0]} × {grid.shape[1]}. Opravte ji: vraťte novou mřížku "
            "(predator_prey/automaton.py).")
    return result


def simulate_automaton(size: int, sheep: int, wolves_side: int, p1: float, p2: float,
                       p3: float, iterations: int, seed: int) -> AutomatonRun:
    """Simuluje automat zadaný počet iterací; počty ovcí a vlků ukládá po každé iteraci.

    Vymřou-li obě populace, nebo zaplní-li ovce celý prostor, stav se už nemění
    (MATLAB v takové situaci cyklus ukončí); zbývající počty jsou stejné jako poslední.
    """
    rng = np.random.default_rng(seed)
    grid = initial_grid(size, sheep, wolves_side, rng)
    initial = grid.copy()
    n_sheep = np.zeros(iterations + 1, dtype=int)
    n_wolves = np.zeros(iterations + 1, dtype=int)
    n_sheep[0], n_wolves[0] = count(grid, SHEEP), count(grid, WOLF)
    stopped_at = None
    for i in range(1, iterations + 1):
        grid = checked_grid(wolves_step(grid, p1, p2, rng), grid, "wolves_step")
        grid = checked_grid(sheep_step(grid, p3, rng), grid, "sheep_step")
        n_sheep[i], n_wolves[i] = count(grid, SHEEP), count(grid, WOLF)
        if (n_sheep[i] == 0 and n_wolves[i] == 0) or n_sheep[i] == size * size:
            n_sheep[i + 1:], n_wolves[i + 1:] = n_sheep[i], n_wolves[i]
            stopped_at = i
            break
    return AutomatonRun(initial, grid, n_sheep, n_wolves, stopped_at)
