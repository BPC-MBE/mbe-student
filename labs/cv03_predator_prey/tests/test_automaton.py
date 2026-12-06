# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 3
Soubor  : tests/test_automaton.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy populačního celulárního automatu (predator_prey/automaton.py): tah vlků a tah
    ovcí (úkoly cvičení) na malých mřížkách s ručně určeným výsledkem (pravděpodobnosti
    0 a 1), četnosti náhodných jevů na mnoha nezávislých případech (binomické rozdělení,
    tolerance 5 směrodatných odchylek) a statistické srovnání celé simulace s 48 běhy
    původního skriptu MATLAB v Octave (tests/data/octave_cv03_automat.npz). Automat je
    náhodný a generátor Octave se od generátoru numpy liší, proto se s Octave porovnávají
    jen průměry počtů ovcí a vlků.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from predator_prey.automaton import (BORDER, EMPTY, SHEEP, WOLF, cells_in_order, checked_grid,
                                     count, initial_grid, neighbours, sheep_step,
                                     simulate_automaton, wolves_step)

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

Z_MAX = 5.0  # tolerance statistických testů: 5 směrodatných odchylek (planý poplach < 1e-6)


def grid_from(rows: list[str]) -> np.ndarray:
    """Vytvoří mřížku s okrajem z textu: '.' prázdné, 'S' ovce, 'W' vlk."""
    codes = {".": EMPTY, "S": SHEEP, "W": WOLF}
    space = np.array([[codes[ch] for ch in row] for row in rows], dtype=np.int8)
    return np.pad(space, 1, constant_values=BORDER)


def text_of(grid: np.ndarray) -> list[str]:
    """Převede vnitřek mřížky zpět na text (pro srovnání s očekávaným stavem)."""
    chars = {EMPTY: ".", SHEEP: "S", WOLF: "W"}
    return ["".join(chars[int(v)] for v in row) for row in grid[1:-1, 1:-1]]


def binomial_ok(successes: int, n: int, p: float) -> bool:
    """Ověří, že četnost úspěchů odpovídá pravděpodobnosti p (|z| < Z_MAX)."""
    return abs(successes - n * p) < Z_MAX * math.sqrt(n * p * (1 - p))


def pattern(size: int, step: int, offset: int, cell: int) -> np.ndarray:
    """Vrátí prázdný prostor size × size s hodnotou cell v bodech (offset + i·step, …)."""
    space = np.full((size, size), EMPTY, dtype=np.int8)
    space[offset::step, offset::step] = cell
    return space


class TestHelpers:
    def test_cells_in_order_by_columns(self) -> None:
        # Pořadí jako find v MATLABu: sloupec 1 (řádky 2, 3), pak sloupec 2.
        g = grid_from([".W", "W.", "W."])
        assert cells_in_order(g, WOLF) == [(2, 1), (3, 1), (1, 2)]

    def test_neighbours(self) -> None:
        assert neighbours(3, 5) == [(2, 5), (4, 5), (3, 4), (3, 6)]

    def test_initial_grid(self) -> None:
        # Skript: 240 ovcí, vlci ve čtverci 7 × 7 v řádcích a sloupcích 17–23 (MATLAB, bez
        # okraje), okraj hodnoty 4.
        g = initial_grid(40, 240, 7, np.random.default_rng(0))
        assert g.shape == (42, 42)
        assert count(g, SHEEP) == 240 and count(g, WOLF) == 49
        assert np.all(g[17:24, 17:24] == WOLF)
        assert np.all(g[0, :] == BORDER) and np.all(g[:, -1] == BORDER)

    def test_checked_grid(self) -> None:
        g = grid_from(["W."])
        assert checked_grid(g.copy(), g, "wolves_step").shape == g.shape
        with pytest.raises(NotImplementedError, match="vraťte novou mřížku"):
            checked_grid(None, g, "wolves_step")


class TestWolvesStep:
    @student_task
    @pytest.mark.parametrize("p1, expected", [(1.0, ["WW."]), (0.0, ["W.."])])
    def test_hunting(self, p1, expected) -> None:
        # Ovce v okolí: s p1 = 1 je na jejím místě nový vlk, s p1 = 0 je políčko prázdné;
        # vlk, který lovil, neuhyne ani s p2 = 1.
        g = grid_from(["WS."])
        out = wolves_step(g, p1, 1.0, np.random.default_rng(0))
        assert text_of(out) == expected
        assert text_of(g) == ["WS."]  # vstup se nemění

    @student_task
    @pytest.mark.parametrize("p2, expected", [(1.0, ["..."]), (0.0, [".W."])])
    def test_dying(self, p2, expected) -> None:
        # Bez ovce v okolí vlk s p2 = 1 uhyne, s p2 = 0 přežije.
        out = wolves_step(grid_from([".W."]), 1.0, p2, np.random.default_rng(0))
        assert text_of(out) == expected

    @student_task
    def test_newborn_wolf_does_not_hunt(self) -> None:
        # Nový vlk v tomto tahu netáhne: z „W S S“ vznikne „W W S“, ne „W W W“.
        out = wolves_step(grid_from(["WSS"]), 1.0, 0.0, np.random.default_rng(0))
        assert text_of(out) == ["WWS"]

    @student_task
    def test_order_and_immediate_update(self) -> None:
        # Ovce uprostřed, vlk nahoře (sloupec 2) a vlk vlevo (sloupec 1). Po sloupcích táhne
        # první vlk vlevo: ovci uloví a rozmnoží se (p1 = 1). Vlk nahoře pak ovci nevidí
        # (změna platí ihned) a s p2 = 1 uhyne. Při zpracování po řádcích by to bylo naopak.
        g = grid_from([".W.", "WS.", "..."])
        out = wolves_step(g, 1.0, 1.0, np.random.default_rng(0))
        assert text_of(out) == ["...", "WW.", "..."]

    @student_task
    def test_border_and_sheep_unchanged_elsewhere(self) -> None:
        g = grid_from(["W.S", "...", "S.W"])
        out = wolves_step(g, 0.5, 0.0, np.random.default_rng(3))
        assert np.all(out[0, :] == BORDER) and np.all(out[:, 0] == BORDER)
        assert text_of(out) == ["W.S", "...", "S.W"]

    @student_task
    def test_returns_new_grid(self) -> None:
        g = grid_from(["W."])
        out = wolves_step(g, 0.5, 0.5, np.random.default_rng(0))
        assert isinstance(out, np.ndarray) and out.shape == g.shape

    @student_task
    def test_probability_p1(self) -> None:
        # 1040 nezávislých dvojic vlk–ovce (každý vlk má v okolí jedinou ovci):
        # podíl nových vlků odpovídá p1 = 0,3 (binomicky, 5 směrodatných odchylek).
        space = np.full((40, 40), EMPTY, dtype=np.int8)
        space[0::2, 0:39:3] = WOLF
        space[0::2, 1:39:3] = SHEEP
        g = np.pad(space, 1, constant_values=BORDER)
        pairs = count(g, WOLF)
        born = sum(count(wolves_step(g, 0.3, 0.0, np.random.default_rng(seed)), WOLF) - pairs
                   for seed in range(4))
        assert binomial_ok(born, 4 * pairs, 0.3)

    @student_task
    def test_probability_p2(self) -> None:
        # Osamocení vlci bez ovcí: podíl uhynulých odpovídá p2 = 0,3.
        g = np.pad(pattern(40, 2, 0, WOLF), 1, constant_values=BORDER)
        n = count(g, WOLF)
        dead = sum(n - count(wolves_step(g, 0.5, 0.3, np.random.default_rng(seed)), WOLF)
                   for seed in range(4))
        assert binomial_ok(dead, 4 * n, 0.3)

    @student_task
    def test_prey_chosen_uniformly(self) -> None:
        # Vlk obklopený čtyřmi ovcemi (p1 = 1): nový vlk je v každém ze čtyř směrů zhruba
        # ve čtvrtině případů (800 případů, binomicky).
        space = pattern(40, 4, 1, WOLF)
        centres = np.argwhere(space == WOLF)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            space[centres[:, 0] + dr, centres[:, 1] + dc] = SHEEP
        g = np.pad(space, 1, constant_values=BORDER)
        hits = np.zeros(4, dtype=int)
        for seed in range(8):
            out = wolves_step(g, 1.0, 0.0, np.random.default_rng(seed))
            for k, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                hits[k] += np.count_nonzero(out[centres[:, 0] + 1 + dr,
                                                centres[:, 1] + 1 + dc] == WOLF)
        assert hits.sum() == 8 * len(centres)
        assert all(binomial_ok(int(h), int(hits.sum()), 0.25) for h in hits)


class TestSheepStep:
    @student_task
    def test_reproduction(self) -> None:
        # p3 = 1: na právě jedno prázdné políčko okolí přibude ovce; p3 = 0: beze změny.
        g = grid_from(["...", ".S.", "..."])
        out = sheep_step(g, 1.0, np.random.default_rng(0))
        assert count(out, SHEEP) == 2
        assert sum(out[cell] == SHEEP for cell in neighbours(2, 2)) == 1
        assert text_of(sheep_step(g, 0.0, np.random.default_rng(0))) == text_of(g)

    @student_task
    def test_only_into_empty_cells(self) -> None:
        # Ovce mezi vlky a okrajem nemá prázdné políčko: nic se nezmění.
        g = grid_from(["SW", "W."])
        assert text_of(sheep_step(g, 1.0, np.random.default_rng(0))) == ["SW", "W."]

    @student_task
    def test_newborn_sheep_does_not_reproduce(self) -> None:
        # Chodba nad vlky: ovce na začátku se rozmnoží o jedno políčko, nová ovce už netáhne.
        g = grid_from(["S...", "WWWW"])
        out = sheep_step(g, 1.0, np.random.default_rng(0))
        assert text_of(out) == ["SS..", "WWWW"]

    @student_task
    def test_filled_cell_not_reused(self) -> None:
        # Chodba „S . S .“ nad vlky: první ovce (sloupec 1) obsadí sousední políčko; druhá
        # ovce pak má jediné prázdné políčko vpravo a s p3 = 1 ho obsadí vždy. Ovce, která
        # by vybírala podle stavu na začátku tahu, by v polovině případů zvolila obsazené
        # políčko (20 běhů).
        g = grid_from(["S.S.", "WWWW"])
        for seed in range(20):
            out = sheep_step(g, 1.0, np.random.default_rng(seed))
            assert text_of(out) == ["SSSS", "WWWW"], seed

    @student_task
    def test_wolves_unchanged(self) -> None:
        g = initial_grid(40, 240, 7, np.random.default_rng(5))
        out = sheep_step(g, 0.5, np.random.default_rng(6))
        np.testing.assert_array_equal(out == WOLF, g == WOLF)
        np.testing.assert_array_equal(out == BORDER, g == BORDER)
        assert count(g, SHEEP) <= count(out, SHEEP) <= 2 * count(g, SHEEP)

    @student_task
    def test_probability_and_direction(self) -> None:
        # 169 osamocených ovcí se čtyřmi prázdnými sousedy, 4 běhy: s p3 = 0,3 se rozmnoží
        # zhruba 30 % ovcí; s p3 = 1 je nová ovce v každém směru zhruba ve čtvrtině případů.
        space = pattern(39, 3, 1, SHEEP)
        centres = np.argwhere(space == SHEEP) + 1
        g = np.pad(space, 1, constant_values=BORDER)
        n = count(g, SHEEP)
        born = sum(count(sheep_step(g, 0.3, np.random.default_rng(s)), SHEEP) - n
                   for s in range(4))
        assert binomial_ok(born, 4 * n, 0.3)
        hits = np.zeros(4, dtype=int)
        for seed in range(4):
            out = sheep_step(g, 1.0, np.random.default_rng(seed))
            for k, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                hits[k] += np.count_nonzero(out[centres[:, 0] + dr, centres[:, 1] + dc] == SHEEP)
        assert hits.sum() == 4 * n
        assert all(binomial_ok(int(h), int(hits.sum()), 0.25) for h in hits)


class TestSimulation:
    @student_task
    def test_reproducible_with_seed(self) -> None:
        a = simulate_automaton(20, 60, 3, 0.5, 0.2, 0.2, 30, seed=7)
        b = simulate_automaton(20, 60, 3, 0.5, 0.2, 0.2, 30, seed=7)
        c = simulate_automaton(20, 60, 3, 0.5, 0.2, 0.2, 30, seed=8)
        np.testing.assert_array_equal(a.sheep, b.sheep)
        np.testing.assert_array_equal(a.final, b.final)
        assert not np.array_equal(a.sheep, c.sheep)

    @student_task
    def test_stops_when_both_extinct(self) -> None:
        # Bez ovcí a s p2 = 1 vlci uhynou v 1. iteraci; počty se dál nemění.
        run = simulate_automaton(10, 0, 3, 0.5, 1.0, 0.2, 5, seed=0)
        assert run.stopped_at == 1
        np.testing.assert_array_equal(run.wolves, [9, 0, 0, 0, 0, 0])
        np.testing.assert_array_equal(run.sheep, np.zeros(6))

    @student_task
    def test_stops_when_space_full(self) -> None:
        # Bez vlků, 99 ovcí ve 10 × 10 a p3 = 1: poslední políčko se zaplní v 1. iteraci.
        run = simulate_automaton(10, 99, 0, 0.5, 0.2, 1.0, 4, seed=0)
        assert run.stopped_at == 1
        np.testing.assert_array_equal(run.sheep, [99, 100, 100, 100, 100])

    @student_task
    @pytest.mark.parametrize("setting, p2", [("p2_02", 0.2), ("p2_04", 0.4)])
    def test_matches_octave_statistically(self, octave_automat, setting, p2) -> None:
        # 30 běhů (seed 0–29, 20 iterací) proti 48 běhům Octave: průměrné počty ovcí a vlků
        # po iteracích 1, 2, 5, 10, 20 se liší méně než 5 směrodatných odchylek rozdílu
        # průměrů (verify_cv03.py: 200 běhů Pythonu, největší |z| 2,3).
        oct_sheep = octave_automat[f"sheep_{setting}"].astype(float)
        oct_wolves = octave_automat[f"wolves_{setting}"].astype(float)
        runs = [simulate_automaton(40, 240, 7, 0.5, p2, 0.2, 20, seed) for seed in range(30)]
        py_sheep = np.array([r.sheep for r in runs], dtype=float)
        py_wolves = np.array([r.wolves for r in runs], dtype=float)
        for it in (1, 2, 5, 10, 20):
            for py, oc in ((py_sheep[:, it], oct_sheep[:, it]),
                           (py_wolves[:, it], oct_wolves[:, it])):
                se = math.sqrt(py.var(ddof=1) / len(py) + oc.var(ddof=1) / len(oc))
                # Dolní mez 0,5 jedince brání nulové odchylce, kdyby v obou souborech vyšla
                # stejná hodnota ve všech bězích.
                assert abs(py.mean() - oc.mean()) < Z_MAX * max(se, 0.5), (it, py.mean(),
                                                                           oc.mean())
