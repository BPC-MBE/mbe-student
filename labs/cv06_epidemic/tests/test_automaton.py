# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 6
Soubor  : tests/test_automaton.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy celulárního automatu šíření nákazy mezi městy (rozšiřující úkol, D79): pravidla
    nákazy a uzdravení (úkoly), rozmístění měst, silnic a nádraží, přenos vlakem, očkování,
    opatření a determinismus pro daný seed (np.random.Generator, pevné pořadí losování).
    Kontrolní čísla běhu se seedem 1 jsou z řešení (docs/wp_log/WP-3.6/verify_cv06.py).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from epidemic import app
from epidemic.automaton import (EMPTY, INFECTED, NOT_REACHED, RECOVERED, SUSCEPTIBLE,
                                checked_mask, infect, infected_neighbours, initial_state,
                                make_layout, recover, simulate_automaton, train_transfer,
                                vaccinate)
from epidemic.config import load_config
import main as entry

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

CFG = load_config(*entry.CONFIG_FILES).automaton
LAYOUT = make_layout(CFG.rows, CFG.cols, {"A": tuple(CFG.city_a), "B": tuple(CFG.city_b),
                                          "C": tuple(CFG.city_c)}, CFG.road_width)


def run(seed: int = 1, closure: bool = False, cure: bool = False, **changes):
    rules = replace(app.automaton_rules(CFG, closure, cure), **changes)
    return simulate_automaton(LAYOUT, rules, CFG.density_city, CFG.density_rural,
                              tuple(CFG.start_cell), CFG.initial_infected, CFG.steps, seed,
                              (0, 20, 250))


def grid(rows: list[str]) -> np.ndarray:
    """Mřížka z textu: . prázdná, S, I, R."""
    codes = {".": EMPTY, "S": SUSCEPTIBLE, "I": INFECTED, "R": RECOVERED}
    return np.array([[codes[c] for c in row] for row in rows], dtype=np.int8)


class TestLayout:
    def test_roads_and_stations(self) -> None:
        # Silnice šířky 3 v řádcích 18–20 mezi okraji měst (sloupce 22–29 a 50–57),
        # nádraží 3 × 3 uprostřed měst A (18–20, 10–12) a C (18–20, 66–68).
        rows, cols = np.nonzero(LAYOUT.roads)
        assert set(rows) == {18, 19, 20}
        assert set(cols) == set(range(22, 30)) | set(range(50, 58))
        for name, (c0, c1) in {"A": (10, 12), "C": (66, 68)}.items():
            r, c = np.nonzero(LAYOUT.stations[name])
            assert (r.min(), r.max(), c.min(), c.max()) == (18, 20, c0, c1)

    def test_initial_state(self) -> None:
        state = initial_state(LAYOUT, CFG.density_city, CFG.density_rural,
                              tuple(CFG.start_cell), 3, np.random.default_rng(5))
        assert np.all(state[LAYOUT.roads] == SUSCEPTIBLE)
        assert np.count_nonzero(state == INFECTED) == 3
        assert state[tuple(CFG.start_cell)] == INFECTED
        # Pro seed 5 (kontrolní čísla řešení): 1760 prázdných, 1437 náchylných buněk.
        assert np.bincount(state.ravel()).tolist() == [1760, 1437, 3]

    def test_neighbours(self) -> None:
        state = grid(["SIS", "IS.", "S.I"])
        counts = infected_neighbours(state, np.ones(state.shape, dtype=bool))
        assert counts.tolist() == [[2, 0, 1], [0, 2, 1], [1, 1, 0]]
        closed = np.ones(state.shape, dtype=bool)
        closed[0, 1] = False                      # uzavřená buňka nikoho nenakazí
        assert infected_neighbours(state, closed).tolist() == [[1, 0, 0], [0, 1, 1],
                                                               [1, 1, 0]]


class TestInfect:
    @student_task
    def test_certain_and_impossible(self) -> None:
        state = grid(["SIS.", "SSRS", "....", "IS.S"])
        open_cells = np.ones(state.shape, dtype=bool)
        new = infect(state, 1.0, open_cells, np.random.default_rng(0))
        expected = np.zeros(state.shape, dtype=bool)
        for cell in ((0, 0), (0, 2), (1, 1), (3, 1)):
            expected[cell] = True
        assert np.array_equal(new, expected)
        assert not np.any(infect(state, 0.0, open_cells, np.random.default_rng(0)))
        before = state.copy()
        closed = open_cells.copy()
        closed[1, 1] = False
        assert not infect(state, 1.0, closed, np.random.default_rng(0))[1, 1]
        closed = open_cells.copy()
        closed[0, 1] = False                      # nakažený na uzavřené buňce nikoho nenakazí
        assert not np.any(infect(state, 1.0, closed, np.random.default_rng(0))[0, [0, 2]])
        assert np.array_equal(state, before)      # funkce mřížku nemění

    @student_task
    @pytest.mark.parametrize("k, expected", [(1, 0.3), (2, 0.51), (4, 0.7599)])
    def test_probability(self, k: int, expected: float) -> None:
        # Náchylná buňka s k nakaženými sousedy se nakazí s pravděpodobností 1 − (1 − p)^k
        # (p = 0,3). Mřížka 300 × 300 s náhodně rozmístěnými S a I (po 50 %); tolerance
        # 4 směrodatné odchylky podílu.
        state = np.where(np.random.default_rng(7).random((300, 300)) < 0.5, SUSCEPTIBLE,
                         INFECTED).astype(np.int8)
        open_cells = np.ones(state.shape, dtype=bool)
        count = infected_neighbours(state, open_cells)
        target = (state == SUSCEPTIBLE) & (count == k)
        new = infect(state, 0.3, open_cells, np.random.default_rng(11))
        sigma = np.sqrt(expected * (1 - expected) / target.sum())
        assert target.sum() > 2000
        assert new[target].mean() == pytest.approx(expected, abs=4 * sigma)
        assert not np.any(new[(state != SUSCEPTIBLE) | (count == 0)])

    @student_task
    def test_one_draw_per_step(self) -> None:
        # Jedno losování rng.random(state.shape) za krok: generátor je po volání ve stejném
        # stavu jako po jednom vylosování pole tvaru mřížky (determinismus pro seed).
        state = grid(["SIS", "SSS"])
        rng, check = np.random.default_rng(3), np.random.default_rng(3)
        infect(state, 0.5, np.ones(state.shape, dtype=bool), rng)
        check.random(state.shape)
        assert rng.random() == check.random()


class TestRecover:
    @student_task
    def test_recovery(self) -> None:
        state = grid(["IIS", "R.I"])
        age = np.array([[5, 4, 9], [9, 0, 6]])
        new = recover(state, age, 5, 0)
        assert np.array_equal(new, grid(["RIS", "R.R"]))
        assert np.array_equal(state, grid(["IIS", "R.I"]))      # funkce mřížku nemění

    @student_task
    def test_immunity_loss(self) -> None:
        state = grid(["RRI", "S.R"])
        age = np.array([[10, 9, 1], [30, 3, 12]])
        assert np.array_equal(recover(state, age, 5, 10), grid(["SRI", "S.S"]))
        assert np.array_equal(recover(state, age, 5, 0), state)

    @student_task
    def test_population_kept(self) -> None:
        state = initial_state(LAYOUT, 0.85, 0.08, (10, 4), 50, np.random.default_rng(2))
        new = recover(state, np.full(state.shape, 7), 5, 3)
        assert np.count_nonzero(new != EMPTY) == np.count_nonzero(state != EMPTY)


class TestDoneRules:
    def test_train(self) -> None:
        state = np.where(LAYOUT.roads | LAYOUT.stations["A"] | LAYOUT.stations["C"],
                         SUSCEPTIBLE, EMPTY).astype(np.int8)
        rng = np.random.default_rng(0)
        assert not np.any(train_transfer(state, LAYOUT.stations, 1.0, rng))  # nikdo nakažený
        state[19, 11] = INFECTED                                  # nádraží A
        new = train_transfer(state, LAYOUT.stations, 1.0, rng)
        assert np.count_nonzero(new) == 1 and np.all(LAYOUT.stations["C"][new])
        assert not np.any(train_transfer(state, LAYOUT.stations, 0.0, rng))

    def test_vaccinate(self) -> None:
        state = grid(["SSI", "R.S"])
        assert not np.any(vaccinate(state, 0.0, np.random.default_rng(0)))
        assert np.array_equal(vaccinate(state, 1.0, np.random.default_rng(0)),
                              state == SUSCEPTIBLE)

    def test_checked_mask(self) -> None:
        state = grid(["SS"])
        with pytest.raises(NotImplementedError, match="Úkol: Funkce infect vrací NoneType"):
            checked_mask(None, state, "infect")
        assert checked_mask(np.zeros((1, 2), dtype=bool), state, "infect").shape == (1, 2)


class TestSimulation:
    @student_task
    def test_seed_1(self) -> None:
        # Kontrolní čísla řešení (seed 1, base.yaml): 1408 osob, nákazu prodělalo 1268,
        # B zasaženo v kroku 75, C v kroku 53 (vlakem), konec epidemie v kroku 150.
        r = run()
        assert r.population == {"A": 416, "B": 402, "C": 408, "celkem": 1408}
        assert r.ever_infected == {"A": 412, "B": 401, "C": 395, "celkem": 1268}
        assert r.reached == {"A": 0, "B": 75, "C": 53}
        assert (r.closed_at, r.ended_at) == (NOT_REACHED, 150)

    @student_task
    def test_measures(self) -> None:
        # Uzavření při 10 % nakažených v některém městě (krok 57): B nezasaženo, C zasaženo
        # vlakem před uzavřením. Lék od kroku 60: nákazu prodělá 313 osob. Bez vlaku
        # nákaza v A vymře dřív, než se dostane po silnici do B.
        closed = run(closure=True)
        assert (closed.closed_at, closed.reached["B"], closed.ever_infected["celkem"]) == (
            57, NOT_REACHED, 821)
        assert run(cure=True).ever_infected["celkem"] == 313
        no_train = run(train=False)
        assert no_train.reached == {"A": 0, "B": NOT_REACHED, "C": NOT_REACHED}

    @student_task
    def test_closed_roads_from_start(self) -> None:
        # Silnice uzavřené od kroku 0 a bez vlaku: nákaza zůstane v A (seedy 1–5).
        for seed in range(1, 6):
            r = run(seed, train=False, close_step=0)
            assert r.reached["B"] == r.reached["C"] == NOT_REACHED

    @student_task
    def test_invariants(self) -> None:
        r = run(seed=4, immunity_steps=20)
        for name in ("A", "B", "C"):
            totals = r.counts[name].sum(axis=1)
            assert np.all(totals == r.population[name])     # počet osob ve městě se nemění
        assert np.count_nonzero(r.snapshots[0] == INFECTED) == CFG.initial_infected
        assert set(r.snapshots) == {0, 20, 250}

    @student_task
    def test_deterministic(self) -> None:
        a, b, c = run(seed=3), run(seed=3), run(seed=4)
        assert a.reached == b.reached and a.ever_infected == b.ever_infected
        assert all(np.array_equal(a.counts[n], b.counts[n]) for n in ("A", "B", "C"))
        assert not all(np.array_equal(a.counts[n], c.counts[n]) for n in ("A", "B", "C"))
