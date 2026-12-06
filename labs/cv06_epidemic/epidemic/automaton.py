"""Celulární automat šíření nákazy mezi třemi městy (rozšiřující úkol cvičení 6, D79).

Prostor je obdélníková mřížka. Každá buňka je prázdná, nebo je v ní jedna osoba ve
stavu S (náchylná), I (nakažená) nebo R (imunní: uzdravená nebo očkovaná). Města A, B
a C jsou husté shluky osob, okolí měst je řídce osídlené. Města A–B a B–C spojují
silnice: úzké pásy buněk plně obsazené osobami, kterými se nákaza šíří jen mezi
sousedními buňkami. Města A a C spojuje navíc rychlovlak: nádraží je čtverec 3 × 3 buňky
uprostřed města a nakažený na nádraží v každém kroku s pravděpodobností p_vlak nakazí
náchylnou osobu na druhém nádraží.

Jeden krok automatu (synchronně, ze stavu na začátku kroku):

1. nákaza od sousedů (``infect``, úkol) a přenos vlakem (``train_transfer``),
2. uzdravení a ztráta imunity (``recover``, úkol),
3. očkování náchylných po nasazení léku (``vaccinate``),
4. věk buněk: počet kroků ve stávajícím stavu (po změně stavu 0).

Opatření: uzavření silnic a vlaku od zvoleného kroku nebo po překročení podílu nakažených
v některém městě (buňky silnic pak nákazu nepřenášejí ani nepřijímají a vlak nejezdí);
lék od zvoleného kroku zkracuje dobu nemoci a umožní očkování náchylných.

Generátor náhodných čísel je ``np.random.Generator`` se zadaným seedem; výsledek je pro
daný seed na všech platformách stejný.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EMPTY, SUSCEPTIBLE, INFECTED, RECOVERED = 0, 1, 2, 3
CITY_NAMES = ("A", "B", "C")
STATION_HALF = 1          # nádraží: čtverec (2·1 + 1) × (2·1 + 1) buněk uprostřed města
NOT_REACHED = -1          # krok zasažení města, které nákaza nezasáhla


@dataclass(frozen=True)
class Layout:
    """Rozmístění měst, silnic a nádraží na mřížce (bez osob)."""

    shape: tuple[int, int]                   # (počet řádků, počet sloupců)
    cities: dict[str, tuple[int, int, int, int]]  # město: (řádek od, do, sloupec od, do), včetně
    roads: np.ndarray                        # bool: buňky silnic A–B a B–C
    stations: dict[str, np.ndarray]          # nádraží A a C: bool maska

    def city_mask(self, name: str) -> np.ndarray:
        """Vrátí bool masku buněk města."""
        r0, r1, c0, c1 = self.cities[name]
        mask = np.zeros(self.shape, dtype=bool)
        mask[r0:r1 + 1, c0:c1 + 1] = True
        return mask


def make_layout(rows: int, cols: int, cities: dict[str, tuple[int, int, int, int]],
                road_width: int) -> Layout:
    """Vrátí rozmístění: města jako obdélníky, silnice A–B a B–C jako vodorovné pásy
    šířky ``road_width`` mezi okraji měst (ve výšce středu města vlevo), nádraží A a C."""
    roads = np.zeros((rows, cols), dtype=bool)
    for left, right in (("A", "B"), ("B", "C")):
        r0, r1, _, c_left = cities[left]
        _, _, c_right, _ = cities[right]
        middle = (r0 + r1) // 2
        top = middle - (road_width - 1) // 2
        roads[top:top + road_width, c_left + 1:c_right] = True
    stations = {}
    for name in ("A", "C"):
        r0, r1, c0, c1 = cities[name]
        rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
        mask = np.zeros((rows, cols), dtype=bool)
        mask[rc - STATION_HALF:rc + STATION_HALF + 1, cc - STATION_HALF:cc + STATION_HALF + 1] = True
        stations[name] = mask
    return Layout((rows, cols), dict(cities), roads, stations)


def initial_state(layout: Layout, density_city: float, density_rural: float,
                  start_cell: tuple[int, int], initial_infected: int,
                  rng: np.random.Generator) -> np.ndarray:
    """Vrátí počáteční mřížku: osoby ve městech s hustotou ``density_city``, v okolí
    s hustotou ``density_rural``, na silnicích a nádražích všude (los
    ``rng.random(shape) < hustota``); buňka ``start_cell`` je vždy obsazená a nakažených je
    ``initial_infected`` osob nejblíže k ní (vzdálenost středů buněk), ostatní jsou
    náchylné."""
    urban = np.zeros(layout.shape, dtype=bool)
    for name in CITY_NAMES:
        urban |= layout.city_mask(name)
    density = np.where(urban, density_city, density_rural)
    occupied = rng.random(layout.shape) < density
    for mask in (layout.roads, *layout.stations.values()):
        occupied |= mask
    row, col = start_cell
    occupied[row, col] = True
    state = np.where(occupied, SUSCEPTIBLE, EMPTY).astype(np.int8)
    candidates = np.flatnonzero(occupied)
    distance = np.hypot(candidates // layout.shape[1] - row, candidates % layout.shape[1] - col)
    nearest = candidates[np.argsort(distance, kind="stable")[:initial_infected]]
    state.flat[nearest] = INFECTED
    return state


def infected_neighbours(state: np.ndarray, open_cells: np.ndarray) -> np.ndarray:
    """Vrátí pro každou buňku počet nakažených mezi jejími čtyřmi sousedy (nahoře, dole,
    vlevo, vpravo), kteří leží v buňkách ``open_cells`` (bool); buňky mimo mřížku se
    nepočítají."""
    source = ((state == INFECTED) & open_cells).astype(np.int8)
    count = np.zeros(state.shape, dtype=np.int8)
    count[1:, :] += source[:-1, :]
    count[:-1, :] += source[1:, :]
    count[:, 1:] += source[:, :-1]
    count[:, :-1] += source[:, 1:]
    return count


def infect(state: np.ndarray, p: float, open_cells: np.ndarray,
           rng: np.random.Generator) -> np.ndarray:
    """Vrátí bool masku buněk, které se v tomto kroku nakazí od sousedů.

    Náchylná osoba v buňce ``open_cells`` s k nakaženými sousedy (``infected_neighbours``)
    se nakazí s pravděpodobností 1 − (1 − p)^k: každý nakažený soused ji nakazí nezávisle
    s pravděpodobností p. Postup: jednou za krok se vylosuje ``u = rng.random(state.shape)``
    (jedno číslo pro každou buňku) a buňka se nakazí, je-li u < 1 − (1 − p)^k.
    Buňky mimo ``open_cells`` (uzavřená silnice) se nenakazí ani nikoho nenakazí.

    Parametry:
        state: mřížka stavů (EMPTY, SUSCEPTIBLE, INFECTED, RECOVERED); funkce ji nemění.
        p: pravděpodobnost přenosu od jednoho nakaženého souseda za krok.
        open_cells: bool maska buněk, ve kterých se nákaza šíří.
        rng: generátor náhodných čísel (``np.random.Generator``).

    Vrací:
        Bool masku nově nakažených buněk (stejný tvar jako state).
    """
    # assert  Ověřte, že nově nakažené jsou jen náchylné osoby v otevřených buňkách.
    # assert  Ověřte, že pro p = 1 se nakazí každá náchylná osoba s nakaženým sousedem.
    raise NotImplementedError(
        "Úkol: Doplňte pravidlo nákazy od sousedů v automatu (epidemic/automaton.py).")


def recover(state: np.ndarray, age: np.ndarray, infectious_steps: int,
            immunity_steps: int) -> np.ndarray:
    """Vrátí mřížku po uzdravení nakažených a ztrátě imunity (bez nových nákaz).

    - Nakažená osoba s ``age`` ≥ ``infectious_steps`` se uzdraví a je imunní (stav R);
      nakažená je tedy právě ``infectious_steps`` kroků.
    - Imunní osoba s ``age`` ≥ ``immunity_steps`` ztratí imunitu a je znovu náchylná
      (stav S); ``immunity_steps`` = 0 znamená trvalou imunitu.
    - Ostatní buňky se nemění.

    Parametry:
        state: mřížka stavů; funkce ji nemění.
        age: kolikátý krok je každá buňka ve svém stavu, včetně právě prováděného kroku
            (osoba nakažená v kroku k má v kroku k + 1 hodnotu 1, v kroku k + 2 hodnotu 2 …).
        infectious_steps: doba nemoci (infekčnosti) v krocích.
        immunity_steps: doba imunity v krocích; 0 = trvalá imunita.

    Vrací:
        Novou mřížku stavů.
    """
    # assert  Ověřte, že se počet osob (neprázdných buněk) nezměnil.
    # assert  Ověřte, že s immunity_steps = 0 nikdo nepřejde z R do S.
    raise NotImplementedError(
        "Úkol: Doplňte pravidlo uzdravení a ztráty imunity v automatu "
        "(epidemic/automaton.py).")


def train_transfer(state: np.ndarray, stations: dict[str, np.ndarray], p_train: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Vrátí bool masku buněk nakažených cestujícími vlakem mezi nádražími A a C.

    Pro každý směr (A → C, C → A): je-li na výchozím nádraží aspoň jeden nakažený, vylosuje
    se ``rng.random()``; je-li menší než ``p_train``, nakazí se jedna náchylná osoba na
    cílovém nádraží (vybraná ``rng.integers`` z náchylných v pořadí řádků).
    """
    new = np.zeros(state.shape, dtype=bool)
    for source, target in (("A", "C"), ("C", "A")):
        if not np.any(state[stations[source]] == INFECTED):
            continue
        if rng.random() >= p_train:
            continue
        candidates = np.flatnonzero(stations[target] & (state == SUSCEPTIBLE))
        if candidates.size:
            new.flat[candidates[rng.integers(candidates.size)]] = True
    return new


def vaccinate(state: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Vrátí bool masku náchylných osob očkovaných v tomto kroku (každá s pravděpodobností
    ``rate``; los ``rng.random(state.shape)`` jen při kladném ``rate``)."""
    if rate <= 0:
        return np.zeros(state.shape, dtype=bool)
    return (state == SUSCEPTIBLE) & (rng.random(state.shape) < rate)


def checked_mask(result: object, state: np.ndarray, name: str) -> np.ndarray:
    """Ověří, že pravidlo vrátilo pole tvaru mřížky; jinak vyvolá hlášku ``Úkol:``."""
    if not isinstance(result, np.ndarray) or result.shape != state.shape:
        raise NotImplementedError(
            f"Úkol: Funkce {name} vrací {type(result).__name__}, ne pole np.ndarray rozměru "
            f"{state.shape[0]} × {state.shape[1]}. Opravte ji (epidemic/automaton.py).")
    return result


@dataclass(frozen=True)
class Rules:
    """Pravidla a opatření automatu (kroky jsou celá čísla; −1 = nikdy)."""

    p_infect: float           # pravděpodobnost přenosu od nakaženého souseda za krok
    p_train: float            # pravděpodobnost přenosu vlakem za krok a směr
    train: bool               # rychlovlak A–C jezdí
    infectious_steps: int     # doba nemoci [kroky]
    immunity_steps: int       # doba imunity [kroky]; 0 = trvalá
    close_step: int           # krok uzavření silnic a vlaku; −1 = podle prahu nebo nikdy
    close_threshold: float    # podíl nakažených v některém městě, nad nímž se uzavře; 0 = ne
    cure_step: int            # krok nasazení léku; −1 = nikdy
    cure_infectious_steps: int  # doba nemoci po nasazení léku [kroky]
    vaccination_rate: float   # pravděpodobnost očkování náchylné osoby za krok po nasazení léku


@dataclass(frozen=True)
class AutomatonRun:
    """Výsledek simulace automatu; index časových řad = krok (0 = počáteční stav)."""

    layout: Layout
    snapshots: dict[int, np.ndarray]   # mřížky stavů ve vybraných krocích
    counts: dict[str, np.ndarray]      # město: počty (kroky + 1) × 3 [S, I, R]
    ever_infected: dict[str, int]      # město (a "celkem"): počet osob, které nákazu prodělaly
    population: dict[str, int]         # město (a "celkem"): počet osob
    reached: dict[str, int]            # město: první krok s nakaženým (NOT_REACHED = nikdy)
    closed_at: int                     # krok uzavření silnic a vlaku (NOT_REACHED = nikdy)
    ended_at: int                      # krok, po kterém nikdo není nakažený (steps = trvá)


def simulate_automaton(layout: Layout, rules: Rules, density_city: float,
                       density_rural: float, start_cell: tuple[int, int],
                       initial_infected: int,
                       steps: int, seed: int,
                       snapshot_steps: tuple[int, ...] = ()) -> AutomatonRun:
    """Simuluje automat zadaný počet kroků se seedem ``seed`` (``np.random.default_rng``).

    Pořadí losování v kroku je pevné: ``infect``, ``train_transfer``, ``vaccinate``.
    Skončí-li epidemie (nikdo není nakažený), stav se už nemění a zbývající počty jsou
    stejné jako poslední; snímky z pozdějších kroků jsou poslední stav.
    """
    rng = np.random.default_rng(seed)
    state = initial_state(layout, density_city, density_rural, start_cell,
                          initial_infected, rng)
    age = np.zeros(layout.shape, dtype=np.int64)
    masks = {name: layout.city_mask(name) for name in CITY_NAMES}
    counts = {name: np.zeros((steps + 1, 3), dtype=np.int64) for name in CITY_NAMES}
    ever = state == INFECTED
    reached = {name: NOT_REACHED for name in CITY_NAMES}
    snapshots: dict[int, np.ndarray] = {}
    closed_at = NOT_REACHED
    ended_at = steps

    def record(k: int) -> None:
        for name, mask in masks.items():
            cells = state[mask]
            counts[name][k] = [np.count_nonzero(cells == v)
                               for v in (SUSCEPTIBLE, INFECTED, RECOVERED)]
            if reached[name] == NOT_REACHED and counts[name][k, 1] > 0:
                reached[name] = k
        if k in snapshot_steps:
            snapshots[k] = state.copy()

    record(0)
    for k in range(1, steps + 1):
        if closed_at == NOT_REACHED and (
                0 <= rules.close_step <= k - 1
                or rules.close_threshold > 0 and any(
                    counts[n][k - 1, 1] > rules.close_threshold * np.count_nonzero(
                        state[masks[n]] != EMPTY) for n in CITY_NAMES)):
            closed_at = k - 1
        closed = closed_at != NOT_REACHED
        cured = 0 <= rules.cure_step <= k - 1
        open_cells = ~layout.roads if closed else np.ones(layout.shape, dtype=bool)
        infected = checked_mask(infect(state, rules.p_infect, open_cells, rng), state, "infect")
        if rules.train and not closed:
            infected = infected | train_transfer(state, layout.stations, rules.p_train, rng)
        vaccinated = vaccinate(state, rules.vaccination_rate if cured else 0.0, rng)
        duration = rules.cure_infectious_steps if cured else rules.infectious_steps
        age = age + 1
        new = checked_mask(recover(state, age, duration, rules.immunity_steps), state,
                           "recover").astype(np.int8)
        new[infected & (state == SUSCEPTIBLE)] = INFECTED
        new[vaccinated & ~infected] = RECOVERED
        age = np.where(new == state, age, 0)
        ever |= new == INFECTED
        state = new
        record(k)
        if not np.any(state == INFECTED):
            ended_at = k
            for name in CITY_NAMES:
                counts[name][k + 1:] = counts[name][k]
            break
    for k in snapshot_steps:
        snapshots.setdefault(k, state.copy())
    population = {name: int(np.count_nonzero(state[m] != EMPTY)) for name, m in masks.items()}
    population["celkem"] = int(np.count_nonzero(state != EMPTY))
    ever_infected = {name: int(np.count_nonzero(ever[m])) for name, m in masks.items()}
    ever_infected["celkem"] = int(np.count_nonzero(ever))
    return AutomatonRun(layout, snapshots, counts, ever_infected, population, reached,
                        closed_at, ended_at)
