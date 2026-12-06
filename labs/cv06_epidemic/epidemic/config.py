"""Načtení, sloučení a kontrola konfigurace ze souborů ``configs/*.yaml``."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

# Metody vlastního integrátoru (integrators.py) a metody scipy.integrate.solve_ivp.
# Seznam je zde záměrně zopakován, aby načtení konfigurace nezáviselo na integrators.py.
SOLVER_METHODS = ("euler", "rk2", "rk4")
REFERENCE_METHODS = ("RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA")
CITY_KEYS = ("city_a", "city_b", "city_c")


@dataclass(frozen=True)
class SolverConfig:
    """Vlastní integrátor s pevným krokem (continuity gate)."""

    method: str     # euler | rk2 | rk4
    h: float        # krok [den]


@dataclass(frozen=True)
class ReferenceConfig:
    """Referenční řešení funkcí solve_ivp (obdoba řešiče modelů v Simulinku)."""

    method: str
    rtol: float
    atol: float       # absolutní tolerance [osoby]
    max_step: float   # největší krok řešiče [den]; 0 = bez omezení


@dataclass(frozen=True)
class SirConfig:
    """Model SIR."""

    r: float            # koeficient přenosu [osoba^-1·den^-1]
    a: float            # rychlost uzdravení nebo úmrtí [den^-1]
    y0: list[float]     # počáteční stav [S(0), I(0), R(0)] [osoby]
    t_end: float        # konec simulace [den]
    phase_s0: list[float]  # S(0) trajektorií ve fázové rovině (I(0) stejné, N stejné)


@dataclass(frozen=True)
class SirsConfig:
    """Model SIRS s konstantním přenosem."""

    r: float            # koeficient přenosu [osoba^-1·den^-1]
    a: float            # rychlost uzdravení nebo úmrtí [den^-1]
    immunity_days: float  # doba trvání imunity B [den]; b = 1/B
    y0: list[float]     # počáteční stav [S(0), I(0), R(0)] [osoby]
    t_end: float        # konec simulace [den]


@dataclass(frozen=True)
class SeasonalConfig:
    """Model SIRS se sezónním přenosem β(t) = max(0; bias − amplitude·sin(2πt/period + phase))."""

    amplitude: float    # amplituda sinusovky [osoba^-1·den^-1]
    bias: float         # posun [osoba^-1·den^-1]
    period: float       # perioda [den]
    phase: float        # fáze [rad]
    a: float            # rychlost uzdravení nebo úmrtí [den^-1]
    immunity_days: float  # doba trvání imunity B [den]; b = 1/B
    y0: list[float]     # počáteční stav [S(0), I(0), R(0)] [osoby]
    t_end: float        # konec simulace [den]
    extinction_threshold: float  # práh vymření [osoby]: I < práh ⇒ I převedeno do R; 0 = bez prahu
    extinction_start: float      # čas, od kterého práh platí [den]
    import_day: float   # den roku zavlečení nakažených (S → I); −1 = bez zavlečení
    import_count: float # počet zavlečených nakažených za rok [osoby]


@dataclass(frozen=True)
class SeirsConfig:
    """Model SEIRS bez demografie."""

    r: float              # koeficient přenosu [osoba^-1·den^-1]
    incubation_days: float  # inkubační doba G [den]; g = 1/G
    infectious_days: float  # střední doba infekčnosti [den]; a = 1/(doba infekčnosti)
    immunity_days: float    # doba trvání imunity B [den]; b = 1/B
    y0: list[float]       # počáteční stav [S(0), E(0), I(0), R(0)] [osoby]
    t_end: float          # konec simulace [den]


@dataclass(frozen=True)
class AutomatonConfig:
    """Celulární automat šíření nákazy mezi třemi městy (rozšiřující úkol)."""

    rows: int                 # počet řádků mřížky
    cols: int                 # počet sloupců mřížky
    city_a: list[int]         # město A: [řádek od, řádek do, sloupec od, sloupec do] (včetně)
    city_b: list[int]
    city_c: list[int]
    road_width: int           # šířka silnic A–B a B–C [buňky]
    density_city: float       # podíl obsazených buněk ve městech
    density_rural: float      # podíl obsazených buněk mimo města
    start_cell: list[int]     # [řádek, sloupec] buňky, u níž je nákaza vypuštěna
    initial_infected: int     # počet nakažených na začátku
    p_infect: float           # pravděpodobnost přenosu od nakaženého souseda za krok
    train: bool               # rychlovlak A–C jezdí
    p_train: float            # pravděpodobnost přenosu vlakem za krok a směr
    infectious_steps: int     # doba nemoci [kroky]
    immunity_steps: int       # doba imunity [kroky]; 0 = trvalá
    closure: bool             # hlavní běh: uzavřít silnice a vlak
    close_step: int           # krok uzavření; −1 = podle prahu
    close_threshold: float    # podíl nakažených v některém městě pro uzavření; 0 = bez prahu
    cure: bool                # hlavní běh: nasadit lék
    cure_step: int            # krok nasazení léku
    cure_infectious_steps: int  # doba nemoci po nasazení léku [kroky]
    vaccination_rate: float   # pravděpodobnost očkování náchylné osoby za krok po nasazení léku
    steps: int                # počet kroků
    seed: int                 # seed generátoru náhodných čísel
    snapshots: list[int]      # kroky, ve kterých se vykreslí mřížka
    statistics_runs: int      # počet běhů (seedů) pro statistiku


@dataclass(frozen=True)
class PlotConfig:
    """Vzhled a ukládání grafů."""

    figsize: list[float]
    font_size: float
    colors: dict[str, str]
    save: bool
    dpi: int


@dataclass(frozen=True)
class AppConfig:
    """Úplná konfigurace cvičení."""

    solver: SolverConfig
    reference: ReferenceConfig
    sir: SirConfig
    sirs: SirsConfig
    seasonal: SeasonalConfig
    seirs: SeirsConfig
    automaton: AutomatonConfig
    plotting: PlotConfig


def load_yaml(path: Path) -> dict[str, Any]:
    """Načte jeden soubor YAML jako slovník."""
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except FileNotFoundError as exc:
        raise ValueError(f"Soubor {Path(path).name} neexistuje.") from exc
    except IsADirectoryError as exc:
        raise ValueError(f"{Path(path).name} je adresář, ne soubor konfigurace.") from exc
    except PermissionError as exc:
        raise ValueError(f"Soubor {Path(path).name} nelze číst: chybí oprávnění.") from exc
    except OSError as exc:
        raise ValueError(f"Soubor {Path(path).name} nelze otevřít.") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Soubor {Path(path).name} není v kódování UTF-8.") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Soubor {Path(path).name} není platný YAML: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Soubor {Path(path).name} musí obsahovat sekce (slovník YAML).")
    return data


def merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Rekurzivně sloučí dva slovníky; hodnoty z ``override`` mají přednost."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = value
    return result


def _number(section: str, key: str, value: Any, kind: type) -> float | int:
    """Převede hodnotu na číslo daného typu; jinak vyvolá ValueError s českou hláškou."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Hodnota {section}.{key} musí být číslo, je {value!r}.")
    if not math.isfinite(value):
        raise ValueError(f"Hodnota {section}.{key} musí být konečné číslo, je {value!r}.")
    if kind is int and value != int(value):
        raise ValueError(f"Hodnota {section}.{key} musí být celé číslo, je {value!r}.")
    return kind(value)


def _convert(section: str, key: str, value: Any, annotation: str) -> Any:
    """Převede hodnotu z YAML podle typové anotace pole dataclassy."""
    if annotation == "float":
        return _number(section, key, value, float)
    if annotation == "int":
        return _number(section, key, value, int)
    if annotation == "str":
        if not isinstance(value, str):
            raise ValueError(f"Hodnota {section}.{key} musí být text, je {value!r}.")
        return value
    if annotation == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"Hodnota {section}.{key} musí být true nebo false, je {value!r}.")
        return value
    if annotation in ("list[float]", "list[int]"):
        kind = float if annotation == "list[float]" else int
        if not isinstance(value, list):
            raise ValueError(f"Hodnota {section}.{key} musí být seznam čísel, je {value!r}.")
        return [_number(section, key, v, kind) for v in value]
    if annotation == "dict[str, str]":
        if not isinstance(value, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()):
            raise ValueError(f"Hodnota {section}.{key} musí být slovník textů, je {value!r}.")
        return dict(value)
    raise TypeError(f"Nepodporovaný typ pole {annotation}.")  # chyba v kódu, ne v konfiguraci


def _build(cls: type, section: str, data: dict[str, Any]) -> Any:
    """Vytvoří dataclassu sekce; chybějící nebo neznámý klíč vyvolá ValueError."""
    raw = data.get(section)
    if not isinstance(raw, dict):
        raise ValueError(f"V konfiguraci chybí sekce {section}.")
    names = [f.name for f in fields(cls)]
    unknown = sorted(set(raw) - set(names))
    if unknown:
        raise ValueError(f"Neznámý klíč v sekci {section}: {', '.join(map(str, unknown))}.")
    missing = [n for n in names if n not in raw]
    if missing:
        raise ValueError(f"V sekci {section} chybí klíč: {', '.join(missing)}.")
    return cls(**{f.name: _convert(section, f.name, raw[f.name], f.type) for f in fields(cls)})


def _check_state(section: str, y0: list[float], size: int, names: str) -> None:
    """Ověří počáteční stav: počet složek, nezáporné hodnoty a aspoň jednoho nakaženého
    nebo náchylného."""
    if len(y0) != size:
        raise ValueError(f"Počáteční stav {section}.y0 musí mít {size} složky [{names}].")
    if min(y0) < 0:
        raise ValueError(f"Počáteční stav {section}.y0 nesmí obsahovat záporné počty osob.")
    if sum(y0) <= 0:
        raise ValueError(f"Počáteční stav {section}.y0 musí obsahovat aspoň jednu osobu.")


def _positive(section: str, **values: float) -> None:
    for key, value in values.items():
        if value <= 0:
            raise ValueError(f"Hodnota {section}.{key} musí být kladná.")


def _check_automaton(au: AutomatonConfig) -> None:
    """Ověří rozměry mřížky, polohu měst a pravděpodobnosti automatu."""
    if au.rows < 5 or au.cols < 5:
        raise ValueError("Mřížka automatu musí mít aspoň 5 × 5 buněk (automaton.rows, cols).")
    boxes = []
    for key in CITY_KEYS:
        box = getattr(au, key)
        if len(box) != 4:
            raise ValueError(f"Město automaton.{key} se zadává čtyřmi čísly [řádek od, řádek "
                             "do, sloupec od, sloupec do].")
        r0, r1, c0, c1 = box
        if not (0 <= r0 and r1 < au.rows and 0 <= c0 and c1 < au.cols and r1 - r0 >= 2
                and c1 - c0 >= 2):
            raise ValueError(f"Město automaton.{key} musí ležet uvnitř mřížky a mít aspoň "
                             "3 × 3 buňky.")
        boxes.append(box)
    if not (boxes[0][3] < boxes[1][2] and boxes[1][3] < boxes[2][2]):
        raise ValueError("Města automatu musí ležet zleva doprava v pořadí A, B, C "
                         "a nepřekrývat se (silnice A–B a B–C jsou vodorovné).")
    if au.road_width < 1:
        raise ValueError("Šířka silnice automaton.road_width musí být aspoň 1.")
    for left, right in ((boxes[0], boxes[1]), (boxes[1], boxes[2])):
        middle = (left[0] + left[1]) // 2
        top = middle - (au.road_width - 1) // 2
        if top < 0 or top + au.road_width > au.rows:
            raise ValueError("Silnice automatu (automaton.road_width) přesahuje mřížku.")
    if len(au.start_cell) != 2 or not (0 <= au.start_cell[0] < au.rows
                                       and 0 <= au.start_cell[1] < au.cols):
        raise ValueError("Buňka automaton.start_cell musí být [řádek, sloupec] uvnitř mřížky.")
    for key in ("density_city", "density_rural", "p_infect", "p_train", "close_threshold",
                "vaccination_rate"):
        if not 0 <= getattr(au, key) <= 1:
            raise ValueError(f"Hodnota automaton.{key} musí ležet v intervalu [0; 1].")
    if au.initial_infected < 1:
        raise ValueError("Počet nakažených automaton.initial_infected musí být aspoň 1.")
    if au.infectious_steps < 1 or au.cure_infectious_steps < 1:
        raise ValueError("Doby nemoci automaton.infectious_steps a cure_infectious_steps "
                         "musí být aspoň 1 krok.")
    if au.immunity_steps < 0:
        raise ValueError("Doba imunity automaton.immunity_steps nesmí být záporná "
                         "(0 = trvalá imunita).")
    if au.close_step < -1 or au.cure_step < 0:
        raise ValueError("Krok automaton.close_step musí být −1 nebo nezáporný, krok "
                         "automaton.cure_step nezáporný.")
    if au.steps < 1 or au.statistics_runs < 1:
        raise ValueError("Hodnoty automaton.steps a automaton.statistics_runs musí být "
                         "aspoň 1.")
    if au.seed < 0:
        raise ValueError("Seed automaton.seed nesmí být záporný.")
    if any(not 0 <= k <= au.steps for k in au.snapshots) or not au.snapshots:
        raise ValueError("Kroky snímků automaton.snapshots musí ležet mezi 0 a "
                         "automaton.steps (aspoň jeden).")


def validate(cfg: AppConfig) -> None:
    """Ověří, že hodnoty dávají smysl; jinak vyvolá ValueError s českou hláškou."""
    if cfg.solver.method not in SOLVER_METHODS:
        raise ValueError(f"Metoda solver.method musí být jedna z {', '.join(SOLVER_METHODS)}.")
    if cfg.solver.h <= 0:
        raise ValueError("Krok solver.h musí být kladný.")
    ref = cfg.reference
    if ref.method not in REFERENCE_METHODS:
        raise ValueError("Metoda reference.method musí být jedna z "
                         f"{', '.join(REFERENCE_METHODS)}.")
    if ref.rtol <= 0 or ref.atol <= 0:
        raise ValueError("Tolerance reference.rtol a reference.atol musí být kladné.")
    if ref.max_step < 0:
        raise ValueError("Největší krok reference.max_step nesmí být záporný (0 = bez omezení).")
    sir, sirs, seas, seirs = cfg.sir, cfg.sirs, cfg.seasonal, cfg.seirs
    _positive("sir", r=sir.r, a=sir.a, t_end=sir.t_end)
    _check_state("sir", sir.y0, 3, "S(0), I(0), R(0)")
    if any(s <= 0 for s in sir.phase_s0):
        raise ValueError("Hodnoty sir.phase_s0 musí být kladné.")
    _positive("sirs", r=sirs.r, a=sirs.a, immunity_days=sirs.immunity_days, t_end=sirs.t_end)
    _check_state("sirs", sirs.y0, 3, "S(0), I(0), R(0)")
    _positive("seasonal", period=seas.period, a=seas.a, immunity_days=seas.immunity_days,
              t_end=seas.t_end)
    if seas.amplitude < 0:
        raise ValueError("Amplituda seasonal.amplitude nesmí být záporná.")
    _check_state("seasonal", seas.y0, 3, "S(0), I(0), R(0)")
    if seas.extinction_threshold < 0 or seas.extinction_start < 0:
        raise ValueError("Hodnoty seasonal.extinction_threshold a seasonal.extinction_start "
                         "nesmí být záporné (práh 0 = bez prahu vymření).")
    if seas.import_day != -1 and not 0 <= seas.import_day < seas.period:
        raise ValueError("Den zavlečení seasonal.import_day musí být −1 (bez zavlečení) nebo "
                         "ležet v intervalu [0; seasonal.period).")
    if seas.import_count <= 0:
        raise ValueError("Počet zavlečených seasonal.import_count musí být kladný.")
    _positive("seirs", r=seirs.r, incubation_days=seirs.incubation_days,
              infectious_days=seirs.infectious_days, immunity_days=seirs.immunity_days,
              t_end=seirs.t_end)
    _check_state("seirs", seirs.y0, 4, "S(0), E(0), I(0), R(0)")
    _check_automaton(cfg.automaton)
    if len(cfg.plotting.figsize) != 2 or min(cfg.plotting.figsize) <= 0:
        raise ValueError("Velikost grafu plotting.figsize musí být dvě kladná čísla.")
    if cfg.plotting.font_size <= 0 or cfg.plotting.dpi <= 0:
        raise ValueError("Hodnoty plotting.font_size a plotting.dpi musí být kladné.")


def config_warnings(cfg: AppConfig) -> list[str]:
    """Vrátí upozornění na hodnoty, se kterými výpočet funguje, ale odchylují se od zadání.

    Bez nakažených na začátku (I(0) = 0, u modelu SEIRS i E(0) = 0) se nákaza nešíří
    a model zůstane v počátečním stavu. Sezónní přenos s nulovou amplitudou je konstantní
    (model SIRS s r = bias).
    """
    messages = []
    no_infection = [f"{name}.y0" for name in ("sir", "sirs", "seasonal")
                    if getattr(cfg, name).y0[1] == 0]
    if cfg.seirs.y0[1] == 0 and cfg.seirs.y0[2] == 0:
        no_infection.append("seirs.y0")
    if no_infection:
        messages.append("Upozornění: na začátku není nikdo nakažený, nákaza se nešíří: "
                        f"{', '.join(no_infection)}.")
    if cfg.seasonal.amplitude == 0:
        messages.append("Upozornění: nulová amplituda seasonal.amplitude, přenos není "
                        "sezónní (model SIRS s r = seasonal.bias).")
    return messages


SECTIONS = {
    "solver": SolverConfig,
    "reference": ReferenceConfig,
    "sir": SirConfig,
    "sirs": SirsConfig,
    "seasonal": SeasonalConfig,
    "seirs": SeirsConfig,
    "automaton": AutomatonConfig,
    "plotting": PlotConfig,
}


def load_config(*paths: Path) -> AppConfig:
    """Načte a sloučí soubory YAML (později načtený přepisuje dřívější) a ověří hodnoty.

    Vyvolá ``ValueError``, nejde-li soubor otevřít, při neplatném YAML, chybějícím
    nebo neznámém klíči a hodnotě, se kterou výpočet nefunguje. Hodnoty, se kterými výpočet
    funguje, ale odchylují se od zadání, hlásí ``config_warnings``.
    """
    data: dict[str, Any] = {}
    for path in paths:
        data = merge_dicts(data, load_yaml(path))
    unknown = sorted(set(data) - set(SECTIONS))
    if unknown:
        raise ValueError(f"Neznámá sekce konfigurace: {', '.join(map(str, unknown))}.")
    cfg = AppConfig(**{name: _build(cls, name, data) for name, cls in SECTIONS.items()})
    validate(cfg)
    return cfg
