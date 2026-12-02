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
# Veličiny, které mění skript mbe_cv03_dravec_korist_parametry_2026.m (proměnná velicina).
SWEEP_PARAMETERS = ("r", "s", "a", "b", "P0", "Q0")
# Varianty přírůstku trávy v trojdruhovém modelu (prezentace, s. 12).
VARIANTS = ("a", "b")


@dataclass(frozen=True)
class ModelConfig:
    """Parametry modelu dravec–kořist (Lotka–Volterra) a počáteční podmínky."""

    P0: float       # počáteční populace kořisti P(0) [–]
    Q0: float       # počáteční populace dravce Q(0) [–]
    r: float        # rychlost růstu kořisti [roky^-1]
    a: float        # pravděpodobnost ulovení [roky^-1]
    b: float        # účinnost přeměny úlovku na nové dravce [–]
    s: float        # koeficient úbytku dravce [roky^-1]


@dataclass(frozen=True)
class TimeConfig:
    """Časový interval simulace modelu dravec–kořist (začíná v čase 0)."""

    t_end: float    # konec simulace [roky]


@dataclass(frozen=True)
class SolverConfig:
    """Vlastní integrátor s pevným krokem (continuity gate)."""

    methods: list[str]  # srovnávané metody: euler | rk2 | rk4
    h: float            # krok [roky]


@dataclass(frozen=True)
class ReferenceConfig:
    """Referenční řešení funkcí solve_ivp (obdoba ode45)."""

    method: str
    rtol: float
    atol: float
    max_step: float  # největší krok řešiče [roky]; 0 = bez omezení (jako ode45)


@dataclass(frozen=True)
class SweepConfig:
    """Simulace pro různé hodnoty jedné veličiny (mbe_cv03_dravec_korist_parametry_2026.m)."""

    parameter: str  # měněná veličina: r | s | a | b | P0 | Q0
    start: float    # první hodnota
    stop: float     # poslední hodnota
    count: int      # počet hodnot (rovnoměrně od start do stop, jako linspace)
    method: str     # metoda vlastního integrátoru: euler | rk2 | rk4
    h: float        # krok [roky]


@dataclass(frozen=True)
class ThreeSpeciesConfig:
    """Trojdruhový model tráva–ovce–vlk: společné parametry, simulace a řešič."""

    variants: list[str]  # simulované varianty přírůstku trávy: a | b
    a: float        # pravděpodobnost ulovení ovce vlkem [roky^-1]
    b: float        # účinnost přeměny úlovku na nové vlky [–]
    d: float        # rychlost spásání trávy ovcemi [roky^-1]
    e: float        # účinnost přeměny spasené trávy na nové ovce [–]
    s: float        # koeficient úbytku vlků [roky^-1]
    P0: float       # počáteční populace ovcí P(0) [–]
    Q0: float       # počáteční populace vlků Q(0) [–]
    t_end: float    # konec simulace [roky]
    method: str     # metoda vlastního integrátoru: euler | rk2 | rk4
    h: float        # krok [roky]


@dataclass(frozen=True)
class VariantAConfig:
    """Varianta a): absolutní přírůstek trávy R."""

    R: float        # přírůstek trávy [roky^-1]
    T0: float       # počáteční množství trávy T(0) [–]


@dataclass(frozen=True)
class VariantBConfig:
    """Varianta b): přírůstek trávy s kapacitou prostředí c·(1 − T/K)."""

    c: float        # přírůstek trávy [roky^-1]
    K: float        # kapacita prostředí pro trávu [–]
    T0: float       # počáteční množství trávy T(0) [–]


@dataclass(frozen=True)
class AutomatonConfig:
    """Populační celulární automat ovce–vlk (mbe_cv03_populacni_automat.m)."""

    size: int           # velikost prostoru N (N × N políček)
    sheep: int          # počáteční počet ovcí (náhodně na prázdná políčka)
    wolves_side: int    # strana čtverce vlků uprostřed prostoru
    p1: float           # pravděpodobnost rozmnožení vlka po ulovení ovce
    p2: float           # pravděpodobnost úhynu vlka bez ovce v okolí
    p3: float           # pravděpodobnost rozmnožení ovce na prázdné políčko
    iterations: int     # počet iterací
    seed: int           # počáteční stav generátoru náhodných čísel


@dataclass(frozen=True)
class OutputConfig:
    """Výpisy do terminálu."""

    table_rows: int         # počet řádků tabulky srovnání metod
    automaton_every: int    # výpis počtu ovcí a vlků každých N iterací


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

    model: ModelConfig
    time: TimeConfig
    solver: SolverConfig
    reference: ReferenceConfig
    sweep: SweepConfig
    three_species: ThreeSpeciesConfig
    variant_a: VariantAConfig
    variant_b: VariantBConfig
    automaton: AutomatonConfig
    output: OutputConfig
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
    if annotation == "list[float]":
        if not isinstance(value, list):
            raise ValueError(f"Hodnota {section}.{key} musí být seznam čísel, je {value!r}.")
        return [_number(section, key, v, float) for v in value]
    if annotation == "list[str]":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"Hodnota {section}.{key} musí být seznam textů, je {value!r}.")
        return list(value)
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


def _check_methods(name: str, methods: list[str], allowed: tuple[str, ...]) -> None:
    """Ověří neprázdný seznam bez opakování, jen s povolenými hodnotami."""
    if not methods or any(m not in allowed for m in methods):
        raise ValueError(f"Seznam {name} musí obsahovat aspoň jednu z hodnot "
                         f"{', '.join(allowed)}.")
    if len(set(methods)) != len(methods):
        raise ValueError(f"Seznam {name} obsahuje některou hodnotu vícekrát.")


def validate(cfg: AppConfig) -> None:
    """Ověří, že hodnoty dávají smysl; jinak vyvolá ValueError s českou hláškou."""
    m = cfg.model
    if m.P0 < 0 or m.Q0 < 0:
        raise ValueError("Počáteční populace model.P0 a model.Q0 nesmí být záporné.")
    if cfg.time.t_end <= 0:
        raise ValueError("Konec simulace time.t_end musí být kladný.")
    if cfg.solver.h <= 0:
        raise ValueError("Krok solver.h musí být kladný.")
    _check_methods("solver.methods", cfg.solver.methods, SOLVER_METHODS)
    ref = cfg.reference
    if ref.method not in REFERENCE_METHODS:
        raise ValueError("Metoda reference.method musí být jedna z "
                         f"{', '.join(REFERENCE_METHODS)}.")
    if ref.rtol <= 0 or ref.atol <= 0:
        raise ValueError("Tolerance reference.rtol a reference.atol musí být kladné.")
    if ref.max_step < 0:
        raise ValueError("Největší krok reference.max_step nesmí být záporný (0 = bez omezení).")

    sw = cfg.sweep
    if sw.parameter not in SWEEP_PARAMETERS:
        raise ValueError("Veličina sweep.parameter musí být jedna z "
                         f"{', '.join(SWEEP_PARAMETERS)}.")
    if sw.count < 1:
        raise ValueError("Počet hodnot sweep.count musí být aspoň 1.")
    if sw.parameter in ("P0", "Q0") and min(sw.start, sw.stop) < 0:
        raise ValueError("Počáteční populace v sweep.start a sweep.stop nesmí být záporné.")
    if sw.method not in SOLVER_METHODS:
        raise ValueError(f"Metoda sweep.method musí být jedna z {', '.join(SOLVER_METHODS)}.")
    if sw.h <= 0:
        raise ValueError("Krok sweep.h musí být kladný.")

    ts = cfg.three_species
    _check_methods("three_species.variants", ts.variants, VARIANTS)
    if min(ts.P0, ts.Q0, cfg.variant_a.T0, cfg.variant_b.T0) < 0:
        raise ValueError("Počáteční hodnoty three_species.P0, three_species.Q0, variant_a.T0 "
                         "a variant_b.T0 nesmí být záporné.")
    if cfg.variant_b.K <= 0:
        raise ValueError("Kapacita prostředí variant_b.K musí být kladná.")
    if ts.t_end <= 0:
        raise ValueError("Konec simulace three_species.t_end musí být kladný.")
    if ts.method not in SOLVER_METHODS:
        raise ValueError("Metoda three_species.method musí být jedna z "
                         f"{', '.join(SOLVER_METHODS)}.")
    if ts.h <= 0:
        raise ValueError("Krok three_species.h musí být kladný.")

    au = cfg.automaton
    if au.size < 2:
        raise ValueError("Velikost prostoru automaton.size musí být aspoň 2.")
    if not 0 <= au.wolves_side <= au.size:
        raise ValueError("Strana čtverce vlků automaton.wolves_side musí být od 0 "
                         "do automaton.size.")
    if not 0 <= au.sheep <= au.size ** 2 - au.wolves_side ** 2:
        raise ValueError("Počet ovcí automaton.sheep musí být od 0 do počtu volných políček "
                         "(size² − wolves_side²).")
    if any(not 0 <= p <= 1 for p in (au.p1, au.p2, au.p3)):
        raise ValueError("Pravděpodobnosti automaton.p1, p2 a p3 musí být od 0 do 1.")
    if au.iterations < 1:
        raise ValueError("Počet iterací automaton.iterations musí být aspoň 1.")
    if au.seed < 0:
        raise ValueError("Stav generátoru automaton.seed nesmí být záporný.")

    out = cfg.output
    if out.table_rows < 0:
        raise ValueError("Počet řádků output.table_rows nesmí být záporný.")
    if out.automaton_every < 1:
        raise ValueError("Interval výpisu output.automaton_every musí být aspoň 1.")
    if len(cfg.plotting.figsize) != 2 or min(cfg.plotting.figsize) <= 0:
        raise ValueError("Velikost grafu plotting.figsize musí být dvě kladná čísla.")
    if cfg.plotting.font_size <= 0 or cfg.plotting.dpi <= 0:
        raise ValueError("Hodnoty plotting.font_size a plotting.dpi musí být kladné.")


def config_warnings(cfg: AppConfig) -> list[str]:
    """Vrátí upozornění na hodnoty, se kterými výpočet funguje, ale odchylují se od zadání.

    Prezentace (s. 8) uvažuje všechny parametry modelu dravec–kořist kladné. Nulový nebo
    záporný parametr výpočet nezastaví, model ale pak nepopisuje lov a množení, jak je
    zadání předpokládá. Totéž platí pro parametry trojdruhového modelu.
    """
    messages = []
    m = cfg.model
    bad = [name for name in ("r", "a", "b", "s") if getattr(m, name) <= 0]
    if bad:
        messages.append("Upozornění: parametry modelu dravec–kořist mají být kladné "
                        f"(prezentace, s. 8); nekladné: {', '.join('model.' + n for n in bad)}.")
    sw = cfg.sweep
    if sw.parameter in ("r", "s", "a", "b") and min(sw.start, sw.stop) <= 0:
        messages.append("Upozornění: hodnoty měněného parametru sweep.start a sweep.stop mají "
                        "být kladné (prezentace, s. 8).")
    ts = cfg.three_species
    bad = [f"three_species.{n}" for n in ("a", "b", "d", "e", "s") if getattr(ts, n) <= 0]
    bad += [f"variant_a.{n}" for n in ("R",) if getattr(cfg.variant_a, n) <= 0]
    bad += [f"variant_b.{n}" for n in ("c",) if getattr(cfg.variant_b, n) <= 0]
    if bad:
        messages.append("Upozornění: parametry trojdruhového modelu mají být kladné; "
                        f"nekladné: {', '.join(bad)}.")
    return messages


SECTIONS = {
    "model": ModelConfig,
    "time": TimeConfig,
    "solver": SolverConfig,
    "reference": ReferenceConfig,
    "sweep": SweepConfig,
    "three_species": ThreeSpeciesConfig,
    "variant_a": VariantAConfig,
    "variant_b": VariantBConfig,
    "automaton": AutomatonConfig,
    "output": OutputConfig,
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
