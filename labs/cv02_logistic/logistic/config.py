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


@dataclass(frozen=True)
class ModelConfig:
    """Parametry logistického modelu a počáteční podmínka."""

    P0: float       # počáteční populace P(0) [–]
    r: float        # rychlostní konstanta růstu [roky^-1]
    K: float        # kapacita prostředí [–]


@dataclass(frozen=True)
class CapacityConfig:
    """Proměnná kapacita K(t) = amplitude·sin(2π·frequency·t) + bias (zadání g)."""

    amplitude: float  # amplituda [–]
    frequency: float  # frekvence [roky^-1]
    bias: float       # střední hodnota [–]


@dataclass(frozen=True)
class TimeConfig:
    """Časový interval simulace (začíná v čase 0)."""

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
class AnalyticalConfig:
    """Vykreslení analytického řešení."""

    h_plot: float   # krok jemné mřížky pro vykreslení [roky]


@dataclass(frozen=True)
class OutputConfig:
    """Výpisy do terminálu."""

    table_rows: int  # počet řádků tabulky srovnání metod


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
    capacity: CapacityConfig
    time: TimeConfig
    solver: SolverConfig
    reference: ReferenceConfig
    analytical: AnalyticalConfig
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
    if kind is int and value != int(value):
        raise ValueError(f"Hodnota {section}.{key} musí být celé číslo, je {value!r}.")
    if not math.isfinite(value):
        raise ValueError(f"Hodnota {section}.{key} musí být konečné číslo, je {value!r}.")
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


def validate(cfg: AppConfig) -> None:
    """Ověří, že hodnoty dávají smysl; jinak vyvolá ValueError s českou hláškou."""
    m, c = cfg.model, cfg.capacity
    if m.P0 <= 0:
        # P0 = 0 je rovnovážný stav; analytické řešení K/((K/P0 − 1)·e^(−rt) + 1) pro něj
        # není definováno, záporná populace nemá smysl.
        raise ValueError("Počáteční populace model.P0 musí být kladná.")
    if m.K <= 0:
        raise ValueError("Kapacita prostředí model.K musí být kladná.")
    if c.bias - abs(c.amplitude) <= 0:
        raise ValueError("Proměnná kapacita K(t) musí být stále kladná: platí-li "
                         "capacity.bias ≤ |capacity.amplitude|, klesne K(t) na nulu nebo pod ni.")
    if cfg.time.t_end <= 0:
        raise ValueError("Konec simulace time.t_end musí být kladný.")
    if cfg.solver.h <= 0:
        raise ValueError("Krok solver.h musí být kladný.")
    methods = cfg.solver.methods
    if not methods or any(name not in SOLVER_METHODS for name in methods):
        raise ValueError("Seznam solver.methods musí obsahovat aspoň jednu z metod "
                         f"{', '.join(SOLVER_METHODS)}.")
    if len(set(methods)) != len(methods):
        raise ValueError("Seznam solver.methods obsahuje některou metodu vícekrát.")
    if cfg.reference.method not in REFERENCE_METHODS:
        raise ValueError("Metoda reference.method musí být jedna z "
                         f"{', '.join(REFERENCE_METHODS)}.")
    if cfg.reference.rtol <= 0 or cfg.reference.atol <= 0:
        raise ValueError("Tolerance reference.rtol a reference.atol musí být kladné.")
    if cfg.reference.max_step < 0:
        raise ValueError("Největší krok reference.max_step nesmí být záporný (0 = bez omezení).")
    if cfg.analytical.h_plot <= 0:
        raise ValueError("Krok analytical.h_plot musí být kladný.")
    if cfg.output.table_rows < 0:
        raise ValueError("Počet řádků output.table_rows nesmí být záporný.")
    if len(cfg.plotting.figsize) != 2 or min(cfg.plotting.figsize) <= 0:
        raise ValueError("Velikost grafu plotting.figsize musí být dvě kladná čísla.")
    if cfg.plotting.font_size <= 0 or cfg.plotting.dpi <= 0:
        raise ValueError("Hodnoty plotting.font_size a plotting.dpi musí být kladné.")


def config_warnings(cfg: AppConfig) -> list[str]:
    """Vrátí upozornění na hodnoty, se kterými výpočet funguje, ale odchylují se od zadání.

    Ve cvičení 2 taková hodnota není: záporné i nulové r, P(0) nad kapacitou i jiná kapacita
    než K = 1 jsou varianty, které zadání a model v Simulinku samy zkoumají. Funkce je zde
    kvůli jednotnému rozhraní cvičení (``main.py``) a vrací prázdný seznam.
    """
    del cfg  # nepoužito, viz docstring
    return []


SECTIONS = {
    "model": ModelConfig,
    "capacity": CapacityConfig,
    "time": TimeConfig,
    "solver": SolverConfig,
    "reference": ReferenceConfig,
    "analytical": AnalyticalConfig,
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
