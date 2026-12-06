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
class TimeConfig:
    """Časový interval simulace modelů (začíná v čase 0)."""

    t_end: float    # konec simulace [s]


@dataclass(frozen=True)
class SolverConfig:
    """Vlastní integrátor s pevným krokem (continuity gate)."""

    method: str     # euler | rk2 | rk4
    h: float        # krok [s]


@dataclass(frozen=True)
class ReferenceConfig:
    """Referenční řešení funkcí solve_ivp (obdoba ode45 a řešiče modelu v Simulinku)."""

    method: str
    rtol: float
    atol: float
    max_step: float  # největší krok řešiče [s]; 0 = bez omezení (jako ode45)


@dataclass(frozen=True)
class Wk2Config:
    """Dvouprvkový model Windkessel (2WK): parametry, průtok Q(t) a počáteční podmínka."""

    R: float            # periferní (průtočný) odpor [mmHg·min/l]
    C: float            # poddajnost [l/mmHg]
    q_max: float        # amplituda průtoku Qm [l/min]
    heart_rate: float   # tepová frekvence TF [min^-1]
    P0: float           # počáteční tlak P(0) [mmHg]


@dataclass(frozen=True)
class Wk3Config:
    """Tříprvkový model Windkessel (3WK)."""

    R: float            # periferní odpor [mmHg·min/l]
    C: float            # poddajnost [l/mmHg]
    R1: float           # odpor R1 před paralelní kombinací R a C [mmHg·min/l]
    q_max: float        # amplituda průtoku Qm [l/min]
    heart_rate: float   # tepová frekvence TF [min^-1]
    P0: float           # počáteční tlak na kondenzátoru P2(0) [mmHg]


@dataclass(frozen=True)
class Wk4Config:
    """Čtyřprvkový model Windkessel (4WK, inertance L paralelně s odporem R1)."""

    R: float            # periferní odpor [mmHg·min/l]
    C: float            # poddajnost [l/mmHg]
    R1: float           # odpor R1 [mmHg·min/l]
    L: float            # inertance [mmHg·min²/l]
    q_max: float        # amplituda průtoku Qm [l/min]
    heart_rate: float   # tepová frekvence TF [min^-1]
    P0: float           # počáteční tlak na kondenzátoru P2(0) [mmHg]
    QL0: float          # počáteční průtok inertancí QL(0) [l/min]


@dataclass(frozen=True)
class VolumesConfig:
    """Tepový a minutový objem (integrace průtoku)."""

    t_end: float    # délka integrace průtoku pro minutový objem [s]


@dataclass(frozen=True)
class VasodilationConfig:
    """Vazodilatace a odpověď regulačních mechanismů (2WK, zadání d)."""

    R: float                    # snížený periferní odpor [mmHg·min/l]
    heart_rate: float           # zvýšená tepová frekvence TF' [min^-1]; amplitudu Qm' pro
                                # stejný tepový objem dopočte regulated_amplitude (D74)


@dataclass(frozen=True)
class BackflowConfig:
    """Zpětný tok při uzavírání aortální chlopně, 3WK a 4WK (rozšiřující úkol 7, D72)."""

    q_back: float       # amplituda zpětného toku Qb [l/min]; 0 = bez zpětného toku
    duration: float     # trvání zpětného toku d [s]


@dataclass(frozen=True)
class CellularConfig:
    """Dvoubuněčný (celulární) model, rozšiřující úkol 8 (D75); ostatní parametry se
    odvozují ze čtyřprvkového modelu (sekce wk4)."""

    c1_fraction: float  # podíl poddajnosti buňky 1 (aorta) na celkové poddajnosti C [-]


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

    time: TimeConfig
    solver: SolverConfig
    reference: ReferenceConfig
    wk2: Wk2Config
    wk3: Wk3Config
    wk4: Wk4Config
    volumes: VolumesConfig
    vasodilation: VasodilationConfig
    backflow: BackflowConfig
    cellular: CellularConfig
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


def _check_model(name: str, model: Wk2Config | Wk3Config | Wk4Config) -> None:
    """Ověří parametry modelu Windkessel, se kterými výpočet nefunguje."""
    if model.R <= 0 or model.C <= 0:
        raise ValueError(f"Odpor {name}.R a poddajnost {name}.C musí být kladné.")
    if model.heart_rate <= 0:
        raise ValueError(f"Tepová frekvence {name}.heart_rate musí být kladná.")
    if model.q_max < 0:
        raise ValueError(f"Amplituda průtoku {name}.q_max nesmí být záporná.")
    if getattr(model, "R1", 0.0) < 0:
        raise ValueError(f"Odpor {name}.R1 nesmí být záporný.")
    if getattr(model, "L", 1.0) <= 0:
        raise ValueError(f"Inertance {name}.L musí být kladná.")


def validate(cfg: AppConfig) -> None:
    """Ověří, že hodnoty dávají smysl; jinak vyvolá ValueError s českou hláškou."""
    if cfg.time.t_end <= 0:
        raise ValueError("Konec simulace time.t_end musí být kladný.")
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
    for name in ("wk2", "wk3", "wk4"):
        _check_model(name, getattr(cfg, name))
    if cfg.volumes.t_end <= 0:
        raise ValueError("Délka integrace volumes.t_end musí být kladná.")
    vd = cfg.vasodilation
    if vd.R <= 0:
        raise ValueError("Odpor vasodilation.R musí být kladný.")
    if vd.heart_rate <= 0:
        raise ValueError("Tepová frekvence vasodilation.heart_rate musí být kladná.")
    bf = cfg.backflow
    if bf.q_back < 0:
        raise ValueError("Amplituda zpětného toku backflow.q_back nesmí být záporná "
                         "(zadává se velikost, průtok je záporný).")
    if not 0 < cfg.cellular.c1_fraction < 1:
        raise ValueError("Podíl poddajnosti cellular.c1_fraction musí ležet mezi 0 a 1 "
                         "(obě buňky mají kladnou poddajnost).")
    if cfg.wk4.R <= cfg.wk4.R1:
        raise ValueError("Dvoubuněčný model má periferní odpor Rp = wk4.R − wk4.R1; odpor "
                         "wk4.R musí být větší než wk4.R1.")
    half = min(30.0 / cfg.wk3.heart_rate, 30.0 / cfg.wk4.heart_rate)  # T/2 [s]
    if not 0 < bf.duration < half:
        raise ValueError("Trvání zpětného toku backflow.duration musí být kladné a kratší "
                         f"než diastola (polovina periody, {half:.4g} s).")
    if len(cfg.plotting.figsize) != 2 or min(cfg.plotting.figsize) <= 0:
        raise ValueError("Velikost grafu plotting.figsize musí být dvě kladná čísla.")
    if cfg.plotting.font_size <= 0 or cfg.plotting.dpi <= 0:
        raise ValueError("Hodnoty plotting.font_size a plotting.dpi musí být kladné.")


def config_warnings(cfg: AppConfig) -> list[str]:
    """Vrátí upozornění na hodnoty, se kterými výpočet funguje, ale odchylují se od zadání.

    Nulová amplituda průtoku nebo záporný počáteční tlak výpočet nezastaví, model ale pak
    nepopisuje srdeční cyklus. Vazodilatace je pokles periferního odporu (zadání d), odpor
    ``vasodilation.R`` má proto být menší než ``wk2.R``. Nulový odpor R1 změní tříprvkový
    model na dvouprvkový.
    """
    messages = []
    zero_flow = [f"{n}.q_max" for n in ("wk2", "wk3", "wk4") if getattr(cfg, n).q_max == 0]
    if zero_flow:
        messages.append("Upozornění: nulová amplituda průtoku, srdce nepracuje: "
                        f"{', '.join(zero_flow)}.")
    negative = [f"{n}.P0" for n in ("wk2", "wk3", "wk4") if getattr(cfg, n).P0 < 0]
    if negative:
        messages.append("Upozornění: záporný počáteční tlak (zadání uvažuje nulový): "
                        f"{', '.join(negative)}.")
    if cfg.vasodilation.R >= cfg.wk2.R:
        messages.append("Upozornění: vazodilatace znamená snížení periferního odporu; "
                        f"vasodilation.R = {cfg.vasodilation.R:g} není menší než "
                        f"wk2.R = {cfg.wk2.R:g}.")
    no_r1 = [f"{n}.R1" for n in ("wk3", "wk4") if getattr(cfg, n).R1 == 0]
    if no_r1:
        messages.append("Upozornění: nulový odpor R1, tlak P je pak stejný jako P2: "
                        f"{', '.join(no_r1)}.")
    return messages


SECTIONS = {
    "time": TimeConfig,
    "solver": SolverConfig,
    "reference": ReferenceConfig,
    "wk2": Wk2Config,
    "wk3": Wk3Config,
    "wk4": Wk4Config,
    "volumes": VolumesConfig,
    "vasodilation": VasodilationConfig,
    "backflow": BackflowConfig,
    "cellular": CellularConfig,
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
