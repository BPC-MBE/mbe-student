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
class SolverConfig:
    """Vlastní integrátor s pevným krokem (continuity gate)."""

    method: str     # euler | rk2 | rk4
    h: float        # krok [h]
    split: bool     # integrace po úsecích mezi hranami dávkování (začátek a konec infúze)


@dataclass(frozen=True)
class ReferenceConfig:
    """Referenční řešení funkcí solve_ivp (obdoba ode45 a řešiče modelu v Simulinku)."""

    method: str
    rtol: float
    atol: float
    max_step: float  # největší krok řešiče [h]; 0 = bez omezení (jako ode45)
    split: bool      # integrace po úsecích mezi hranami dávkování


@dataclass(frozen=True)
class BasicConfig:
    """Normovaný jednokompartmentový model: nitrožilní injekce (bolus) a infúze."""

    ke: float       # rychlostní konstanta eliminace k_e [h^-1]
    c0: float       # počáteční koncentrace po nitrožilní injekci c(0) [mg/l]
    rate: float     # rychlost infúze vztažená na distribuční objem k0/Vd [mg/(l·h)]
    t_end: float    # konec simulace [h]


@dataclass(frozen=True)
class InfusionConfig:
    """Opakovaná infúze (pravidelné dávkování) v jednokompartmentovém modelu.

    Eliminace se zadává buď clearance (``clearance``, převod na k_e je úkol 3), nebo přímo
    rychlostní konstantou ``ke``; druhá hodnota je null.
    """

    name: str               # název léčiva nebo varianty do výpisů a grafů
    weight: float           # hmotnost pacienta [kg]
    volume_per_kg: float    # distribuční objem na kilogram [l/kg]
    clearance: float | None  # clearance [ml/min], nebo null
    ke: float | None        # rychlostní konstanta eliminace [h^-1], nebo null
    dose: float             # jednotlivá dávka [mg]
    infusion_time: float    # doba infúze t_inf [h]
    interval: float         # dávkovací interval τ [h]
    t_end: float            # konec simulace [h]


@dataclass(frozen=True)
class RenalConfig:
    """Výpadek funkce ledvin: snížená clearance a úprava dávkování (SPC Meronem)."""

    enabled: bool                # false = fáze se přeskočí
    auc_factors: list[float]     # kolikrát vzroste AUC (clearance klesne stejně)
    dose_fractions: list[float]  # upravená dávka jako podíl jednotkové dávky
    intervals: list[float]       # upravený dávkovací interval [h]
    t_end: float                 # konec simulace [h]


@dataclass(frozen=True)
class LoadingConfig:
    """Úvodní (nasycovací) dávka a udržovací infúze (teofylin i.v.)."""

    enabled: bool           # false = fáze se přeskočí
    name: str               # název léčiva do výpisů a grafů
    volume_per_kg: float    # distribuční objem [l/kg]
    half_life: float        # biologický poločas eliminace [h]
    salt_factor: float      # podíl účinné látky v podané soli [-]
    loading_dose: float     # úvodní dávka (sůl) [mg/kg], nitrožilní injekce v čase 0
    rates: list[float]      # rychlosti udržovací infúze (sůl) [mg/(kg·h)]
    rate_times: list[float]  # časy začátku jednotlivých rychlostí [h], první 0
    t_end: float            # konec simulace [h]
    target_low: float       # dolní mez terapeutického rozmezí [mg/l]
    target_high: float      # horní mez terapeutického rozmezí [mg/l]


@dataclass(frozen=True)
class IntramuscularConfig:
    """Dvoukompartmentový model sval → plazma (nitrosvalová injekce) a tabulka zadání."""

    name: str                   # název léčiva do výpisů a grafů
    dose: float                 # dávka [unit]
    unit: str                   # jednotka dávky (koncentrace je v unit/ml)
    weight: float               # hmotnost pacienta [kg] (jen pro výpis objemu na kg)
    volume: float               # distribuční objem V [l]
    k12: float                  # rychlostní konstanta přestupu sval → plazma [h^-1]
    ke: float                   # rychlostní konstanta eliminace z plazmy [h^-1]
    t_end: float                # konec simulace [h]
    table_t: list[float]        # časy tabulky [h]
    table_low: list[float]      # dolní meze koncentrace v plazmě [unit/ml]
    table_high: list[float]     # horní meze koncentrace v plazmě [unit/ml]
    peak_time_range: list[float]  # rozmezí času maxima [h]: [od, do], nebo []
    half_life_range: list[float]  # rozmezí poločasu eliminace [h]: [od, do], nebo []


@dataclass(frozen=True)
class FitConfig:
    """Odhad parametrů Batemanovy funkce z tabulky (rozšiřující úkol)."""

    initial: list[float]    # počáteční odhad [c0 [unit/ml], k12 [h^-1], ke [h^-1]]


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
    basic: BasicConfig
    infusion: InfusionConfig
    renal: RenalConfig
    loading: LoadingConfig
    intramuscular: IntramuscularConfig
    fit: FitConfig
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
    if annotation == "float | None":
        return None if value is None else _number(section, key, value, float)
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


def _positive(**values: float) -> None:
    """Ověří, že zadané hodnoty jsou kladné; klíč je název hodnoty v konfiguraci."""
    for name, value in values.items():
        if not value > 0:
            raise ValueError(f"Hodnota {name.replace('__', '.')} musí být kladná, "
                             f"je {value:g}.")


def _range(name: str, values: list[float]) -> None:
    """Ověří rozmezí [od, do] (prázdný seznam = bez kontroly)."""
    if values and (len(values) != 2 or not 0 < values[0] <= values[1]):
        raise ValueError(f"Rozmezí {name} musí být prázdné, nebo dvě kladná čísla [od, do] "
                         "s od ≤ do.")


def validate(cfg: AppConfig) -> None:
    """Ověří, že hodnoty dávají smysl; jinak vyvolá ValueError s českou hláškou."""
    if cfg.solver.method not in SOLVER_METHODS:
        raise ValueError(f"Metoda solver.method musí být jedna z {', '.join(SOLVER_METHODS)}.")
    _positive(solver__h=cfg.solver.h)
    ref = cfg.reference
    if ref.method not in REFERENCE_METHODS:
        raise ValueError("Metoda reference.method musí být jedna z "
                         f"{', '.join(REFERENCE_METHODS)}.")
    if ref.rtol <= 0 or ref.atol <= 0:
        raise ValueError("Tolerance reference.rtol a reference.atol musí být kladné.")
    if ref.max_step < 0:
        raise ValueError("Největší krok reference.max_step nesmí být záporný (0 = bez omezení).")
    b = cfg.basic
    _positive(basic__ke=b.ke, basic__t_end=b.t_end)
    if b.c0 < 0 or b.rate < 0:
        raise ValueError("Hodnoty basic.c0 a basic.rate nesmějí být záporné.")
    inf = cfg.infusion
    if (inf.clearance is None) == (inf.ke is None):
        raise ValueError("V sekci infusion zadejte právě jednu z hodnot clearance (ml/min) "
                         "a ke (h^-1); druhá musí být null.")
    _positive(infusion__weight=inf.weight, infusion__volume_per_kg=inf.volume_per_kg,
              infusion__dose=inf.dose, infusion__infusion_time=inf.infusion_time,
              infusion__interval=inf.interval, infusion__t_end=inf.t_end)
    _positive(**({"infusion__clearance": inf.clearance} if inf.clearance is not None
                 else {"infusion__ke": inf.ke}))
    if inf.infusion_time > inf.interval:
        raise ValueError("Doba infúze infusion.infusion_time nesmí být delší než dávkovací "
                         "interval infusion.interval.")
    rn = cfg.renal
    if not len(rn.auc_factors) == len(rn.dose_fractions) == len(rn.intervals):
        raise ValueError("Seznamy renal.auc_factors, renal.dose_fractions a renal.intervals "
                         "musí mít stejnou délku.")
    if rn.enabled and not rn.auc_factors:
        raise ValueError("Fáze výpadku ledvin (renal.enabled: true) potřebuje aspoň jeden "
                         "stupeň v renal.auc_factors.")
    for i, (factor, fraction, interval) in enumerate(zip(rn.auc_factors, rn.dose_fractions,
                                                         rn.intervals)):
        if factor < 1:
            raise ValueError(f"Násobek AUC renal.auc_factors[{i}] musí být aspoň 1.")
        if not 0 < fraction <= 1:
            raise ValueError(f"Podíl dávky renal.dose_fractions[{i}] musí ležet v (0, 1].")
        if interval < inf.infusion_time:
            raise ValueError(f"Interval renal.intervals[{i}] nesmí být kratší než doba "
                             "infúze infusion.infusion_time.")
    _positive(renal__t_end=rn.t_end)
    ld = cfg.loading
    _positive(loading__volume_per_kg=ld.volume_per_kg, loading__half_life=ld.half_life,
              loading__t_end=ld.t_end, loading__target_high=ld.target_high)
    if not 0 < ld.salt_factor <= 1:
        raise ValueError("Podíl účinné látky loading.salt_factor musí ležet v (0, 1].")
    if ld.loading_dose < 0 or any(r < 0 for r in ld.rates):
        raise ValueError("Dávka loading.loading_dose a rychlosti loading.rates nesmějí být "
                         "záporné.")
    times = ld.rate_times
    if (len(times) != len(ld.rates) or not times or times[0] != 0
            or any(b2 <= a for a, b2 in zip(times, times[1:])) or times[-1] >= ld.t_end):
        raise ValueError("Časy loading.rate_times musí mít stejnou délku jako loading.rates, "
                         "začínat 0, růst a končit před loading.t_end.")
    if not 0 <= ld.target_low < ld.target_high:
        raise ValueError("Musí platit 0 ≤ loading.target_low < loading.target_high.")
    im = cfg.intramuscular
    _positive(intramuscular__dose=im.dose, intramuscular__weight=im.weight,
              intramuscular__volume=im.volume, intramuscular__k12=im.k12,
              intramuscular__ke=im.ke, intramuscular__t_end=im.t_end)
    n = len(im.table_t)
    if not n or len(im.table_low) != n or len(im.table_high) != n:
        raise ValueError("Tabulka intramuscular.table_t, table_low a table_high musí mít "
                         "stejnou nenulovou délku.")
    if any(not 0 < lo <= hi for lo, hi in zip(im.table_low, im.table_high)):
        raise ValueError("V tabulce musí platit 0 < table_low ≤ table_high.")
    if any(not 0 < t <= im.t_end for t in im.table_t):
        raise ValueError("Časy intramuscular.table_t musí ležet v (0, intramuscular.t_end].")
    _range("intramuscular.peak_time_range", im.peak_time_range)
    _range("intramuscular.half_life_range", im.half_life_range)
    if len(cfg.fit.initial) != 3 or min(cfg.fit.initial) <= 0:
        raise ValueError("Počáteční odhad fit.initial musí být tři kladná čísla "
                         "[c0, k12, ke].")
    if len(cfg.plotting.figsize) != 2 or min(cfg.plotting.figsize) <= 0:
        raise ValueError("Velikost grafu plotting.figsize musí být dvě kladná čísla.")
    if cfg.plotting.font_size <= 0 or cfg.plotting.dpi <= 0:
        raise ValueError("Hodnoty plotting.font_size a plotting.dpi musí být kladné.")


def config_warnings(cfg: AppConfig) -> list[str]:
    """Vrátí upozornění na hodnoty, se kterými výpočet funguje, ale odchylují se od zadání.

    Krok vlastního integrátoru, na který nejsou hrany dávkování (začátek a konec infúze)
    beze zbytku dělitelné, posune hrany na mřížce jen při integraci bez dělení na úseky.
    Shodné konstanty k12 a ke vedou na limitní tvar Batemanovy rovnice.
    """
    messages = []
    inf, h = cfg.infusion, cfg.solver.h
    if not cfg.solver.split:
        off = [name for name, value in (("infusion.infusion_time", inf.infusion_time),
                                        ("infusion.interval", inf.interval))
               if abs(value / h - round(value / h)) > 1e-9]
        if off:
            messages.append("Upozornění: krok solver.h nedělí beze zbytku "
                            f"{', '.join(off)}; bez dělení na úseky (solver.split: false) "
                            "leží hrany dávkování mimo mřížku.")
    im = cfg.intramuscular
    if math.isclose(im.k12, im.ke):
        messages.append("Upozornění: k12 = ke, koncentrace v plazmě se počítá limitním "
                        "tvarem Batemanovy rovnice c(t) = c0·k·t·e^(−k·t).")
    if cfg.loading.enabled and cfg.loading.target_low == 0:
        messages.append("Upozornění: dolní mez terapeutického rozmezí loading.target_low "
                        "je 0.")
    return messages


SECTIONS = {
    "solver": SolverConfig,
    "reference": ReferenceConfig,
    "basic": BasicConfig,
    "infusion": InfusionConfig,
    "renal": RenalConfig,
    "loading": LoadingConfig,
    "intramuscular": IntramuscularConfig,
    "fit": FitConfig,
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
