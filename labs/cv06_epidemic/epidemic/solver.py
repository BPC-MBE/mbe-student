"""Popis epidemiologických modelů a volání řešičů: vlastní integrátor (``integrators.py``)
a referenční ``solve_ivp``.

Modul ``integrators`` se načítá až ve funkci ``load_integrator``. Nefunkční soubor
``integrators.py`` (např. se syntaktickou chybou) proto neznemožní načtení tohoto modulu,
spuštění ostatních fází ani testy úloh cvičení.

Modely jsou popsané záznamy ``ModelSpec`` (název, stavy, pravá strana, počáteční stav,
konec simulace a případně práh vymření a zavlečení nakažených); funkce ``*_spec`` je
vytvoří ze sekce konfigurace.

Práh vymření a zavlečení (jen model SIRS se sezónním přenosem, experimenty
``extinction_*``) jsou skoky stavu mimo pravou stranu modelu: simulace se rozdělí na úseky
mezi zavlečeními; klesne-li v úseku počet nakažených pod práh, zbylí nakažení přejdou do R
(I = 0) a výpočet pokračuje od tohoto času. Čas skoku je ve výsledku dvakrát (stav před
skokem a po něm).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp

from .config import ReferenceConfig, SeasonalConfig, SeirsConfig, SirConfig, SirsConfig
from .model import seasonal_transmission, seirs_rhs, sir_rhs, sirs_rhs

if TYPE_CHECKING:
    from integrators import Integrator

RightHandSide = Callable[[float, np.ndarray], np.ndarray]

# solve_ivp se zastaví, přesáhne-li některá složka stavu tento násobek celkového počtu osob
# v počátečním stavu (nejméně 1). Pojistka proti nekonečnému výpočtu, např. při chybném
# znaménku v pravé straně (exponenciální růst nade všechny meze). Mez je volená daleko nad
# hodnotami, při kterých řešič sám skončí neúspěchem (status −1), aby se ohlásil ten.
BLOW_UP_FACTOR = 1e15
# Druhá pojistka: největší počet kroků solve_ivp na úsek je STEP_LIMIT_FACTOR·(délka úseku
# / max_step) + STEP_LIMIT_MIN. Při chybném znaménku v pravé straně je úloha před dosažením
# meze BLOW_UP_FACTOR tuhá (S klesá rychlostí r·I) a řešič by volil extrémně krátké kroky
# (výpočet by trval hodiny). Správné modely potřebují nejvýše asi 1·(délka/max_step) kroků.
STEP_LIMIT_FACTOR = 2.0
STEP_LIMIT_MIN = 100_000
ODE45_REFINE = 4  # ode45 v MATLABu vrací na každý krok řešiče 4 body (vlastnost Refine)


class DivergenceError(RuntimeError):
    """Řešení solve_ivp roste nade všechny meze (fáze ho ohlásí a pokračují).

    Atributy ``t`` a ``y`` obsahují řešení až do zastavení (``ODE45_REFINE`` bodů na krok
    řešiče, jako výstup ``simulate_reference``).
    """

    def __init__(self, message: str, t: np.ndarray, y: np.ndarray) -> None:
        super().__init__(message)
        self.t, self.y = t, y


@dataclass(frozen=True)
class Extinction:
    """Práh vymření a každoroční zavlečení nakažených (skoky stavu mimo pravou stranu)."""

    threshold: float      # práh [osoby]: 0 < I < práh ⇒ I převedeno do R; 0 = bez prahu
    start: float          # čas, od kterého práh platí [den]
    import_day: float     # den periody, kdy se zavlečou nakažení (S → I); −1 = bez zavlečení
    import_count: float   # počet zavlečených nakažených [osoby]
    period: float         # perioda zavlečení [den]

    def import_times(self, t_end: float) -> list[float]:
        """Časy zavlečení v intervalu (0; t_end) [den]."""
        if self.import_day < 0:
            return []
        times = self.import_day + self.period * np.arange(int(t_end / self.period) + 1)
        return [float(t) for t in times if 0 < t < t_end]


@dataclass(frozen=True)
class ModelSpec:
    """Popis modelu pro fáze cvičení."""

    title: str                    # název do výpisů a grafů
    states: tuple[str, ...]       # názvy stavových proměnných
    rhs: RightHandSide            # pravá strana f(t, y)
    y0: np.ndarray                # počáteční stav [osoby]
    t_end: float                  # konec simulace [den]
    extinction: Extinction | None = None   # práh vymření a zavlečení; None = bez skoků


def sir_spec(m: SirConfig, y0: list[float] | None = None) -> ModelSpec:
    """Vrátí popis modelu SIR (``y0`` přepíše počáteční stav z konfigurace)."""
    def f(t: float, y: np.ndarray) -> np.ndarray:
        return sir_rhs(t, y, m.r, m.a)
    return ModelSpec("Model SIR", ("S", "I", "R"), f, np.array(y0 or m.y0, dtype=float),
                     m.t_end)


def sirs_spec(m: SirsConfig) -> ModelSpec:
    """Vrátí popis modelu SIRS s konstantním přenosem (b = 1/B)."""
    b = 1.0 / m.immunity_days

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return sirs_rhs(t, y, m.r, m.a, b)
    return ModelSpec("Model SIRS", ("S", "I", "R"), f, np.array(m.y0, dtype=float), m.t_end)


def beta_of(m: SeasonalConfig) -> Callable[[float | np.ndarray], float | np.ndarray]:
    """Vrátí sezónní koeficient přenosu β(t) [osoba^-1·den^-1] jako funkci času [den]."""
    def beta(t: float | np.ndarray) -> float | np.ndarray:
        return seasonal_transmission(t, m.amplitude, m.bias, m.period, m.phase)
    return beta


def seasonal_spec(m: SeasonalConfig) -> ModelSpec:
    """Vrátí popis modelu SIRS se sezónním přenosem: pravá strana modelu SIRS, ve které je
    koeficient přenosu r nahrazen funkcí β(t)."""
    b = 1.0 / m.immunity_days
    beta = beta_of(m)

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return sirs_rhs(t, y, float(beta(t)), m.a, b)
    extinction = None
    if m.extinction_threshold > 0 or m.import_day >= 0:
        extinction = Extinction(m.extinction_threshold, m.extinction_start, m.import_day,
                                m.import_count, m.period)
    return ModelSpec("Model SIRS se sezónním přenosem", ("S", "I", "R"), f,
                     np.array(m.y0, dtype=float), m.t_end, extinction)


def seirs_rates(m: SeirsConfig) -> tuple[float, float, float]:
    """Vrátí rychlosti (g, a, b) modelu SEIRS [den^-1] z dob v konfiguraci [den]."""
    return 1.0 / m.incubation_days, 1.0 / m.infectious_days, 1.0 / m.immunity_days


def seirs_spec(m: SeirsConfig) -> ModelSpec:
    """Vrátí popis modelu SEIRS bez demografie."""
    g, a, b = seirs_rates(m)

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return seirs_rhs(t, y, m.r, g, a, b)
    return ModelSpec("Model SEIRS", ("S", "E", "I", "R"), f, np.array(m.y0, dtype=float),
                     m.t_end)


def describe_load_error(exc: BaseException) -> str:
    """Vrátí stručný popis chyby při načtení modulu: druh chyby a řádek, bez cesty."""
    if isinstance(exc, SyntaxError) and exc.lineno:
        return f"syntaktická chyba na řádku {exc.lineno}"
    tb = exc.__traceback__
    line = None
    while tb is not None:  # poslední rámec v souboru integrators.py
        if tb.tb_frame.f_code.co_filename.endswith("integrators.py"):
            line = tb.tb_lineno
        tb = tb.tb_next
    where = f" na řádku {line}" if line else ""
    return f"chyba {type(exc).__name__}{where}"


def load_integrator(method: str) -> Integrator:
    """Vrátí ``FixedStepIntegrator`` ze souboru ``integrators.py`` pro zadanou metodu.

    Nejde-li soubor načíst, vyvolá ``NotImplementedError`` s hláškou ``Úkol:``, kterou
    ``main.py`` vypíše; ostatní fáze cvičení běží dál.
    """
    try:
        integrator_cls = importlib.import_module("integrators").FixedStepIntegrator
    except Exception as exc:  # SyntaxError, NameError, ImportError … ve studentově souboru
        raise NotImplementedError(
            f"Úkol: Soubor integrators.py nelze načíst ({describe_load_error(exc)}). "
            "Opravte ho, nebo do něj zkopírujte funkční verzi z předchozího cvičení "
            "(integrators.py).") from None
    return integrator_cls(method)


Segment = tuple[np.ndarray, np.ndarray, int | None]   # t, y, index vymření (None = není)


def first_extinction(spec: ModelSpec, t: np.ndarray, y: np.ndarray) -> int | None:
    """Vrátí index prvního bodu, ve kterém platí práh vymření (t ≥ start a 0 < I < práh),
    nebo None."""
    ext = spec.extinction
    if ext is None or ext.threshold <= 0:
        return None
    infective = y[:, spec.states.index("I")]
    hits = np.flatnonzero((t >= ext.start) & (infective > 0) & (infective < ext.threshold))
    return int(hits[0]) if hits.size else None


def run_segments(spec: ModelSpec,
                 solve: Callable[[float, float, np.ndarray], Segment]) -> tuple[np.ndarray,
                                                                                np.ndarray]:
    """Spojí řešení po úsecích mezi skoky stavu (práh vymření, zavlečení nakažených).

    ``solve(t0, t1, y0)`` vyřeší model na [t0, t1] a vrátí (t, y, k), kde k je index bodu,
    ve kterém platí práh vymření (řešení dál nepokračuje), nebo None. Bez prahu a zavlečení
    je výsledek jedno řešení na [0, t_end].
    """
    ext = spec.extinction
    s_idx, i_idx, r_idx = (spec.states.index(name) for name in ("S", "I", "R"))
    times, states = [], []
    t0, y = 0.0, spec.y0.copy()
    bounds = [*(ext.import_times(spec.t_end) if ext else []), spec.t_end]
    for t1 in bounds:
        while t0 < t1:
            t, yy, hit = solve(t0, t1, y)
            if hit is None:
                times.append(t)
                states.append(yy)
                t0, y = t1, yy[-1].copy()
                break
            times.append(t[:hit + 1])
            states.append(yy[:hit + 1])
            t0, y = float(t[hit]), yy[hit].copy()
            y[r_idx] += y[i_idx]          # zbylí nakažení přejdou do R
            y[i_idx] = 0.0
            times.append(np.array([t0]))
            states.append(y[np.newaxis, :].copy())
        if t1 < spec.t_end:               # zavlečení: přesun S → I (počet osob se nemění)
            moved = min(ext.import_count, max(float(y[s_idx]), 0.0))
            y[s_idx] -= moved
            y[i_idx] += moved
            times.append(np.array([t1]))
            states.append(y[np.newaxis, :].copy())
    return np.concatenate(times), np.concatenate(states)


def extinction_times(spec: ModelSpec, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vrátí časy vymření ve výsledku ``run_segments``: dvojice stejných časů, ve kterých
    počet nakažených klesne skokem na 0 [den]."""
    infective = y[:, spec.states.index("I")]
    k = np.flatnonzero((np.diff(t) == 0) & (infective[1:] == 0) & (infective[:-1] > 0))
    return t[k]


def simulate(integrator: Integrator, spec: ModelSpec, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Simuluje model zadaným integrátorem s krokem h na intervalu [0, t_end].

    Práh vymření se kontroluje v bodech mřížky (``first_extinction``).

    Vrací:
        Časy t (m,) [den] a stavy y (m, d), sloupce v pořadí ``spec.states``.
    """
    if spec.extinction is None:
        return integrator.solve(spec.rhs, (0.0, spec.t_end), spec.y0.copy(), h)

    def solve(t0: float, t1: float, y0: np.ndarray) -> Segment:
        t, y = integrator.solve(spec.rhs, (t0, t1), y0.copy(), h)
        t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
        return t, y, first_extinction(spec, t, y)
    return run_segments(spec, solve)


def refine(t: np.ndarray, y: np.ndarray,
           dense: Callable[[np.ndarray], np.ndarray] | None) -> tuple[np.ndarray, np.ndarray]:
    """Doplní mezi body kroků řešiče ``t`` (stavy ``y``) po ``ODE45_REFINE − 1`` bodech
    z hustého výstupu ``dense`` (jako ``ode45``, Refine 4). Body kroků zůstanou beze změny."""
    if dense is None or len(t) < 2:
        return t, y
    fractions = np.arange(1, ODE45_REFINE) / ODE45_REFINE
    inner = (t[:-1, None] + np.diff(t)[:, None] * fractions).ravel()
    t_out = np.empty(len(t) + inner.size)
    y_out = np.empty((len(t_out), y.shape[1]))
    step = np.arange(len(t)) * ODE45_REFINE
    t_out[step], y_out[step] = t, y
    mask = np.ones(len(t_out), dtype=bool)
    mask[step] = False
    t_out[mask], y_out[mask] = inner, np.asarray(dense(inner)).T
    return t_out, y_out


def solver_steps(t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vrátí z výstupu ``simulate_reference`` (bez skoků stavu) jen body kroků řešiče."""
    return t[::ODE45_REFINE], y[::ODE45_REFINE]


def simulate_reference(spec: ModelSpec, ref: ReferenceConfig,
                       t_eval: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vyřeší model funkcí ``solve_ivp`` (obdoba ``ode45``) a zkontroluje stav výpočtu.

    Parametry:
        spec: model (pravá strana, počáteční stav, konec simulace, skoky stavu).
        ref: metoda, tolerance a největší krok řešiče.
        t_eval: časy, ve kterých se vrátí řešení; None = ``ODE45_REFINE`` bodů na každý
            krok řešiče (jako ``ode45``, Refine 4; hustý výstup ``dense_output``).
            U modelu se skoky stavu se nepoužije.

    Vrací:
        Časy t (m,) [den] a stavy y (m, d).

    Práh vymření hlídá událost (``events``) solve_ivp: čas vymření je průsečík I = práh.
    Vyvolá ``DivergenceError`` (s řešením do zastavení), skončí-li solve_ivp neúspěchem
    (status −1, např. „Required step size is less than spacing between numbers“) nebo
    přesáhne-li některá složka stavu ``BLOW_UP_FACTOR``·N. Řešení se za poslední spočtený
    bod nikdy neprodlužuje (žádná extrapolace).
    """
    max_step = ref.max_step if ref.max_step > 0 else np.inf
    limit = BLOW_UP_FACTOR * max(1.0, float(np.sum(np.abs(spec.y0))))
    ext = spec.extinction
    i_idx = spec.states.index("I") if "I" in spec.states else 0
    done_t: list[np.ndarray] = []
    done_y: list[np.ndarray] = []

    def blow_up(t: float, y: np.ndarray) -> float:
        return limit - float(np.max(np.abs(y)))

    def extinct(t: float, y: np.ndarray) -> float:
        return float(y[i_idx]) - ext.threshold if t >= ext.start else 1.0

    steps = [0, 0, np.inf]      # počet kroků, mez, čas překročení meze

    def step_limit(t: float, y: np.ndarray) -> float:
        # Volá se jednou za přijatý krok; po překročení meze je nulová v čase překročení
        # (spojitá funkce času, aby solve_ivp našel její kořen).
        steps[0] += 1
        if steps[0] > steps[1] and not np.isfinite(steps[2]):
            steps[2] = t
        return steps[2] - t if np.isfinite(steps[2]) else 1.0

    blow_up.terminal = True  # type: ignore[attr-defined]
    step_limit.terminal = True  # type: ignore[attr-defined]
    extinct.terminal, extinct.direction = True, -1  # type: ignore[attr-defined]
    events = [blow_up, step_limit] + ([extinct] if ext is not None and ext.threshold > 0
                                      else [])

    def solve(t0: float, t1: float, y0: np.ndarray) -> Segment:
        if first_extinction(spec, np.array([t0]), y0[np.newaxis, :]) == 0:
            return np.array([t0]), y0[np.newaxis, :].copy(), 0   # pod prahem už na začátku
        span = (t1 - t0) / max_step if np.isfinite(max_step) else 0.0
        # první volání události je v počátečním bodě (není krok)
        steps[:] = [-1, int(STEP_LIMIT_FACTOR * span) + STEP_LIMIT_MIN, np.inf]
        grid = t_eval if ext is None else None
        sol = solve_ivp(spec.rhs, (t0, t1), y0.copy(), method=ref.method, t_eval=grid,
                        rtol=ref.rtol, atol=ref.atol, max_step=max_step, events=events,
                        dense_output=grid is None)
        t, y = (sol.t, sol.y.T) if grid is not None else refine(sol.t, sol.y.T, sol.sol)
        partial_t = np.concatenate([*done_t, t]) if done_t else t
        partial_y = np.concatenate([*done_y, y]) if done_y else y
        if sol.status == -1:
            raise DivergenceError(
                f"Upozornění: solve_ivp skončil neúspěšně v t = {t[-1]:.4g} dne (status −1: "
                f"{sol.message}). Řešení dál není spočteno: řešič s těmito tolerancemi "
                "a bez dostatečného omezení kroku je nepřesný, nebo je v pravé straně modelu "
                "chyba (epidemic/model.py).", partial_t, partial_y)
        if sol.status == 1 and sol.t_events[0].size:
            raise DivergenceError(
                f"Upozornění: řešení solve_ivp přesáhlo v čase t = {t[-1]:.4g} dne hodnotu "
                f"{limit:.3g} ({BLOW_UP_FACTOR:.0e}násobek počtu osob) a výpočet byl "
                "zastaven. Řešení diverguje: řešič je nepřesný, nebo je v pravé straně "
                "modelu chyba (epidemic/model.py).", partial_t, partial_y)
        if sol.status == 1 and sol.t_events[1].size:
            raise DivergenceError(
                f"Upozornění: solve_ivp potřeboval víc než {steps[1]} kroků a výpočet byl "
                f"zastaven v t = {t[-1]:.4g} dne. Krok řešiče je extrémně krátký: řešení "
                "roste nade všechny meze nebo nabývá nefyzikálních hodnot, typicky kvůli "
                "chybě v pravé straně modelu (epidemic/model.py).", partial_t, partial_y)
        hit = len(t) - 1 if sol.status == 1 else None
        if hit is None:
            done_t.append(t)
            done_y.append(y)
        else:
            done_t.append(t[:hit + 1])
            done_y.append(y[:hit + 1])
        return t, y, hit
    if ext is None:
        t, y, _ = solve(0.0, spec.t_end, spec.y0)
        return t, y
    return run_segments(spec, solve)
