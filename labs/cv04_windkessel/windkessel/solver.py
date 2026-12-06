"""Převod parametrů na jednotky simulace, modely Windkessel a volání řešičů: vlastní
integrátor (``integrators.py``) a referenční ``solve_ivp``.

Modul ``integrators`` se načítá až ve funkci ``load_integrator``. Nefunkční soubor
``integrators.py`` (např. se syntaktickou chybou) proto neznemožní načtení tohoto modulu,
spuštění ostatních fází ani testy úloh cvičení.

Modely jsou popsané záznamy ``ModelSpec`` ve slovníku ``MODELS`` (pravá strana, počáteční
stav, výstupní tlaky). Další model se doplní jako další záznam a fáze cvičení.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp

from .config import CellularConfig, ReferenceConfig, Wk2Config, Wk3Config, Wk4Config
from .model import (cell2_rhs, flow_rate, flow_rate_backflow, linear_response, wk2_rhs,
                    wk3_pressure, wk4_pressure, wk4_rhs)

if TYPE_CHECKING:
    from integrators import Integrator

RightHandSide = Callable[[float, np.ndarray], np.ndarray]

SECONDS_PER_MINUTE = 60.0
ODE45_REFINE = 4  # ode45 v MATLABu vrací na každý krok řešiče 4 body (vlastnost Refine)
# solve_ivp se zastaví, přesáhne-li některá složka stavu tento násobek největší složky
# počátečního stavu (nejméně 1). Divergující řešení (např. chybné znaménko v pravé straně)
# by jinak rostlo nade všechny meze a výpočet by trval neúměrně dlouho.
BLOW_UP_FACTOR = 1e4


class DivergenceError(RuntimeError):
    """Řešení solve_ivp roste nade všechny meze (fáze ho ohlásí a pokračují)."""


@dataclass(frozen=True)
class WindkesselParams:
    """Parametry modelu Windkessel v jednotkách simulace (čas v sekundách).

    Modely bez odporu R1 nebo bez inertance mají R1 = 0, resp. L = 0. Dvoubuněčný model
    (``cell_params``) má R = Rp, R1 = R12, C = C1 + C2 a poddajnost buňky 1 v poli C1.
    """

    R: float            # periferní odpor [mmHg·s/l]
    C: float            # poddajnost [l/mmHg]
    R1: float           # odpor R1 [mmHg·s/l]
    L: float            # inertance [mmHg·s²/l]
    q_max: float        # amplituda průtoku [l/s]
    heart_rate: float   # tepová frekvence [s^-1]
    y0: tuple[float, ...]  # počáteční stav (2WK, 3WK: (P(0),); 4WK: (P2(0), QL(0)))
    q_back: float = 0.0             # amplituda zpětného toku Qb [l/s]; 0 = bez zpětného toku
    backflow_duration: float = 0.0  # trvání zpětného toku d [s]
    C1: float = 0.0                 # poddajnost buňky 1 dvoubuněčného modelu [l/mmHg]

    @property
    def period(self) -> float:
        """Perioda srdečního cyklu [s]."""
        return 1.0 / self.heart_rate


def model_params(model: Wk2Config | Wk3Config | Wk4Config) -> WindkesselParams:
    """Převede parametry modelu z jednotek zadání (minuty) na jednotky simulace (sekundy).

    R [mmHg·min/l] · 60 → [mmHg·s/l], L [mmHg·min²/l] · 3600 → [mmHg·s²/l],
    Qm [l/min] / 60 → [l/s], TF [min^-1] / 60 → [s^-1]; C [l/mmHg] a tlaky beze změny.
    Stejné převody dělají zesílení v modelu v Simulinku (např. ``-1/(0.001*15*60)``).
    """
    m = SECONDS_PER_MINUTE
    r1 = getattr(model, "R1", 0.0)
    inertance = getattr(model, "L", 0.0)
    y0: tuple[float, ...] = (model.P0,)
    if isinstance(model, Wk4Config):
        y0 = (model.P0, model.QL0 / m)
    return WindkesselParams(R=model.R * m, C=model.C, R1=r1 * m, L=inertance * m * m,
                            q_max=model.q_max / m, heart_rate=model.heart_rate / m, y0=y0)


def cell_params(wk4: Wk4Config, cell: CellularConfig) -> WindkesselParams:
    """Vrátí parametry dvoubuněčného modelu odvozené ze čtyřprvkového modelu (D75).

    C1 = f·C, C2 = (1 − f)·C (f je ``cell.c1_fraction``), R12 = R1, Rp = R − R1, stejná
    inertance L, průtok Q(t) a počáteční stav nulový; jednotky simulace jako
    ``model_params``. Celkový odpor R12 + Rp = R je stejný jako odpor čtyřprvkového
    modelu pro ustálený průtok (inertance L tam zkratuje R1), střední tlak v aortě je proto
    v obou modelech R·MO.
    """
    m = SECONDS_PER_MINUTE
    return WindkesselParams(R=(wk4.R - wk4.R1) * m, C=wk4.C, R1=wk4.R1 * m,
                            L=wk4.L * m * m, q_max=wk4.q_max / m,
                            heart_rate=wk4.heart_rate / m, y0=(0.0, 0.0, 0.0),
                            C1=cell.c1_fraction * wk4.C)


def flow_of(params: WindkesselParams) -> Callable[[float | np.ndarray], float | np.ndarray]:
    """Vrátí průtok Q(t) [l/s] modelu jako funkci času [s].

    Při kladné amplitudě zpětného toku (``params.q_back``) je to průtok se zpětným tokem
    po konci systoly (``flow_rate_backflow``, rozšiřující úkol 7), jinak ``flow_rate``.
    """
    if params.q_back > 0:
        def q_back(t: float | np.ndarray) -> float | np.ndarray:
            return flow_rate_backflow(t, params.q_max, params.heart_rate, params.q_back,
                                      params.backflow_duration)
        return q_back

    def q(t: float | np.ndarray) -> float | np.ndarray:
        return flow_rate(t, params.q_max, params.heart_rate)
    return q


def _wk2_rhs(params: WindkesselParams) -> RightHandSide:
    q = flow_of(params)

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return wk2_rhs(t, y, float(q(t)), params.R, params.C)
    return f


def _wk4_rhs(params: WindkesselParams) -> RightHandSide:
    q = flow_of(params)

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return wk4_rhs(t, y, float(q(t)), params.R, params.C, params.R1, params.L)
    return f


def _cell2_rhs(params: WindkesselParams) -> RightHandSide:
    q = flow_of(params)
    c2 = params.C - params.C1

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return cell2_rhs(t, y, float(q(t)), params.C1, c2, params.R1, params.L, params.R)
    return f


def _wk2_outputs(t: np.ndarray, y: np.ndarray, params: WindkesselParams) -> dict[str, np.ndarray]:
    return {"Q": np.asarray(flow_of(params)(t), dtype=float), "P": y[:, 0]}


def _wk3_outputs(t: np.ndarray, y: np.ndarray, params: WindkesselParams) -> dict[str, np.ndarray]:
    q = np.asarray(flow_of(params)(t), dtype=float)
    return {"Q": q, "P": wk3_pressure(y[:, 0], q, params.R1), "P2": y[:, 0]}


def _wk4_outputs(t: np.ndarray, y: np.ndarray, params: WindkesselParams) -> dict[str, np.ndarray]:
    q = np.asarray(flow_of(params)(t), dtype=float)
    return {"Q": q, "P": wk4_pressure(y[:, 0], y[:, 1], q, params.R1), "P2": y[:, 0],
            "QL": y[:, 1]}


def _cell2_outputs(t: np.ndarray, y: np.ndarray,
                   params: WindkesselParams) -> dict[str, np.ndarray]:
    q = np.asarray(flow_of(params)(t), dtype=float)
    return {"Q": q, "P": y[:, 0], "P1": y[:, 0], "Q12": y[:, 1], "P2": y[:, 2]}


def _exact_p2(t: np.ndarray, params: WindkesselParams) -> np.ndarray:
    if params.q_back > 0:
        raise ValueError("Přesné řešení (linear_response) platí jen pro průtok bez zpětného "
                         "toku.")
    return linear_response(t, 1.0 / (params.R * params.C), 1.0 / params.C, params.q_max,
                           params.heart_rate, params.y0[0])


def _wk2_exact(t: np.ndarray, params: WindkesselParams) -> np.ndarray:
    return _exact_p2(t, params)[:, None]


def _wk4_exact(t: np.ndarray, params: WindkesselParams) -> np.ndarray:
    rate = params.R1 / params.L
    q_l = linear_response(t, rate, rate, params.q_max, params.heart_rate, params.y0[1])
    return np.column_stack([_exact_p2(t, params), q_l])


def _no_exact(t: np.ndarray, params: WindkesselParams) -> np.ndarray:
    raise ValueError("Přesné řešení dvoubuněčného modelu program nepočítá (srovnání se "
                     "solve_ivp).")


@dataclass(frozen=True)
class ModelSpec:
    """Popis modelu pro fáze cvičení: stavy, pravá strana, výstupy a přesné řešení."""

    title: str                                              # název do výpisů a grafů
    states: tuple[str, ...]                                 # názvy stavových proměnných
    make_rhs: Callable[[WindkesselParams], RightHandSide]   # pravá strana f(t, y)
    outputs: Callable[[np.ndarray, np.ndarray, WindkesselParams], dict[str, np.ndarray]]
    exact: Callable[[np.ndarray, WindkesselParams], np.ndarray]  # přesné řešení stavů


MODELS: dict[str, ModelSpec] = {
    "wk2": ModelSpec("Dvouprvkový model Windkessel (2WK)", ("P",), _wk2_rhs, _wk2_outputs,
                     _wk2_exact),
    # Tříprvkový model má stejnou stavovou rovnici pro P2 jako dvouprvkový model pro P.
    "wk3": ModelSpec("Tříprvkový model Windkessel (3WK)", ("P2",), _wk2_rhs, _wk3_outputs,
                     _wk2_exact),
    "wk4": ModelSpec("Čtyřprvkový model Windkessel (4WK)", ("P2", "QL"), _wk4_rhs,
                     _wk4_outputs, _wk4_exact),
    "cell2": ModelSpec("Dvoubuněčný (celulární) model", ("P1", "Q12", "P2"), _cell2_rhs,
                       _cell2_outputs, _no_exact),
}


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


def simulate(integrator: Integrator, f: RightHandSide, y0: np.ndarray, t_end: float,
             h: float) -> tuple[np.ndarray, np.ndarray]:
    """Simuluje model s pravou stranou f zadaným integrátorem s krokem h na [0, t_end].

    Vrací:
        Časy t (m,) [s] a stavy y (m, d), sloupce ve stejném pořadí jako y0.
    """
    return integrator.solve(f, (0.0, t_end), np.asarray(y0, dtype=float), h)


def simulate_reference(f: RightHandSide, y0: np.ndarray, t_eval: np.ndarray | None,
                       ref: ReferenceConfig,
                       t_end: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vyřeší model s pravou stranou f funkcí ``solve_ivp`` (obdoba ``ode45``).

    Parametry:
        f: pravá strana f(t, y).
        y0: počáteční stav.
        t_eval: časy, ve kterých se vrátí řešení (interval je [t_eval[0], t_eval[-1]]);
            None = body podle vlastní volby kroku řešiče na intervalu [0, t_end], každý
            krok doplněný o 3 body interpolace jako výstup ode45 (Refine = 4).
        ref: metoda, tolerance a největší krok řešiče.
        t_end: konec intervalu, je-li t_eval None.

    Vrací:
        Časy t (m,) [s] a stavy y (m, d).
    """
    if t_eval is None:
        if t_end is None:
            raise ValueError("Bez t_eval je nutné zadat t_end.")
        span = (0.0, float(t_end))
    else:
        span = (float(t_eval[0]), float(t_eval[-1]))
    max_step = ref.max_step if ref.max_step > 0 else np.inf
    y0 = np.asarray(y0, dtype=float)
    limit = BLOW_UP_FACTOR * max(1.0, float(np.max(np.abs(y0))))

    def blow_up(t: float, y: np.ndarray) -> float:
        return limit - float(np.max(np.abs(y)))

    blow_up.terminal = True  # type: ignore[attr-defined]
    sol = solve_ivp(f, span, y0, method=ref.method, t_eval=t_eval, rtol=ref.rtol,
                    atol=ref.atol, max_step=max_step, dense_output=t_eval is None,
                    events=blow_up)
    if sol.status == 1:
        raise DivergenceError(
            f"Upozornění: řešení solve_ivp přesáhlo v čase t = {sol.t[-1]:.4g} s hodnotu "
            f"{limit:.3g} (10 000násobek počátečního stavu, nejméně 1) a výpočet byl "
            "zastaven. Model s těmito parametry diverguje, nebo je v pravé straně modelu "
            "chyba (windkessel/model.py).")
    if not sol.success:
        raise RuntimeError(f"Řešič solve_ivp selhal: {sol.message}")
    if t_eval is not None:
        return sol.t, sol.y.T
    fractions = np.arange(ODE45_REFINE) / ODE45_REFINE
    t_out = np.append((sol.t[:-1, None] + np.diff(sol.t)[:, None] * fractions).ravel(),
                      sol.t[-1])
    return t_out, sol.sol(t_out).T


def sample_grid(t_end: float, h: float) -> np.ndarray:
    """Vrátí rovnoměrné časy 0 až t_end s krokem nejvýše h pro integraci průtoku.

    Nejde o mřížku simulace (ta vzniká v ``integrators.time_grid``); průtok Q(t) je zadaná
    funkce času, a proto ho lze vzorkovat nezávisle na integrátoru.
    """
    n = max(1, int(np.ceil(t_end / h - 1e-9)))
    return np.linspace(0.0, t_end, n + 1)
