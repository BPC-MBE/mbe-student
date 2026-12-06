"""Volání řešičů: vlastní integrátor (``integrators.py``) a referenční ``solve_ivp``.

Modul ``integrators`` se načítá až ve funkci ``load_integrator``. Nefunkční soubor
``integrators.py`` (např. se syntaktickou chybou) proto neznemožní načtení tohoto modulu,
spuštění ostatních fází ani testy úloh cvičení.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp

from .config import (ModelConfig, ReferenceConfig, SweepConfig, ThreeSpeciesConfig,
                     VariantAConfig, VariantBConfig)
from .model import lotka_volterra_rhs, three_species_rhs

if TYPE_CHECKING:
    from integrators import Integrator

RightHandSide = Callable[[float, np.ndarray], np.ndarray]

ODE45_REFINE = 4  # ode45 v MATLABu vrací na každý krok řešiče 4 body (vlastnost Refine)
# solve_ivp se zastaví, přesáhne-li některá složka stavu tento násobek největší složky
# počátečního stavu (nejméně 1). Divergující řešení (např. chybné znaménko v pravé straně)
# je pro řešič s proměnným krokem tuhé a výpočet by trval neúměrně dlouho.
BLOW_UP_FACTOR = 1e4


class DivergenceError(RuntimeError):
    """Řešení solve_ivp roste nade všechny meze (fáze ho ohlásí a pokračují)."""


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


def make_lv_rhs(model: ModelConfig) -> RightHandSide:
    """Vrátí pravou stranu f(t, y) modelu dravec–kořist pro integrátory a ``solve_ivp``."""
    def f(t: float, y: np.ndarray) -> np.ndarray:
        return lotka_volterra_rhs(t, y, model.r, model.a, model.b, model.s)
    return f


def make_three_species_rhs(ts: ThreeSpeciesConfig, variant: str, var_a: VariantAConfig,
                           var_b: VariantBConfig) -> RightHandSide:
    """Vrátí pravou stranu f(t, y) trojdruhového modelu v zadané variantě (a nebo b)."""
    def f(t: float, y: np.ndarray) -> np.ndarray:
        return three_species_rhs(t, y, variant, ts.a, ts.b, ts.d, ts.e, ts.s,
                                 var_a.R, var_b.c, var_b.K)
    return f


def three_species_initial(ts: ThreeSpeciesConfig, variant: str, var_a: VariantAConfig,
                          var_b: VariantBConfig) -> np.ndarray:
    """Vrátí počáteční stav [T(0), P(0), Q(0)] trojdruhového modelu v zadané variantě."""
    t0 = var_a.T0 if variant == "a" else var_b.T0
    return np.array([t0, ts.P0, ts.Q0], dtype=float)


def sweep_values(sweep: SweepConfig) -> np.ndarray:
    """Vrátí hodnoty měněné veličiny (rovnoměrně od start do stop jako ``linspace``)."""
    return np.linspace(sweep.start, sweep.stop, sweep.count)


def sweep_model(model: ModelConfig, parameter: str, value: float) -> ModelConfig:
    """Vrátí parametry modelu, ve kterých je jedna veličina nahrazena hodnotou value."""
    return replace(model, **{parameter: float(value)})


def simulate(integrator: Integrator, f: RightHandSide, y0: np.ndarray, t_end: float,
             h: float) -> tuple[np.ndarray, np.ndarray]:
    """Simuluje model s pravou stranou f zadaným integrátorem s krokem h na [0, t_end].

    Vrací:
        Časy t (m,) [roky] a stavy y (m, d), sloupce ve stejném pořadí jako y0.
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
        Časy t (m,) [roky] a stavy y (m, d).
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
            f"Upozornění: řešení solve_ivp přesáhlo v čase t = {sol.t[-1]:.4g} hodnotu "
            f"{limit:.3g} (10 000násobek počátečního stavu) a výpočet byl zastaven. Model "
            "s těmito parametry diverguje, nebo je v pravé straně modelu chyba "
            "(predator_prey/model.py).")
    if not sol.success:
        raise RuntimeError(f"Řešič solve_ivp selhal: {sol.message}")
    if t_eval is not None:
        return sol.t, sol.y.T
    fractions = np.arange(ODE45_REFINE) / ODE45_REFINE
    t_out = np.append((sol.t[:-1, None] + np.diff(sol.t)[:, None] * fractions).ravel(),
                      sol.t[-1])
    return t_out, sol.sol(t_out).T
