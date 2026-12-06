"""Volání řešičů: vlastní integrátor (``integrators.py``) a referenční ``solve_ivp``.

Modul ``integrators`` se načítá až ve funkci ``load_integrator``. Nefunkční soubor
``integrators.py`` (např. se syntaktickou chybou) proto neznemožní načtení tohoto modulu,
spuštění ostatních fází ani testy úloh cvičení.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp

from .config import CapacityConfig, ModelConfig, ReferenceConfig
from .model import capacity, logistic_rhs

if TYPE_CHECKING:
    from integrators import Integrator

RightHandSide = Callable[[float, np.ndarray], np.ndarray]

ODE45_REFINE = 4  # ode45 v MATLABu vrací na každý krok řešiče 4 body (vlastnost Refine)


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


def make_rhs(model: ModelConfig, cap: CapacityConfig | None = None) -> RightHandSide:
    """Vrátí pravou stranu f(t, y) logistického modelu pro integrátory a ``solve_ivp``.

    Parametry:
        model: parametry modelu (r, K).
        cap: None = konstantní kapacita ``model.K``; jinak proměnná kapacita K(t), která se
            vyhodnotí v čase t, ve kterém metoda pravou stranu potřebuje (spojitý model, D37).
    """
    if cap is None:
        def f(t: float, y: np.ndarray) -> np.ndarray:
            return logistic_rhs(t, y, model.r, model.K)
    else:
        def f(t: float, y: np.ndarray) -> np.ndarray:
            k_t = float(capacity(t, cap.amplitude, cap.frequency, cap.bias))
            return logistic_rhs(t, y, model.r, k_t)
    return f


def simulate(integrator: Integrator, f: RightHandSide, P0: float, t_end: float,
             h: float) -> tuple[np.ndarray, np.ndarray]:
    """Simuluje model s pravou stranou f zadaným integrátorem s krokem h na [0, t_end].

    Vrací:
        Časy t [roky] a populaci P(t) [–] jako dvě 1-D pole stejné délky.
    """
    t, y = integrator.solve(f, (0.0, t_end), np.array([P0]), h)
    return t, y[:, 0]


def simulate_reference(f: RightHandSide, P0: float, t_eval: np.ndarray | None,
                       ref: ReferenceConfig,
                       t_end: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vyřeší model s pravou stranou f funkcí ``solve_ivp`` (obdoba ``ode45``).

    Parametry:
        f: pravá strana f(t, y) (``make_rhs``).
        P0: počáteční populace [–].
        t_eval: časy, ve kterých se vrátí řešení (interval je [t_eval[0], t_eval[-1]]);
            None = body podle vlastní volby kroku řešiče na intervalu [0, t_end], každý
            krok doplněný o 3 body interpolace jako výstup ode45 (Refine = 4).
        ref: metoda, tolerance a největší krok řešiče.
        t_end: konec intervalu, je-li t_eval None.

    Vrací:
        Časy t [roky] a populaci P(t) [–].
    """
    if t_eval is None:
        if t_end is None:
            raise ValueError("Bez t_eval je nutné zadat t_end.")
        span = (0.0, float(t_end))
    else:
        span = (float(t_eval[0]), float(t_eval[-1]))
    max_step = ref.max_step if ref.max_step > 0 else np.inf
    sol = solve_ivp(f, span, [P0], method=ref.method, t_eval=t_eval, rtol=ref.rtol,
                    atol=ref.atol, max_step=max_step, dense_output=t_eval is None)
    if not sol.success:
        raise RuntimeError(f"Řešič solve_ivp selhal: {sol.message}")
    if t_eval is not None:
        return sol.t, sol.y[0]
    fractions = np.arange(ODE45_REFINE) / ODE45_REFINE
    t_out = np.append((sol.t[:-1, None] + np.diff(sol.t)[:, None] * fractions).ravel(),
                      sol.t[-1])
    return t_out, sol.sol(t_out)[0]
