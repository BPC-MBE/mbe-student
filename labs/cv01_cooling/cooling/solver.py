"""Volání řešičů: vlastní integrátor (``integrators.py``) a referenční ``solve_ivp``.

Modul ``integrators`` se načítá až ve funkci ``load_integrator``. Nefunkční soubor
``integrators.py`` (např. se syntaktickou chybou) proto neznemožní načtení tohoto modulu,
spuštění ostatních fází ani testy úloh cvičení.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp

from .config import ModelConfig, ReferenceConfig
from .model import cooling_rhs

if TYPE_CHECKING:
    from integrators import Integrator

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


def simulate(integrator: Integrator, model: ModelConfig, t_end: float,
             h: float) -> tuple[np.ndarray, np.ndarray]:
    """Simuluje ochlazování zadaným integrátorem s krokem h na intervalu [0, t_end].

    Vrací:
        Časy t [h] a teploty τ(t) [°C] jako dvě 1-D pole stejné délky.
    """
    def f(t: float, y: np.ndarray) -> np.ndarray:
        return cooling_rhs(t, y, model.k, model.tau_p)

    t, y = integrator.solve(f, (0.0, t_end), np.array([model.tau0]), h)
    return t, y[:, 0]


def simulate_reference(model: ModelConfig, t_eval: np.ndarray | None, ref: ReferenceConfig,
                       t_end: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vyřeší model funkcí ``solve_ivp`` (obdoba ``ode45``).

    Parametry:
        model: parametry modelu a počáteční podmínka.
        t_eval: časy, ve kterých se vrátí řešení (interval je [t_eval[0], t_eval[-1]]);
            None = body podle vlastní volby kroku řešiče na intervalu [0, t_end], každý
            krok doplněný o 3 body interpolace jako výstup ode45 (Refine = 4).
        ref: metoda a tolerance řešiče.
        t_end: konec intervalu, je-li t_eval None.

    Vrací:
        Časy t [h] a teploty τ(t) [°C].
    """
    def f(t: float, y: np.ndarray) -> np.ndarray:
        return cooling_rhs(t, y, model.k, model.tau_p)

    if t_eval is None:
        if t_end is None:
            raise ValueError("Bez t_eval je nutné zadat t_end.")
        span = (0.0, float(t_end))
    else:
        span = (float(t_eval[0]), float(t_eval[-1]))
    sol = solve_ivp(f, span, [model.tau0], method=ref.method, t_eval=t_eval,
                    rtol=ref.rtol, atol=ref.atol, dense_output=t_eval is None)
    if not sol.success:
        raise RuntimeError(f"Řešič solve_ivp selhal: {sol.message}")
    if t_eval is not None:
        return sol.t, sol.y[0]
    fractions = np.arange(ODE45_REFINE) / ODE45_REFINE
    t_out = np.append((sol.t[:-1, None] + np.diff(sol.t)[:, None] * fractions).ravel(),
                      sol.t[-1])
    return t_out, sol.sol(t_out)[0]
