"""Model ochlazování tělesa: pravá strana ODR, analytické a symbolické řešení.

Newtonův zákon ochlazování (prezentace cvičení 1, s. 9):

    dτ(t)/dt = −k·(τ(t) − τp),   τ(0) = τ0,

kde τ je teplota tělesa [°C], τp teplota okolí [°C] a k rychlostní konstanta [h^-1].
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import sympy as sp

# Symboly symbolického řešení (sympy porovnává symboly podle názvu).
T, K, TAU0, TAU_P = sp.symbols("t k tau_0 tau_p")


def cooling_rhs(t: float, y: np.ndarray, k: float, tau_p: float) -> np.ndarray:
    """Vrátí pravou stranu modelu ochlazování dτ/dt = −k·(τ − τp).

    Parametry:
        t: čas [h] (pravá strana na čase přímo nezávisí, podpis odpovídá integrátorům).
        y: stav, 1-D pole s jedním prvkem τ [°C].
        k: rychlostní konstanta [h^-1].
        tau_p: teplota okolí [°C].

    Vrací:
        Derivaci dτ/dt [°C/h] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že pro τ = τp je derivace nulová (rovnovážný stav).
    # assert  Ověřte, že funkce počítá správně i se vstupy mimo předpoklad zadání (τ < τp: ohřev).
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu modelu ochlazování (cooling/model.py).")


def analytical_solution(t: np.ndarray, tau0: float, tau_p: float, k: float) -> np.ndarray:
    """Vrátí analytické řešení τ(t) = τp + (τ0 − τp)·exp(−k·t) (prezentace, s. 10).

    Parametry:
        t: časy [h].
        tau0: počáteční teplota τ(0) [°C].
        tau_p: teplota okolí [°C].
        k: rychlostní konstanta [h^-1].

    Vrací:
        Teploty τ(t) [°C] ve stejném tvaru jako t.
    """
    # assert  Ověřte, že v čase t = 0 vrací funkce τ0.
    raise NotImplementedError("Úkol: Doplňte analytické řešení modelu (cooling/model.py).")


def symbolic_solution() -> sp.Expr:
    """Vrátí symbolické řešení τ(t) rovnice dτ/dt = −k·(τ − τp) s podmínkou τ(0) = τ0.

    Použijte symboly ``T``, ``K``, ``TAU0`` a ``TAU_P`` z tohoto modulu, neznámou funkci
    ``sp.Function("tau")``, rovnici ``sp.Eq`` a funkci ``sp.dsolve`` s parametrem ``ics``
    (počáteční podmínka). Vraťte pravou stranu řešení (atribut ``rhs``), tedy výraz v T.
    Odpovídá příkazům ``syms``, ``diff`` a ``dsolve`` Symbolic Toolboxu v MATLABu.
    """
    # assert  Ověřte, že výsledek po dosazení T = 0 je roven TAU0.
    raise NotImplementedError(
        "Úkol: Doplňte symbolické řešení funkcí sympy.dsolve (cooling/model.py).")


def symbolic_to_function(expr: sp.Expr) -> Callable[..., np.ndarray]:
    """Převede symbolický výraz na funkci f(t, tau0, tau_p, k) pro pole numpy.

    Odpovídá funkci ``matlabFunction`` v MATLABu.
    """
    return sp.lambdify((T, TAU0, TAU_P, K), expr, modules="numpy")
