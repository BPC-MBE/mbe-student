"""Logistický model populace: pravá strana ODR, proměnná kapacita, analytické a symbolické
řešení, rovnovážné stavy a jejich stabilita.

Logistický model (prezentace cvičení 2, s. 10):

    dP(t)/dt = r·P(t)·(1 − P(t)/K),   P(0) = P0,

kde P je četnost populace [–], r rychlostní konstanta růstu [roky^-1] a K kapacita
prostředí [–]. Kapacita může být i funkcí času K(t) (s. 10 a 18 g). Malthusův model
(s. 7) je dP(t)/dt = r·P(t).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import sympy as sp

# Symboly symbolického řešení a rovnovážných stavů (sympy porovnává symboly podle názvu).
SYM_T, SYM_R, SYM_K, SYM_P0 = sp.symbols("t r K P_0")
SYM_P = sp.Symbol("P")  # stavová proměnná P jako symbol (rovnovážné stavy, stabilita)


def logistic_rhs(t: float, y: np.ndarray, r: float, K: float) -> np.ndarray:
    """Vrátí pravou stranu logistického modelu dP/dt = r·P·(1 − P/K).

    Parametry:
        t: čas [roky] (pravá strana na čase přímo nezávisí, podpis odpovídá integrátorům).
        y: stav, 1-D pole s jedním prvkem P [–].
        r: rychlostní konstanta růstu [roky^-1].
        K: kapacita prostředí [–] (v modelu s proměnnou kapacitou hodnota K(t) v čase t).

    Vrací:
        Derivaci dP/dt [roky^-1] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že pro P = 0 a pro P = K je derivace nulová (rovnovážné stavy).
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu logistického modelu (logistic/model.py).")


def capacity(t: float | np.ndarray, amplitude: float, frequency: float,
             bias: float) -> float | np.ndarray:
    """Vrátí proměnnou kapacitu prostředí K(t) = amplitude·sin(2π·frequency·t) + bias.

    Zadání s. 18 g: K(t) = 0,5·sin(2π·0,5·t) + 1.

    Parametry:
        t: čas [roky], číslo nebo pole.
        amplitude: amplituda [–].
        frequency: frekvence [roky^-1].
        bias: střední hodnota [–].

    Vrací:
        Kapacitu K(t) [–] ve stejném tvaru jako t.
    """
    # assert  Ověřte, že v čase t = 0 vrací funkce střední hodnotu bias.
    raise NotImplementedError(
        "Úkol: Doplňte proměnnou kapacitu prostředí K(t) (logistic/model.py).")


def analytical_solution(t: np.ndarray, P0: float, r: float, K: float) -> np.ndarray:
    """Vrátí analytické řešení logistického modelu (prezentace, s. 12).

    P(t) = K / ((K/P0 − 1)·exp(−r·t) + 1)

    Parametry:
        t: časy [roky].
        P0: počáteční populace P(0) [–], P0 > 0.
        r: rychlostní konstanta růstu [roky^-1].
        K: kapacita prostředí [–].

    Vrací:
        Populaci P(t) [–] ve stejném tvaru jako t.
    """
    # assert  Ověřte, že v čase t = 0 vrací funkce P0.
    # assert  Ověřte, že pro r > 0 a velké t se hodnota blíží K.
    raise NotImplementedError("Úkol: Doplňte analytické řešení modelu (logistic/model.py).")


def symbolic_solution() -> sp.Expr:
    """Vrátí symbolické řešení P(t) rovnice dP/dt = r·P·(1 − P/K) s podmínkou P(0) = P0.

    Použijte symboly ``SYM_T``, ``SYM_R``, ``SYM_K`` a ``SYM_P0`` z tohoto modulu, neznámou
    funkci ``sp.Function("P")``, rovnici ``sp.Eq`` a funkci ``sp.dsolve`` s parametrem
    ``ics`` (počáteční podmínka). Vraťte pravou stranu řešení (atribut ``rhs``), tedy výraz
    v ``SYM_T``. Odpovídá příkazům ``syms``, ``diff`` a ``dsolve`` Symbolic Toolboxu
    v MATLABu (``mbe_cv02_logisticky_2026.m``).
    """
    # assert  Ověřte, že výsledek po dosazení SYM_T = 0 je roven SYM_P0.
    raise NotImplementedError(
        "Úkol: Doplňte symbolické řešení funkcí sympy.dsolve (logistic/model.py).")


def symbolic_to_function(expr: sp.Expr) -> Callable[..., np.ndarray]:
    """Převede symbolický výraz na funkci f(t, P0, r, K) pro pole numpy.

    Odpovídá funkci ``matlabFunction`` v MATLABu.
    """
    return sp.lambdify((SYM_T, SYM_P0, SYM_R, SYM_K), expr, modules="numpy")


def equilibria(rhs: sp.Expr) -> list[tuple[sp.Expr, sp.Expr]]:
    """Vrátí rovnovážné stavy modelu dP/dt = rhs(P) a k nim hodnotu S pro posouzení stability.

    Postup podle prezentace (s. 13–15): rovnovážné stavy P* jsou řešení rovnice
    rhs(P) = 0; hodnota S = d(rhs)/dP v bodě P* (derivace pravé strany podle stavové
    proměnné, do které se dosadí rovnovážný stav) určuje stabilitu znaménkem.
    Pro logistický model: P* = 0 (S = r) a P* = K (S = −r).

    Parametry:
        rhs: pravá strana modelu jako výraz sympy ve stavové proměnné ``SYM_P``
            (a v parametrech, např. ``SYM_R``, ``SYM_K``).

    Vrací:
        Seznam dvojic (P*, S) seřazený podle pořadí řešení, které vrátí ``sp.solve``.
        Použijte funkce ``sp.solve``, ``sp.diff``, metodu ``subs`` a ``sp.simplify``.
    """
    # assert  Ověřte, že po dosazení každého P* do rhs vychází nula.
    raise NotImplementedError(
        "Úkol: Doplňte rovnovážné stavy a jejich stabilitu (logistic/model.py).")


def classify_stability(s_value: float) -> str:
    """Vrátí stabilitu rovnovážného stavu podle znaménka S (prezentace, s. 14).

    + nestabilní, − stabilní, 0 na mezi stability. (Komplexní S, tedy oscilace, u modelů
    jedné reálné proměnné nenastane.)
    """
    if s_value > 0:
        return "nestabilní"
    if s_value < 0:
        return "stabilní"
    return "na mezi stability"
