"""Modely vícedruhových populací: pravé strany ODR modelu dravec–kořist a trojdruhového
modelu, rovnovážné stavy, Jacobiho matice a stabilita.

Model dravec–kořist podle Lotky a Volterry (prezentace cvičení 3, s. 7–8):

    dP(t)/dt = r·P(t) − a·P(t)·Q(t),
    dQ(t)/dt = a·b·P(t)·Q(t) − s·Q(t),

kde P je četnost populace kořisti, Q četnost populace dravce, r rychlost růstu kořisti,
a pravděpodobnost ulovení, b účinnost přeměny úlovku na nové dravce a s koeficient úbytku
dravce. Trojdruhový model tráva–ovce–vlk (s. 11–12) přidává potravu kořisti T.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

# Stavové proměnné a parametry pro symbolické výpočty (sympy porovnává symboly podle názvu
# a předpokladů). Parametry jsou kladné jako v zadání (s. 8), stavové proměnné bez omezení.
SYM_T, SYM_P, SYM_Q = sp.symbols("T P Q")
SYM_r, SYM_a, SYM_b, SYM_s, SYM_d, SYM_e, SYM_R, SYM_c, SYM_K = sp.symbols(
    "r a b s d e R c K", positive=True)

# Tolerance, pod kterou se reálná část vlastního čísla považuje za nulu (zaokrouhlení).
EIG_ZERO_RTOL = 1e-12


def lotka_volterra_rhs(t: float, y: np.ndarray, r: float, a: float, b: float,
                       s: float) -> np.ndarray:
    """Vrátí pravou stranu modelu dravec–kořist (Lotka–Volterra).

    dP/dt = r·P − a·P·Q
    dQ/dt = a·b·P·Q − s·Q

    Parametry:
        t: čas [roky] (pravá strana na čase přímo nezávisí, podpis odpovídá integrátorům).
        y: stav, 1-D pole [P, Q] (kořist, dravec) [–].
        r: rychlost růstu kořisti [roky^-1].
        a: pravděpodobnost ulovení [roky^-1].
        b: účinnost přeměny úlovku na nové dravce [–].
        s: koeficient úbytku dravce [roky^-1].

    Vrací:
        Derivace [dP/dt, dQ/dt] [roky^-1] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že v rovnovážném stavu P = s/(a·b), Q = r/a jsou obě derivace nulové.
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu modelu dravec–kořist (predator_prey/model.py).")


def three_species_rhs(t: float, y: np.ndarray, variant: str, a: float, b: float, d: float,
                      e: float, s: float, R: float, c: float, K: float) -> np.ndarray:
    """Vrátí pravou stranu trojdruhového modelu tráva–ovce–vlk (prezentace, s. 12).

    Tráva, varianta a):  dT/dt = R − d·T·P
    Tráva, varianta b):  dT/dt = c·(1 − T/K) − d·T·P
    Kořist (ovce):       dP/dt = d·e·T·P − a·P·Q
    Dravec (vlk):        dQ/dt = a·b·P·Q − s·Q

    Parametry:
        t: čas [roky] (pravá strana na čase přímo nezávisí).
        y: stav, 1-D pole [T, P, Q] (tráva, ovce, vlci) [–].
        variant: "a" (absolutní přírůstek trávy R) nebo "b" (přírůstek s kapacitou K).
        a: pravděpodobnost ulovení ovce vlkem [roky^-1].
        b: účinnost přeměny úlovku na nové vlky [–].
        d: rychlost spásání trávy ovcemi [roky^-1].
        e: účinnost přeměny spasené trávy na nové ovce [–].
        s: koeficient úbytku vlků [roky^-1].
        R: přírůstek trávy ve variantě a) [roky^-1] (ve variantě b se nepoužije).
        c: přírůstek trávy ve variantě b) [roky^-1] (ve variantě a se nepoužije).
        K: kapacita prostředí pro trávu ve variantě b) [–] (ve variantě a se nepoužije).

    Vrací:
        Derivace [dT/dt, dP/dt, dQ/dt] [roky^-1] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že varianty a) a b) se liší jen v rovnici pro trávu.
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu trojdruhového modelu (predator_prey/model.py).")


def lotka_volterra_symbolic() -> list[sp.Expr]:
    """Vrátí pravé strany modelu dravec–kořist jako výrazy sympy (stavy SYM_P, SYM_Q)."""
    return [SYM_r * SYM_P - SYM_a * SYM_P * SYM_Q,
            SYM_a * SYM_b * SYM_P * SYM_Q - SYM_s * SYM_Q]


def three_species_symbolic(variant: str) -> list[sp.Expr]:
    """Vrátí pravé strany trojdruhového modelu jako výrazy sympy (stavy SYM_T, SYM_P, SYM_Q)."""
    grass = SYM_R if variant == "a" else SYM_c * (1 - SYM_T / SYM_K)
    return [grass - SYM_d * SYM_T * SYM_P,
            SYM_d * SYM_e * SYM_T * SYM_P - SYM_a * SYM_P * SYM_Q,
            SYM_a * SYM_b * SYM_P * SYM_Q - SYM_s * SYM_Q]


def equilibria(rhs: list[sp.Expr], states: list[sp.Symbol]) -> list[dict[sp.Symbol, sp.Expr]]:
    """Vrátí rovnovážné stavy modelu dx/dt = rhs(x) se stavovými proměnnými ``states``.

    Rovnovážný stav je řešení soustavy rovnic rhs(x) = 0, tj. všechny derivace jsou nulové
    (prezentace, s. 9). Pro model dravec–kořist: P = 0, Q = 0 a P = s/(a·b), Q = r/a.

    Parametry:
        rhs: pravé strany modelu jako výrazy sympy (jedna rovnice na stavovou proměnnou).
        states: stavové proměnné (např. ``[SYM_P, SYM_Q]``) ve stejném pořadí jako rhs.

    Vrací:
        Seznam slovníků {stavová proměnná: hodnota}, jeden slovník na rovnovážný stav.
        Použijte funkci ``sp.solve`` s parametrem ``dict=True``.
    """
    # assert  Ověřte, že po dosazení každého stavu do všech rovnic rhs vychází nula.
    raise NotImplementedError(
        "Úkol: Doplňte výpočet rovnovážných stavů (predator_prey/model.py).")


def jacobian(rhs: list[sp.Expr], states: list[sp.Symbol]) -> sp.Matrix:
    """Vrátí Jacobiho matici J modelu dx/dt = rhs(x) (prezentace, s. 15).

    J[i, j] = ∂rhs_i / ∂x_j, tj. řádek i obsahuje derivace i-té rovnice podle všech
    stavových proměnných. Pro model dravec–kořist:

        J = [[r − a·Q,  −a·P],
             [a·b·Q,    a·b·P − s]]

    Parametry:
        rhs: pravé strany modelu jako výrazy sympy.
        states: stavové proměnné ve stejném pořadí jako rhs.

    Vrací:
        Čtvercovou matici sympy. Použijte ``sp.Matrix`` a metodu ``jacobian``, nebo
        funkci ``sp.diff`` pro jednotlivé prvky.
    """
    # assert  Ověřte, že matice je čtvercová s rozměrem len(states).
    raise NotImplementedError("Úkol: Doplňte Jacobiho matici (predator_prey/model.py).")


def eigenvalues(matrix: sp.Matrix, values: dict[sp.Symbol, float]) -> np.ndarray:
    """Vrátí vlastní čísla matice po dosazení číselných hodnot symbolů (komplexní pole)."""
    numeric = np.array(matrix.subs(values).evalf(), dtype=complex)
    return np.linalg.eigvals(numeric)


def classify_stability(eigs: np.ndarray) -> str:
    """Vrátí stabilitu rovnovážného stavu podle vlastních čísel Jacobiho matice.

    Podle přednášky 5 (Modely dvoudruhových populací): stabilní, mají-li všechna vlastní
    čísla zápornou reálnou část; nestabilní, má-li některé kladnou reálnou část; neutrální,
    jsou-li vlastní čísla ryze imaginární (oscilace, rotace ve fázovém prostoru). Nulové
    vlastní číslo bez kladných reálných částí je na mezi stability.
    """
    eigs = np.asarray(eigs, dtype=complex)
    tol = EIG_ZERO_RTOL * max(1.0, float(np.max(np.abs(eigs))))
    real = np.where(np.abs(eigs.real) <= tol, 0.0, eigs.real)
    if np.any(real > 0):
        return "nestabilní"
    if np.all(real < 0):
        return "stabilní"
    zero = eigs[real == 0]
    if np.all(np.abs(zero.imag) > tol):
        return "neutrální"
    return "na mezi stability"
