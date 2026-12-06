"""Epidemiologické modely: pravé strany ODR modelů SIR, SIRS a SEIRS, sezónní přenos,
rovnovážné stavy, reprodukční čísla a vztahy odvozené z prvního integrálu modelu SIR.

Značení podle prezentace cvičení 6 a přednášky 8 (Epidemiologické modely): S náchylní
(susceptible), E nakažení v inkubační době (exposed), I nakažení a infekční (infective),
R vyřazení (removed: uzdravení s imunitou, zemřelí). Počty jsou v osobách, čas ve dnech.
Parametry: r koeficient přenosu [osoba^-1·den^-1], a rychlost uzdravení nebo úmrtí
[den^-1], b = 1/B rychlost ztráty imunity [den^-1] (B doba trvání imunity), g = 1/G
rychlost přechodu z inkubační doby [den^-1] (G inkubační doba). V literatuře se přenos
často zapisuje β·S·I/N; při konstantním počtu osob N platí β = r·N [den^-1].
"""

from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.optimize import brentq


def sir_rhs(t: float, y: np.ndarray, r: float, a: float) -> np.ndarray:
    """Vrátí pravou stranu modelu SIR (prezentace cvičení 6, s. 7).

    dS/dt = −r·S·I
    dI/dt = r·S·I − a·I
    dR/dt = a·I

    Parametry:
        t: čas [den] (pravá strana na čase přímo nezávisí).
        y: stav, 1-D pole [S, I, R] [osoby].
        r: koeficient přenosu nákazy [osoba^-1·den^-1].
        a: rychlost uzdravení nebo úmrtí [den^-1].

    Vrací:
        Derivace [dS/dt, dI/dt, dR/dt] [osoby/den] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že součet derivací je nulový (počet osob S + I + R se nemění).
    raise NotImplementedError("Úkol: Doplňte pravou stranu modelu SIR (epidemic/model.py).")


def infection_equilibria(S: sp.Symbol, I: sp.Symbol, r: sp.Symbol,
                         a: sp.Symbol) -> list[dict[sp.Symbol, sp.Expr]]:
    """Vrátí řešení rovnice dI/dt = 0 modelu SIR (rovnovážné stavy infekční skupiny).

    dI/dt = r·S·I − a·I = 0

    Rovnice se řeší funkcí ``sympy.solve`` zvlášť vzhledem k I a vzhledem k S; každé
    řešení se zapíše jako slovník, např. {I: 0}.

    Parametry:
        S, I: symboly počtu náchylných a nakažených (``sympy.Symbol``).
        r, a: symboly parametrů modelu.

    Vrací:
        Seznam řešení; každé řešení je slovník {symbol: výraz} (např. {I: 0}).
    """
    # assert  Ověřte, že dosazení každého řešení do r·S·I − a·I dá nulu.
    # assert  Ověřte, že řešení jsou dvě: bez nakažených a S rovné prahové hodnotě.
    raise NotImplementedError(
        "Úkol: Doplňte rovnovážné stavy rovnice pro infekční skupinu (epidemic/model.py).")


def reproduction_numbers(r: float, a: float, y0: np.ndarray) -> tuple[float, float]:
    """Vrátí základní reprodukční číslo R0 a efektivní reprodukční číslo R_e(0).

    R0 = r·N/a, kde N je součet všech složek počátečního stavu (celá populace);
    R_e(0) = r·S(0)/a, kde S(0) je první složka počátečního stavu (náchylní).

    R0 platí pro plně náchylnou populaci (přednáška 8). Podmínka ze slidu cvičení
    dI/dt(0) < 0, tj. r·S(0)/a < 1, je podmínka na R_e(0).

    Parametry:
        r: koeficient přenosu [osoba^-1·den^-1].
        a: rychlost uzdravení nebo úmrtí [den^-1].
        y0: počáteční stav [S(0), …] [osoby]; náchylní jsou první složka.

    Vrací:
        Dvojici (R0, R_e(0)), obě čísla bezrozměrná.
    """
    # assert  Ověřte, že R_e(0) ≤ R0 a že se rovnají, jsou-li na začátku všichni náchylní.
    # assert  Ověřte, že N zahrnuje všechny složky stavu, i R(0) > 0 (herd_immunity_72).
    raise NotImplementedError(
        "Úkol: Doplňte výpočet reprodukčních čísel R0 a R_e(0) (epidemic/model.py).")


def sirs_rhs(t: float, y: np.ndarray, r: float, a: float, b: float) -> np.ndarray:
    """Vrátí pravou stranu modelu SIRS (prezentace cvičení 6, s. 9).

    dS/dt = −r·S·I + b·R
    dI/dt = r·S·I − a·I
    dR/dt = a·I − b·R

    Parametry:
        t: čas [den] (pravá strana na čase přímo nezávisí).
        y: stav, 1-D pole [S, I, R] [osoby].
        r: koeficient přenosu nákazy [osoba^-1·den^-1].
        a: rychlost uzdravení nebo úmrtí [den^-1].
        b: rychlost ztráty imunity b = 1/B [den^-1] (B doba trvání imunity).

    Vrací:
        Derivace [dS/dt, dI/dt, dR/dt] [osoby/den] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že pro b = 0 dává stejný výsledek jako sir_rhs.
    # assert  Ověřte, že součet derivací je nulový.
    raise NotImplementedError("Úkol: Doplňte pravou stranu modelu SIRS (epidemic/model.py).")


def seasonal_transmission(t: float | np.ndarray, amplitude: float, bias: float,
                          period: float, phase: float) -> float | np.ndarray:
    """Vrátí sezónní koeficient přenosu β(t) modelu SIRS se sezónním výskytem.

    β(t) = max(0; bias − amplitude·sin(2π·t/period + phase))

    Tvar odpovídá modelu v Simulinku (bloky Sine Wave a Saturation): sinusovka by
    v části roku dala záporný přenos, saturace ho omezí nulou. S fází π/2 je
    β(t) = max(0; bias − amplitude·cos(2π·t/period)).

    Parametry:
        t: čas [den], číslo nebo pole numpy (funkce musí fungovat pro obojí; použijte
            funkce numpy, ne ``math`` ani vestavěnou funkci ``max``).
        amplitude: amplituda sinusovky [osoba^-1·den^-1].
        bias: posun (střední hodnota sinusovky) [osoba^-1·den^-1].
        period: perioda [den] (jeden rok).
        phase: fáze [rad].

    Vrací:
        β(t) [osoba^-1·den^-1] stejného tvaru jako t; nikdy záporné.
    """
    # assert  Ověřte, že β(t) není nikdy záporné a jeho maximum je bias + amplitude.
    # assert  Ověřte, že β(t + period) = β(t).
    raise NotImplementedError(
        "Úkol: Doplňte sezónní koeficient přenosu β(t) (epidemic/model.py).")


def seirs_rhs(t: float, y: np.ndarray, r: float, g: float, a: float,
              b: float) -> np.ndarray:
    """Vrátí pravou stranu modelu SEIRS bez demografie (bez porodů a úmrtí, N konstantní).

    dS/dt = b·R − r·S·I
    dE/dt = r·S·I − g·E
    dI/dt = g·E − a·I
    dR/dt = a·I − b·R

    Parametry:
        t: čas [den] (pravá strana na čase přímo nezávisí).
        y: stav, 1-D pole [S, E, I, R] [osoby].
        r: koeficient přenosu nákazy [osoba^-1·den^-1].
        g: rychlost přechodu z inkubační doby g = 1/G [den^-1].
        a: rychlost uzdravení nebo úmrtí [den^-1].
        b: rychlost ztráty imunity b = 1/B [den^-1].

    Vrací:
        Derivace [dS/dt, dE/dt, dI/dt, dR/dt] [osoby/den] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má čtyři složky a jejich součet je nulový.
    # assert  Ověřte, že nakažení v inkubační době (E) přímo nikoho nenakazí.
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu modelu SEIRS (epidemic/model.py).")


# ---------------------------------------------------------------------------------------
# Hotové vztahy (nejsou úkolem): první integrál modelu SIR a rovnovážné stavy.
# ---------------------------------------------------------------------------------------

def sir_peak(r: float, a: float, y0: np.ndarray) -> tuple[float, float]:
    """Vrátí počet náchylných a nakažených v maximu epidemie modelu SIR.

    Model SIR má první integrál I + S − (a/r)·ln S = konst. (přednáška 8). Počet
    nakažených je největší, když dI/dt = 0, tj. při S = a/r; z prvního integrálu
    I_max = I(0) + S(0) − a/r + (a/r)·ln(a/(r·S(0))). Je-li S(0) ≤ a/r, počet nakažených
    od začátku klesá a maximum je I(0).

    Vrací:
        Dvojici (S v maximu, I_max) [osoby].
    """
    s0, i0 = float(y0[0]), float(y0[1])
    threshold = a / r
    if s0 <= threshold:
        return s0, i0
    return threshold, i0 + s0 - threshold + threshold * float(np.log(threshold / s0))


def sir_phase_curve(s: np.ndarray, r: float, a: float, y0: np.ndarray) -> np.ndarray:
    """Vrátí počet nakažených I jako funkci počtu náchylných S na trajektorii modelu SIR.

    Z prvního integrálu: I(S) = I(0) + S(0) − S + (a/r)·ln(S/S(0)).
    """
    s = np.asarray(s, dtype=float)
    s0, i0 = float(y0[0]), float(y0[1])
    return i0 + s0 - s + a / r * np.log(s / s0)


def sir_final_size(r: float, a: float, y0: np.ndarray) -> float:
    """Vrátí počet náchylných S∞ po skončení epidemie modelu SIR (t → ∞).

    S∞ je kořen rovnice I(S) = 0 (``sir_phase_curve``) v intervalu (0; min(S(0), a/r)),
    tj. S∞ − (a/r)·ln S∞ = I(0) + S(0) − (a/r)·ln S(0); hledá se funkcí ``brentq``.
    Bez nakažených (I(0) = 0) je počáteční stav rovnovážný a S∞ = S(0).
    """
    if float(y0[1]) <= 0:
        return float(y0[0])
    upper = min(float(y0[0]), a / r)               # I(upper) > 0
    lower = upper
    while sir_phase_curve(lower, r, a, y0) >= 0:   # I(S) → −∞ pro S → 0
        lower /= 1e3
    return float(brentq(lambda s: float(sir_phase_curve(s, r, a, y0)), lower, upper,
                        xtol=1e-14, rtol=1e-15))


def sirs_equilibrium(r: float, a: float, b: float, n: float) -> np.ndarray:
    """Vrátí endemický rovnovážný stav modelu SIRS [S*, I*, R*] (existuje, je-li I* > 0).

    S* = a/r, I* = b·(N − a/r)/(a + b), R* = a·(N − a/r)/(a + b).
    """
    s = a / r
    i = b * (n - s) / (a + b)
    return np.array([s, i, a * (n - s) / (a + b)])


def seirs_equilibrium(r: float, g: float, a: float, b: float, n: float) -> np.ndarray:
    """Vrátí endemický rovnovážný stav modelu SEIRS bez demografie [S*, E*, I*, R*].

    V rovnováze jsou všechny toky stejné: r·S*·I* = g·E* = a·I* = b·R*, odtud S* = a/r,
    E* = (a/g)·I*, R* = (a/b)·I* a I* = (N − a/r)/(1 + a/g + a/b).
    """
    s = a / r
    i = (n - s) / (1.0 + a / g + a / b)
    return np.array([s, a / g * i, i, a / b * i])


def sirs_eigenvalues(r: float, a: float, b: float, n: float) -> np.ndarray:
    """Vrátí vlastní čísla linearizace modelu SIRS v endemické rovnováze [den^-1].

    Stav se redukuje na (S, I) dosazením R = N − S − I. Komplexní vlastní čísla znamenají
    tlumené oscilace s periodou 2π/|Im λ|.
    """
    s, i, _ = sirs_equilibrium(r, a, b, n)
    jacobian = np.array([[-r * i - b, -r * s - b],
                         [r * i, r * s - a]])
    return np.linalg.eigvals(jacobian)
