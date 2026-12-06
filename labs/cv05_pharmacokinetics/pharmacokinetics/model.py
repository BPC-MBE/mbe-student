"""Farmakokinetické modely: jednokompartmentový model (nitrožilní injekce, infúze,
opakovaná infúze) a dvoukompartmentový model sval → plazma (nitrosvalová injekce).

Jednokompartmentový model (prezentace cvičení 5, s. 13–14) popisuje koncentraci léčiva
v krevní plazmě c(t) [mg/l]:

    dc/dt = k0/Vd − ke·c,

kde k0 je rychlost přívodu léčiva [mg/h], Vd distribuční objem [l] a ke rychlostní
konstanta eliminace [h^-1]. Model sval → plazma (s. 15–16) přidává kompartment svalu,
odkud léčivo přestupuje do plazmy s rychlostní konstantou k12 [h^-1].

Čas je v hodinách. Funkce pracují s čísly i s poli numpy, pokud docstring neříká jinak.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

ML_PER_L = 1000.0
MINUTES_PER_HOUR = 60.0


def one_compartment_rhs(t: float, y: np.ndarray, rate: float, ke: float) -> np.ndarray:
    """Vrátí pravou stranu jednokompartmentového modelu (s. 14).

    dc/dt = u − ke·c,  u = k0/Vd

    Parametry:
        t: čas [h] (pravá strana na čase přímo nezávisí; přívod v čase t je parametr rate).
        y: stav, 1-D pole [c] (koncentrace v plazmě) [mg/l].
        rate: rychlost přívodu vztažená na distribuční objem u = k0/Vd v čase t [mg/(l·h)];
            0 = bez přívodu (eliminace po nitrožilní injekci).
        ke: rychlostní konstanta eliminace [h^-1].

    Vrací:
        Derivace [dc/dt] [mg/(l·h)] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že pro c = rate/ke je derivace nulová (ustálený stav).
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu jednokompartmentového modelu "
        "(pharmacokinetics/model.py).")


def bolus_concentration(t: float | np.ndarray, c0: float, ke: float) -> float | np.ndarray:
    """Vrátí analytické řešení po nitrožilní injekci (bolus, s. 18).

    c(t) = c0·e^(−ke·t)

    Parametry:
        t: čas [h], číslo nebo pole numpy.
        c0: počáteční koncentrace c(0) [mg/l].
        ke: rychlostní konstanta eliminace [h^-1].

    Vrací:
        Koncentrace c(t) [mg/l] stejného tvaru jako t.
    """
    # assert  Ověřte, že za biologický poločas eliminace ln 2/ke klesne c na polovinu.
    raise NotImplementedError(
        "Úkol: Doplňte analytické řešení po nitrožilní injekci (pharmacokinetics/model.py).")


def infusion_concentration(t: float | np.ndarray, rate: float,
                           ke: float) -> float | np.ndarray:
    """Vrátí analytické řešení při konstantní infúzi s c(0) = 0 (s. 18).

    c(t) = u/ke·(1 − e^(−ke·t)),  u = k0/Vd

    Parametry:
        t: čas [h], číslo nebo pole numpy.
        rate: rychlost infúze vztažená na distribuční objem u = k0/Vd [mg/(l·h)].
        ke: rychlostní konstanta eliminace [h^-1].

    Vrací:
        Koncentrace c(t) [mg/l] stejného tvaru jako t.
    """
    # assert  Ověřte, že c(0) = 0 a že pro velké t se c blíží ustálené hodnotě u/ke.
    raise NotImplementedError(
        "Úkol: Doplňte analytické řešení při konstantní infúzi (pharmacokinetics/model.py).")


def elimination_constant(clearance: float, volume: float) -> float:
    """Vrátí rychlostní konstantu eliminace z clearance a distribučního objemu (s. 10).

    ke = CL/Vd,  CL [ml/min] se převede na [l/h]: CL·60/1000

    Parametry:
        clearance: clearance CL [ml/min].
        volume: distribuční objem Vd [l].

    Vrací:
        Rychlostní konstanta eliminace ke [h^-1].
    """
    # assert  Ověřte, že CL = 1000/60 ml/min (1 l/h) a Vd = 1 l dají ke = 1 h^-1.
    raise NotImplementedError(
        "Úkol: Doplňte výpočet rychlostní konstanty eliminace z clearance "
        "(pharmacokinetics/model.py).")


def half_life(ke: float) -> float:
    """Vrátí biologický poločas eliminace (s. 11).

    t½ = ln 2/ke ≈ 0,693/ke

    Parametry:
        ke: rychlostní konstanta eliminace [h^-1].

    Vrací:
        Poločas t½ [h].
    """
    # assert  Ověřte, že bolus_concentration(t½, c0, ke) = c0/2.
    raise NotImplementedError(
        "Úkol: Doplňte výpočet biologického poločasu eliminace (pharmacokinetics/model.py).")


def dosing_rate(t: float | np.ndarray, rate: float, infusion_time: float,
                interval: float) -> float | np.ndarray:
    """Vrátí rychlost přívodu při opakované infúzi (obdoba bloku Pulse Generator, s. 14).

    u(t) = rate,  je-li (t mod τ) < t_inf (infúze právě běží),
    u(t) = 0      jinak.

    Infúze začínají v časech 0, τ, 2τ, … a trvají t_inf.

    Parametry:
        t: čas [h], číslo nebo pole numpy.
        rate: rychlost infúze vztažená na distribuční objem u = k0/Vd [mg/(l·h)].
        infusion_time: doba infúze t_inf [h].
        interval: dávkovací interval τ [h].

    Vrací:
        Rychlost u(t) [mg/(l·h)] stejného tvaru jako t.
    """
    # assert  Ověřte, že u(0) = rate, u(t_inf) = 0 a u(τ) = rate.
    # assert  Ověřte, že integrál u(t) přes jeden interval je rate·t_inf (jedna dávka).
    raise NotImplementedError(
        "Úkol: Doplňte rychlost přívodu při opakované infúzi (pharmacokinetics/model.py).")


def auc_intervals(t: np.ndarray, c: np.ndarray, interval: float) -> np.ndarray:
    """Vrátí plochu pod křivkou (AUC) za každý celý dávkovací interval (s. 11).

    AUC_k = ∫ c(t) dt přes [k·τ, (k + 1)·τ], k = 0, 1, …,
    integrál lichoběžníkovou metodou z hodnot c v časech t.

    Parametry:
        t: časy (m,) [h], rostoucí, od 0; hranice intervalů k·τ jsou prvky pole t.
        c: koncentrace (m,) [mg/l] v časech t.
        interval: dávkovací interval τ [h].

    Vrací:
        Pole AUC_k [mg·h/l] pro všechny intervaly, které leží celé v [t[0], t[-1]].
    """
    # assert  Ověřte, že součet všech AUC_k je AUC celého pokrytého úseku [0, n·τ].
    # assert  Ověřte, že pro c = 1 je každá AUC_k rovna τ.
    raise NotImplementedError(
        "Úkol: Doplňte plochu pod křivkou po dávkovacích intervalech "
        "(pharmacokinetics/model.py).")


def im_rhs(t: float, y: np.ndarray, k12: float, ke: float) -> np.ndarray:
    """Vrátí pravou stranu modelu sval → plazma po nitrosvalové injekci (s. 16).

    dc_sv/dt = −k12·c_sv
    dc_pl/dt =  k12·c_sv − ke·c_pl

    Stavy jsou koncentrace vztažené na distribuční objem (jako v modelu v Simulinku):
    c_sv = M_sv/Vd (léčivo dosud ve svalu), c_pl = M_pl/Vd (léčivo v plazmě).

    Parametry:
        t: čas [h] (pravá strana na čase nezávisí).
        y: stav, 1-D pole [c_sv, c_pl].
        k12: rychlostní konstanta přestupu sval → plazma [h^-1].
        ke: rychlostní konstanta eliminace z plazmy [h^-1].

    Vrací:
        Derivace [dc_sv/dt, dc_pl/dt] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že součet derivací je −ke·c_pl (ze svalu léčivo jen přestupuje).
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu modelu sval → plazma (pharmacokinetics/model.py).")


def bateman_concentration(t: float | np.ndarray, c0: float, k12: float,
                          ke: float) -> float | np.ndarray:
    """Vrátí koncentraci v plazmě po nitrosvalové injekci (Batemanova rovnice, s. 18).

    c(t) = k12/(ke − k12)·c0·(e^(−k12·t) − e^(−ke·t)),  c0 = M_sv(0)/Vd,
    pro k12 = ke = k limitní tvar c(t) = c0·k·t·e^(−k·t).

    Parametry:
        t: čas [h], číslo nebo pole numpy.
        c0: dávka vztažená na distribuční objem M_sv(0)/Vd.
        k12: rychlostní konstanta přestupu sval → plazma [h^-1].
        ke: rychlostní konstanta eliminace [h^-1].

    Vrací:
        Koncentrace c(t) stejného tvaru jako t.
    """
    # assert  Ověřte, že c(0) = 0 a že záměna k12 ↔ ke s dávkou c0·k12/ke dá stejné c(t).
    # assert  Ověřte, že pro k12 → ke se výsledek blíží limitnímu tvaru.
    raise NotImplementedError(
        "Úkol: Doplňte Batemanovu rovnici (pharmacokinetics/model.py).")


def peak_time(k12: float, ke: float) -> float:
    """Vrátí čas maxima koncentrace v plazmě podle Batemanovy rovnice.

    t_max = ln(k12/ke)/(k12 − ke),  pro k12 = ke = k limitní tvar t_max = 1/k

    (derivace Batemanovy rovnice je v t_max nulová).

    Parametry:
        k12: rychlostní konstanta přestupu sval → plazma [h^-1].
        ke: rychlostní konstanta eliminace [h^-1].

    Vrací:
        Čas maxima t_max [h].
    """
    # assert  Ověřte, že výsledek se nezmění záměnou k12 a ke.
    raise NotImplementedError(
        "Úkol: Doplňte čas maxima koncentrace v plazmě (pharmacokinetics/model.py).")


def fit_parameters(t: np.ndarray, c: np.ndarray,
                   initial: tuple[float, float, float]) -> tuple[float, float, float]:
    """Odhadne parametry Batemanovy rovnice z naměřených koncentrací (rozšiřující úkol).

    Minimalizuje se součet čtverců logaritmů poměru modelu a dat

        S(c0, k12, ke) = Σ_i [ln c(t_i; c0, k12, ke) − ln c_i]²,

    kde c(t; c0, k12, ke) je Batemanova rovnice (``bateman_concentration``). Logaritmické
    kritérium dává stejnou váhu relativní odchylce v maximu i v klesající části.
    Odhadují se logaritmy parametrů, takže parametry zůstanou kladné
    (``scipy.optimize.least_squares``).

    Parametry:
        t: časy měření (n,) [h], n ≥ 3.
        c: naměřené koncentrace (n,), kladné.
        initial: počáteční odhad (c0, k12, ke).

    Vrací:
        Odhad (c0, k12, ke). Kterou ze dvou větví (k12 > ke, nebo flip-flop k12 < ke)
        řešič najde, závisí na počátečním odhadu.
    """
    # assert  Ověřte, že pro data vypočtená Batemanovou rovnicí vrátí zadané parametry.
    raise NotImplementedError(
        "Úkol: Doplňte odhad parametrů Batemanovy rovnice (pharmacokinetics/model.py).")
