"""Modely kardiovaskulárního systému Windkessel: průtok krve z levé komory Q(t), pravé
strany ODR dvouprvkového, tříprvkového a čtyřprvkového modelu, tlak v aortě, tepový
a minutový objem, průtok se zpětným tokem při uzavírání aortální chlopně a pravá strana
dvoubuněčného (celulárního) modelu.

Modely vycházejí z analogie s elektrickými obvody (prezentace cvičení 4, s. 6–11): tlak P
odpovídá napětí, průtok Q proudu, průtočný odpor R elektrickému odporu, poddajnost C
kapacitě a inertance L indukčnosti. Srdce (levá komora) je zdroj průtoku Q(t).

Funkce modelu pracují v jednotkách simulace: čas v sekundách, tlak v mmHg, průtok v l/s,
odpor v mmHg·s/l, poddajnost v l/mmHg, inertance v mmHg·s²/l a tepová frekvence v s^-1.
Hodnoty ze zadání (minuty) převádí ``windkessel/solver.py`` (funkce ``model_params``).
"""

from __future__ import annotations

import numpy as np


def flow_rate(t: float | np.ndarray, q_max: float, heart_rate: float) -> float | np.ndarray:
    """Vrátí průtok krve z levé komory Q(t): kladnou půlvlnu sinusovky (s. 10).

    Q(t) = Qm·sin(2π·TF·t), je-li sinus kladný (systola),
    Q(t) = 0 jinak (diastola).

    Parametry:
        t: čas [s], číslo nebo pole numpy (funkce musí fungovat pro obojí; použijte
            funkce numpy, ne ``math`` ani vestavěnou funkci ``max``).
        q_max: amplituda průtoku Qm [l/s].
        heart_rate: tepová frekvence TF [s^-1] (perioda srdečního cyklu je 1/TF).

    Vrací:
        Průtok Q(t) [l/s] stejného tvaru jako t.
    """
    # assert  Ověřte, že Q(t) není nikdy záporný a jeho maximum je q_max.
    # assert  Ověřte, že ve druhé polovině každé periody 1/TF je Q(t) = 0.
    raise NotImplementedError("Úkol: Doplňte průtok krve Q(t) (windkessel/model.py).")


def wk2_rhs(t: float, y: np.ndarray, q: float, R: float, C: float) -> np.ndarray:
    """Vrátí pravou stranu dvouprvkového modelu Windkessel (2WK, s. 10).

    dP/dt = −1/(R·C)·P + Q/C

    Stejnou rovnici má tříprvkový model pro tlak P2 na kondenzátoru (s. 11).

    Parametry:
        t: čas [s] (pravá strana na čase přímo nezávisí; průtok v čase t je parametr q).
        y: stav, 1-D pole [P] (tlak v aortě) [mmHg].
        q: průtok Q(t) z levé komory v čase t [l/s].
        R: periferní odpor [mmHg·s/l].
        C: poddajnost [l/mmHg].

    Vrací:
        Derivace [dP/dt] [mmHg/s] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že pro Q = 0 tlak exponenciálně klesá s časovou konstantou R·C.
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu dvouprvkového modelu (windkessel/model.py).")


def wk3_pressure(p2: np.ndarray, q: np.ndarray, R1: float) -> np.ndarray:
    """Vrátí tlak v aortě P tříprvkového modelu Windkessel (3WK, s. 11).

    P = P2 + R1·Q

    Parametry:
        p2: tlak na kondenzátoru P2 [mmHg] (stav modelu), pole.
        q: průtok Q z levé komory ve stejných časech [l/s], pole.
        R1: odpor R1 [mmHg·s/l].

    Vrací:
        Tlak P [mmHg] jako pole stejného tvaru jako p2.
    """
    # assert  Ověřte, že pro Q = 0 (diastola) je P = P2.
    raise NotImplementedError(
        "Úkol: Doplňte tlak v aortě tříprvkového modelu (windkessel/model.py).")


def wk4_rhs(t: float, y: np.ndarray, q: float, R: float, C: float, R1: float,
            L: float) -> np.ndarray:
    """Vrátí pravou stranu čtyřprvkového modelu Windkessel (4WK, inertance L paralelně s R1).

    dP2/dt = −1/(R·C)·P2 + Q/C
    dQL/dt = R1/L·(Q − QL)

    Odpor R1 a inertance L jsou zapojené paralelně a mají stejný tlakový spád
    P1 = R1·(Q − QL) = L·dQL/dt; QL je průtok inertancí.

    Parametry:
        t: čas [s] (pravá strana na čase přímo nezávisí; průtok v čase t je parametr q).
        y: stav, 1-D pole [P2, QL] (tlak na kondenzátoru [mmHg], průtok inertancí [l/s]).
        q: průtok Q(t) z levé komory v čase t [l/s].
        R: periferní odpor [mmHg·s/l].
        C: poddajnost [l/mmHg].
        R1: odpor R1 [mmHg·s/l].
        L: inertance [mmHg·s²/l].

    Vrací:
        Derivace [dP2/dt, dQL/dt] [mmHg/s, l/s²] jako pole stejného tvaru jako y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že rovnice pro P2 je stejná jako u dvouprvkového modelu.
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu čtyřprvkového modelu (windkessel/model.py).")


def wk4_pressure(p2: np.ndarray, q_l: np.ndarray, q: np.ndarray, R1: float) -> np.ndarray:
    """Vrátí tlak v aortě P čtyřprvkového modelu Windkessel.

    P = P2 + R1·(Q − QL)

    Parametry:
        p2: tlak na kondenzátoru P2 [mmHg] (stav modelu), pole.
        q_l: průtok inertancí QL [l/s] (stav modelu), pole.
        q: průtok Q z levé komory ve stejných časech [l/s], pole.
        R1: odpor R1 [mmHg·s/l].

    Vrací:
        Tlak P [mmHg] jako pole stejného tvaru jako p2.
    """
    # assert  Ověřte, že pro QL = 0 je výsledek stejný jako u tříprvkového modelu.
    raise NotImplementedError(
        "Úkol: Doplňte tlak v aortě čtyřprvkového modelu (windkessel/model.py).")


def cumulative_volume(t: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Vrátí objem krve V(t) vypuzený do času t: integrál průtoku lichoběžníkovou metodou.

    V(t0) = 0,
    V(t[i]) = V(t[i−1]) + (t[i] − t[i−1])·(Q(t[i−1]) + Q(t[i]))/2.

    V Simulinku odpovídá bloku Integrator, na jehož vstup je připojen průtok Q (s. 12).

    Parametry:
        t: rostoucí časy [s], pole (m,); krok nemusí být stálý.
        q: průtok v časech t [l/s], pole (m,).

    Vrací:
        Objem V [l] v časech t, pole (m,), V[0] = 0.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako t a začíná nulou.
    # assert  Ověřte, že pro stálý průtok Q = c je V(t) = c·(t − t0).
    raise NotImplementedError(
        "Úkol: Doplňte integraci průtoku na objem krve (windkessel/model.py).")


def stroke_volume_analytic(q_max: float, heart_rate: float) -> float:
    """Vrátí tepový objem TO pro průtok ve tvaru kladné půlvlny sinusovky (s. 12).

    TO = ∫ Q(t) dt přes jednu periodu srdečního cyklu (od začátku systoly do začátku další
    systoly), kde Q(t) = Qm·sin(2π·TF·t) v systole a Q(t) = 0 v diastole. Integrál vyřešte
    analyticky a výsledek vyjádřete pomocí Qm a TF.

    Parametry:
        q_max: amplituda průtoku Qm (např. [l/min]).
        heart_rate: tepová frekvence TF ve stejné časové jednotce (např. [min^-1]).

    Vrací:
        Tepový objem TO [l] (při Qm v l/min a TF v min^-1, nebo Qm v l/s a TF v s^-1).
    """
    # assert  Ověřte, že pro Qm = 20 l/min a TF = 72 min^-1 vychází přibližně 88 ml.
    # assert  Ověřte, že TO je úměrný Qm a nepřímo úměrný TF.
    raise NotImplementedError(
        "Úkol: Doplňte analytický výpočet tepového objemu (windkessel/model.py).")


def regulated_amplitude(q_max: float, heart_rate: float, heart_rate_new: float) -> float:
    """Vrátí amplitudu průtoku Qm' po zvýšení tepové frekvence, se kterou se tepový objem
    nezmění (odpověď regulačních mechanismů, zadání d; D74).

    V modelu trvá systola polovinu periody, s rostoucí tepovou frekvencí se proto zkracuje
    a při stejné amplitudě tepový objem klesá. Vztah pro Qm' odvoďte z rovnosti tepových
    objemů TO(Qm, TF) = TO(Qm', TF'), kde TO je analytický tepový objem z úkolu 1 c
    (``stroke_volume_analytic``).

    Parametry:
        q_max: amplituda průtoku Qm před regulací (např. [l/min]).
        heart_rate: tepová frekvence TF před regulací (např. [min^-1]).
        heart_rate_new: tepová frekvence TF' po regulaci (stejná jednotka jako TF).

    Vrací:
        Amplituda Qm' ve stejné jednotce jako q_max.
    """
    # assert  Ověřte, že pro Qm = 20 l/min a TF = 72 → 100 min^-1 vychází 27,78 l/min.
    # assert  Ověřte, že stroke_volume_analytic(Qm', TF') = stroke_volume_analytic(Qm, TF).
    raise NotImplementedError(
        "Úkol: Doplňte amplitudu průtoku po regulaci (windkessel/model.py).")


def flow_rate_backflow(t: float | np.ndarray, q_max: float, heart_rate: float, q_back: float,
                       duration: float) -> float | np.ndarray:
    """Vrátí průtok Q(t) s krátkým zpětným tokem při uzavírání aortální chlopně (rozšiřující
    úkol 7).

    V systole je průtok stejný jako ve funkci ``flow_rate``. Po konci systoly (čas od
    začátku periody τ = t mod T, T = 1/TF, v intervalu T/2 ≤ τ < T/2 + d) teče krev krátce
    zpět do levé komory:

        Q(t) = −Qb·sin(π·(τ − T/2)/d),

    jinak (zbytek diastoly) Q(t) = 0. Zpětný tok je záporná půlvlna sinusovky s amplitudou
    Qb a trváním d.

    Parametry:
        t: čas [s], číslo nebo pole numpy.
        q_max: amplituda průtoku v systole Qm [l/s].
        heart_rate: tepová frekvence TF [s^-1].
        q_back: amplituda zpětného toku Qb [l/s] (kladné číslo; průtok je záporný).
        duration: trvání zpětného toku d [s], 0 < d < T/2.

    Vrací:
        Průtok Q(t) [l/s] stejného tvaru jako t.
    """
    # assert  Ověřte, že v systole je výsledek stejný jako flow_rate(t, q_max, heart_rate).
    # assert  Ověřte, že nejmenší hodnota je −q_back v čase T/2 + d/2 a po T/2 + d je Q = 0.
    raise NotImplementedError("Úkol: Doplňte průtok se zpětným tokem (windkessel/model.py).")


def cell2_rhs(t: float, y: np.ndarray, q: float, C1: float, C2: float, R12: float,
              L: float, Rp: float) -> np.ndarray:
    """Vrátí pravou stranu dvoubuněčného (celulárního) modelu (rozšiřující úkol 8, D75).

    Buňka 1 (aorta se srdcem) má poddajnost C1 a tlak P1, do ní teče průtok Q(t) z levé
    komory. Buňky spojuje odpor R12 v sérii s inertancí L (průtok spojkou Q12). Buňka 2
    (periferie) má poddajnost C2, tlak P2 a odtok periferním odporem Rp:

        C1·dP1/dt  = Q − Q12
        L·dQ12/dt  = P1 − P2 − R12·Q12
        C2·dP2/dt  = Q12 − P2/Rp

    Parametry:
        t: čas [s] (pravá strana na čase přímo nezávisí; průtok v čase t je parametr q).
        y: stav, 1-D pole [P1, Q12, P2] (tlaky [mmHg], průtok spojkou [l/s]).
        q: průtok Q(t) z levé komory v čase t [l/s].
        C1, C2: poddajnosti buněk [l/mmHg].
        R12: odpor spojky [mmHg·s/l].
        L: inertance spojky [mmHg·s²/l].
        Rp: periferní odpor [mmHg·s/l].

    Vrací:
        Derivace [dP1/dt, dQ12/dt, dP2/dt] [mmHg/s, l/s², mmHg/s] jako pole tvaru y.
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    # assert  Ověřte, že v ustáleném stavu (Q = Q12 = P2/Rp) jsou všechny derivace nulové.
    raise NotImplementedError(
        "Úkol: Doplňte pravou stranu dvoubuněčného modelu (windkessel/model.py).")


def linear_response(t: np.ndarray, a: float, b: float, q_max: float, heart_rate: float,
                    x0: float = 0.0) -> np.ndarray:
    """Vrátí přesné (analytické) řešení rovnice dx/dt = −a·x + b·Q(t), x(0) = x0.

    Q(t) je kladná půlvlna sinusovky s amplitudou q_max a frekvencí heart_rate. Řešení se
    skládá po půlperiodách: v systole (Q = Qm·sin ωt, ω = 2π·TF) je

        x(t) = xp(t) + (x(t0) − xp(t0))·exp(−a·(t − t0)),
        xp(t) = b·Qm·(a·sin ωt − ω·cos ωt)/(a² + ω²),

    v diastole (Q = 0) exponenciála x(t) = x(t0)·exp(−a·(t − t0)), kde t0 je začátek
    půlperiody. Pro 2WK (a P2 tří- a čtyřprvkového modelu) je a = 1/(R·C), b = 1/C, pro
    průtok inertancí QL čtyřprvkového modelu a = b = R1/L.

    Parametry:
        t: časy [s] od 0, pole.
        a: převrácená časová konstanta [s^-1].
        b: zesílení vstupu.
        q_max: amplituda průtoku [l/s].
        heart_rate: tepová frekvence [s^-1].
        x0: počáteční hodnota x(0).

    Vrací:
        Hodnoty x(t), pole stejného tvaru jako t.
    """
    t = np.asarray(t, dtype=float)
    omega = 2 * np.pi * heart_rate
    half = 0.5 / heart_rate

    def particular(s: np.ndarray | float) -> np.ndarray | float:
        gain = b * q_max / (a * a + omega * omega)
        return gain * (a * np.sin(omega * s) - omega * np.cos(omega * s))

    pieces = int(np.ceil(float(np.max(t)) / half)) + 1 if t.size else 1
    start = np.empty(pieces + 1)  # x na začátku každé půlperiody
    start[0] = x0
    decay = np.exp(-a * half)
    for k in range(pieces):
        t0 = k * half
        if k % 2 == 0:  # systola
            start[k + 1] = particular(t0 + half) + (start[k] - particular(t0)) * decay
        else:           # diastola
            start[k + 1] = start[k] * decay
    k = np.clip(np.floor(t / half).astype(int), 0, pieces - 1)
    t0 = k * half
    systole = particular(t) + (start[k] - particular(t0)) * np.exp(-a * (t - t0))
    diastole = start[k] * np.exp(-a * (t - t0))
    return np.where(k % 2 == 0, systole, diastole)
