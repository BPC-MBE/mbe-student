"""Fáze cvičení 6; spouští je ``main.py`` v pořadí podle zadání.

Každá fáze si spočítá, co potřebuje, a nedokončený úkol (``NotImplementedError``)
ukončí jen tuto fázi nebo její část. Simulace modelů jsou výjimkou: nedokončený vlastní
integrátor nebo divergenci ``solve_ivp`` fáze vypíše a pokračuje s tím, co už funguje
(např. vykreslí řešení ``solve_ivp``, i když ``integrators.py`` ještě není doplněný).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np
import sympy as sp

from .automaton import (CITY_NAMES, NOT_REACHED, AutomatonRun, Rules, make_layout,
                        simulate_automaton)
from .config import AppConfig, AutomatonConfig, ReferenceConfig
from .model import (infection_equilibria, reproduction_numbers, seirs_equilibrium,
                    sir_final_size, sir_peak, sir_phase_curve, sir_rhs, sirs_eigenvalues,
                    sirs_equilibrium)
from .plotting import (fmt_g, plot_automaton_cities, plot_automaton_snapshots,
                       plot_automaton_statistics, plot_model, plot_phase_plane,
                       plot_seasonal)
from .solver import (DivergenceError, ModelSpec, beta_of, extinction_times, load_integrator,
                     seasonal_spec, seirs_rates, seirs_spec, simulate, simulate_reference,
                     sir_spec, sirs_spec, solver_steps)

METHOD_LABELS = {"euler": "Eulerova metoda", "rk2": "Rungeova-Kuttova metoda 2. řádu",
                 "rk4": "Rungeova-Kuttova metoda 4. řádu"}
SHORT_LABELS = {"euler": "Euler", "rk2": "RK2", "rk4": "RK4"}
# Součet stavů (počet osob) zachovávají všechny Rungeovy-Kuttovy metody přesně (lineární
# invariant) až na zaokrouhlení; odchylka větší než tento podíl N (nebo největší složky
# stavu, je-li větší) znamená chybu v pravé straně modelu.
CONSERVATION_RTOL = 1e-9
PHASE_POINTS = 400        # počet bodů přesné křivky ve fázové rovině
BETA_STEP = 0.01          # krok vzorkování β(t) pro výpis [den]
BETA_PLOT_STEP = 0.5      # krok vzorkování β(t) pro graf [den]

Result = TypeVar("Result")
Series = tuple[np.ndarray, np.ndarray]


# Řešení solve_ivp je přesná reference (meze os a divergence v grafech, D77, D78) jen
# s omezeným krokem a tolerancí nejvýše jako v zadání (Simulink: RelTol 1e-3, MaxStep).
# Bez omezení kroku sezónní model diverguje (experiment reference_no_max_step).
REFERENCE_MAX_RTOL = 1e-3


def accurate_reference(ref: ReferenceConfig) -> bool:
    """True, je-li řešení solve_ivp s konfigurací ``ref`` přesnou referencí: omezený krok
    (``max_step`` > 0) a ``rtol`` nejvýše ``REFERENCE_MAX_RTOL``."""
    return ref.max_step > 0 and ref.rtol <= REFERENCE_MAX_RTOL


def describe_reference(ref: ReferenceConfig) -> str:
    """Vrátí popis nastavení solve_ivp pro výpis (metoda, tolerance, největší krok)."""
    text = f"{ref.method}, rtol = {ref.rtol:g}, atol = {ref.atol:g}"
    return text + (f", max_step = {ref.max_step:g} dne" if ref.max_step > 0 else "")


def attempt(func: Callable[[], Result], printed: set[str]) -> Result | None:
    """Vrátí výsledek funkce; nedokončený úkol vypíše (každou hlášku jednou) a vrátí None."""
    try:
        return func()
    except NotImplementedError as exc:
        message = str(exc)
        if message not in printed:
            printed.add(message)
            print(message)
        return None


def report(message: str, printed: set[str]) -> None:
    """Vypíše hlášku, pokud ještě vypsána nebyla."""
    if message not in printed:
        printed.add(message)
        print(message)


@dataclass
class ModelRun:
    """Výsledky simulace jednoho modelu vlastním integrátorem a funkcí solve_ivp."""

    numerical: Series | None      # (t, y) vlastním integrátorem
    reference: Series | None      # (t, y) funkcí solve_ivp (při divergenci jen část s I ≥ 0)
    diverged_at: float | None     # čas zastavení divergujícího řešení solve_ivp [den]
    raw: Series | None = None     # celé spočtené řešení solve_ivp (i divergující)


def check_solution(label: str, spec: ModelSpec, t: np.ndarray, y: np.ndarray) -> list[str]:
    """Vrátí upozornění na nefyzikální řešení: neplatné hodnoty, záporný počet nakažených
    (I < 0) a změnu celkového počtu osob (součet stavů má být konstantní)."""
    messages = []
    if not np.all(np.isfinite(y)):
        bad = int(np.flatnonzero(~np.all(np.isfinite(y), axis=1))[0])
        return [f"Upozornění: {label}: řešení má od t = {t[bad]:.4g} dne nekonečné nebo "
                "neplatné hodnoty (diverguje)."]
    infective = y[:, spec.states.index("I")]
    negative = np.flatnonzero(infective < 0)
    if negative.size:
        messages.append(
            f"Upozornění: {label}: počet nakažených je záporný od t = {t[negative[0]]:.4g} "
            f"dne (nejmenší I = {float(infective.min()):.3g} osob); řešení je nepřesné.")
    n0 = float(np.sum(spec.y0))
    drift = float(np.max(np.abs(np.sum(y, axis=1) - n0)))
    if drift > CONSERVATION_RTOL * max(n0, float(np.max(np.abs(y))), 1.0):
        messages.append(
            f"Upozornění: {label}: celkový počet osob se mění (nejvíce o {drift:.3g} osob); "
            "součet derivací v pravé straně modelu má být nulový (epidemic/model.py).")
    return messages


def run_model(spec: ModelSpec, cfg: AppConfig, printed: set[str]) -> ModelRun:
    """Simuluje model vlastním integrátorem a funkcí solve_ivp; vypíše, co nejde spočítat,
    a upozornění z ``check_solution``.

    Diverguje-li řešení solve_ivp, vrátí jeho část do prvního záporného počtu nakažených
    (nebo do zastavení, zůstane-li I nezáporné) a čas zastavení.
    """
    numerical = attempt(lambda: simulate(load_integrator(cfg.solver.method), spec,
                                         cfg.solver.h), printed)
    diverged_at = None
    try:
        reference = attempt(lambda: simulate_reference(spec, cfg.reference), printed)
    except DivergenceError as exc:
        report(str(exc), printed)
        t, y = exc.t, exc.y
        negative = np.flatnonzero(y[:, spec.states.index("I")] < 0)
        stop = int(negative[0]) if negative.size else len(t)
        reference, diverged_at = (t[:stop], y[:stop]), float(t[-1])
        for message in check_solution("solve_ivp", spec, exc.t, exc.y):
            report(message, printed)
        raw = (t, y)
    else:
        raw = reference
    for label, series in ((f"{SHORT_LABELS[cfg.solver.method]}, h = {cfg.solver.h:g} dne",
                           numerical),
                          ("solve_ivp", reference if diverged_at is None else None)):
        if series is not None:
            for message in check_solution(label, spec, *series):
                report(message, printed)
    return ModelRun(numerical, reference, diverged_at, raw)


def numerical_label(cfg: AppConfig) -> str:
    """Popisek řešení vlastním integrátorem do legendy grafu."""
    return f"{SHORT_LABELS[cfg.solver.method]}, h = {fmt_g(cfg.solver.h)} dne"


def reference_label(cfg: AppConfig, run: ModelRun) -> str:
    """Popisek řešení solve_ivp do legendy grafu (u divergujícího řešení i čas)."""
    text = cfg.reference.method
    if run.diverged_at is not None and run.reference is not None and len(run.reference[0]):
        text += f", do t = {fmt_g(float(run.reference[0][-1]), 3)} dne, pak diverguje"
    return text


def solutions(run: ModelRun, cfg: AppConfig) -> list[tuple[str, str, Series]]:
    """Vrátí trojice (popis, krátký popis, řešení) pro výpis: vlastní integrátor
    a solve_ivp (divergující řešení solve_ivp se nevypisuje)."""
    items = []
    if run.numerical is not None:
        items.append((f"{METHOD_LABELS[cfg.solver.method]}, h = {cfg.solver.h:g} dne",
                      SHORT_LABELS[cfg.solver.method], run.numerical))
    if run.reference is not None and run.diverged_at is None:
        items.append((f"solve_ivp ({describe_reference(cfg.reference)})", "solve_ivp",
                      run.reference))
    return items


def fmt_state(spec: ModelSpec, y: np.ndarray) -> str:
    """Vrátí text stavu, např. „S = 19.117, I = 0.044, R = 743.839“."""
    return ", ".join(f"{name} = {value:.4f}" for name, value in zip(spec.states, y))


def print_end_states(spec: ModelSpec, run: ModelRun, cfg: AppConfig) -> None:
    """Vypíše počet bodů, maximum nakažených a stav v čase t_end pro obě řešení."""
    k = spec.states.index("I")
    for title, _, (t, y) in solutions(run, cfg):
        i_max = int(np.argmax(y[:, k]))
        print(f"{title}: {len(t)} bodů; maximum I = {y[i_max, k]:.4f} osob v t = "
              f"{t[i_max]:.4g} dne")
        print(f"  stav v t = {t[-1]:g} dne: {fmt_state(spec, y[-1])}")


def print_reproduction(r: float, a: float, y0: np.ndarray, printed: set[str]) -> None:
    """Vypíše reprodukční čísla R0 a R_e(0) (úkol 3) a jejich význam."""
    numbers = attempt(lambda: reproduction_numbers(r, a, y0), printed)
    if numbers is None:
        return
    basic, effective = numbers
    print(f"Základní reprodukční číslo R0 = r·N/a = {basic:.6f}, efektivní reprodukční "
          f"číslo R_e(0) = r·S(0)/a = {effective:.6f}")
    if effective > 1:
        print("  R_e(0) > 1: počet nakažených na začátku roste (dI/dt(0) > 0), epidemie nastane.")
    else:
        print("  R_e(0) ≤ 1: počet nakažených od začátku klesá (dI/dt(0) ≤ 0), epidemie "
              "nenastane.")
    if basic > 1:
        print(f"  Kritický podíl imunních pro kolektivní imunitu 1 − 1/R0 = {1 - 1 / basic:.6f}")


def phase_sir(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 1: model SIR (úkol 1; model v Simulinku mbe_cv06_SIRmodel)."""
    m = cfg.sir
    spec = sir_spec(m)
    n = float(np.sum(spec.y0))
    print("== Model SIR ==")
    print("dS/dt = −r·S·I,  dI/dt = r·S·I − a·I,  dR/dt = a·I")
    print(f"Parametry: r = {m.r:g} osoba^-1·den^-1 (β = r·N = {m.r * n:.4g} den^-1), "
          f"a = {m.a:g} den^-1 (střední doba nemoci 1/a = {1 / m.a:.4g} dne); "
          f"{fmt_state(spec, spec.y0)}, N = {n:g}")
    printed: set[str] = set()
    run = run_model(spec, cfg, printed)
    print_end_states(spec, run, cfg)
    s_peak, i_peak = sir_peak(m.r, m.a, spec.y0)
    s_inf = sir_final_size(m.r, m.a, spec.y0)
    print(f"První integrál I + S − (a/r)·ln S = konst.: maximum I = {i_peak:.4f} osob při "
          f"S = {s_peak:.4f}; po skončení epidemie S∞ = {s_inf:.4f} osob (nákazu prodělá "
          f"{spec.y0[0] - s_inf + spec.y0[1]:.4f} osob)")
    for _, short, (t, y) in solutions(run, cfg):
        print(f"  {short}: odchylka maxima I od prvního integrálu "
              f"{abs(float(np.max(y[:, 1])) - i_peak):.3g} osob")
    plot_model(cfg.plotting, out_dir, "sir", spec.title, spec.states, run.numerical,
               run.reference, numerical_label(cfg), reference_label(cfg, run),
               accurate_reference(cfg.reference))


EQUILIBRIUM_PROBES = ((0.00218, 0.44), (0.003, 0.2))   # (r, a) pro kontrolu dosazením
FREE_VALUES = (300.0, 20.0)     # hodnoty S, I, které řešení nechává volné [osoby]


def sir_infection_rate(s: float, i: float, r: float, a: float) -> float:
    """Vrátí dI/dt modelu SIR ze studentovy pravé strany ``sir_rhs`` (R se neuplatní)."""
    return float(np.asarray(sir_rhs(0.0, np.array([s, i, 0.0]), r, a), dtype=float)[1])


def check_equilibria(solutions_: object, S: sp.Symbol, I: sp.Symbol, r: sp.Symbol,
                     a: sp.Symbol, rate: Callable[[float, float, float, float], float]
                     ) -> list[dict[sp.Symbol, sp.Expr]]:
    """Ověří výsledek ``infection_equilibria``: seznam slovníků a každé řešení dosazené
    do ``rate`` (dI/dt jako funkce S, I, r, a) dá nulu pro dvě sady parametrů (r, a);
    jinak vyvolá hlášku ``Úkol:``. Ve fázi 2 je ``rate`` pravá strana ``sir_rhs`` z úkolu 1,
    proto hlášky odkazují i na ni."""
    message = ("Úkol: Funkce infection_equilibria nevrací seznam řešení rovnice dI/dt = 0 "
               "ve tvaru slovníků, např. [{I: 0}, …]. Opravte ji (epidemic/model.py).")
    wrong = ("Úkol: Řešení z funkce infection_equilibria po dosazení nesplňují dI/dt = 0. "
             "Kontrola dosazuje do pravé strany sir_rhs z úkolu 1: ověřte nejprve úkol 1, "
             "poté opravte infection_equilibria (epidemic/model.py).")
    missing = ("Úkol: Řešení z funkce infection_equilibria nelze ověřit, protože kontrola "
               "dosazuje do pravé strany sir_rhs z úkolu 1, která zatím není doplněna. "
               "Doplňte nejprve sir_rhs (epidemic/model.py).")
    if (not isinstance(solutions_, list) or not solutions_
            or not all(isinstance(s, dict) and s for s in solutions_)):
        raise NotImplementedError(message)
    for solution in solutions_:
        for r_value, a_value in EQUILIBRIUM_PROBES:
            values = {S: FREE_VALUES[0], I: FREE_VALUES[1], r: r_value, a: a_value}
            try:
                state = [float(sp.sympify(solution.get(x, x)).subs(values)) for x in (S, I)]
            except (TypeError, ValueError, sp.SympifyError):
                raise NotImplementedError(message) from None
            try:
                value = rate(state[0], state[1], r_value, a_value)
            except NotImplementedError:
                raise NotImplementedError(missing) from None
            if abs(value) > 1e-9 * (1.0 + abs(state[0] * state[1])):
                raise NotImplementedError(wrong)
    return solutions_


def phase_sir_analysis(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 2: rovnovážné stavy, prahová hodnota a reprodukční čísla modelu SIR (úkoly 2
    a 3), trajektorie ve fázové rovině S–I."""
    m = cfg.sir
    y0 = np.array(m.y0, dtype=float)
    print("\n== Model SIR: rovnovážné stavy a prahová hodnota ==")
    printed: set[str] = set()
    S, I, r, a = sp.symbols("S I r a")
    found = attempt(lambda: check_equilibria(infection_equilibria(S, I, r, a), S, I, r, a,
                                             sir_infection_rate), printed)
    threshold = None        # prahová hodnota z řešení úkolu 2 (rovnováha s danou hodnotou S)
    if found is not None:
        text = "; ".join(", ".join(f"{k} = {v}" for k, v in s.items()) for s in found)
        print(f"dI/dt = r·S·I − a·I = 0 (sympy): {text}")
        values = {r: m.r, a: m.a}
        numeric = "; ".join(", ".join(f"{k} = {float(sp.sympify(v).subs(values)):.4f}"
                                      for k, v in s.items()) for s in found)
        print(f"  po dosazení r = {m.r:g}, a = {m.a:g}: {numeric}")
        for solution in found:
            if S in solution and I not in solution:
                threshold = float(sp.sympify(solution[S]).subs(values))
                print(f"Prahová hodnota a/r = {threshold:.4f} osob: pro S > a/r počet "
                      "nakažených roste, pro S < a/r klesá.")
    print_reproduction(m.r, m.a, y0, printed)
    n = float(np.sum(y0))
    i0 = float(y0[1])
    curves = []
    print("Trajektorie ve fázové rovině (přesné křivky z prvního integrálu):")
    for s0 in m.phase_s0:
        start = np.array([s0, i0, max(n - s0 - i0, 0.0)])
        s_inf = sir_final_size(m.r, m.a, start)
        s = np.linspace(s_inf, s0, PHASE_POINTS)
        i = np.maximum(sir_phase_curve(s, m.r, m.a, start), 0.0)
        s_peak, i_peak = sir_peak(m.r, m.a, start)
        print(f"  S(0) = {s0:g}: maximum I = {i_peak:.4f} osob, S∞ = {s_inf:.4f} osob")
        curves.append((s0, s, i))
    plot_phase_plane(cfg.plotting, out_dir, curves, threshold)


def guides_for(states: tuple[str, ...], values: np.ndarray, n: float) -> dict[str, float]:
    """Vrátí pomocné čáry rovnovážného stavu s popisy; blízké hodnoty (do 2 % N) sloučí
    do jedné čáry, aby se popisy nepřekrývaly."""
    guides: dict[str, float] = {}
    order = np.argsort(values)
    group: list[int] = []
    for k in [*order, None]:
        if group and (k is None or values[k] - values[group[0]] > 0.02 * n):
            label = " ≈ ".join(f"{states[j]}*" for j in group)
            mean = float(np.mean(values[group]))
            guides[f"{label} = {fmt_g(mean, 5)}"] = mean
            group = []
        if k is not None:
            group.append(int(k))
    return guides


def phase_sirs(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 3: model SIRS s konstantním přenosem (úkol 4; mbe_cv06_SIRSmodel, větev
    „SIRS“)."""
    m = cfg.sirs
    spec = sirs_spec(m)
    b = 1.0 / m.immunity_days
    n = float(np.sum(spec.y0))
    print("\n== Model SIRS ==")
    print("dS/dt = −r·S·I + b·R,  dI/dt = r·S·I − a·I,  dR/dt = a·I − b·R")
    print(f"Parametry: r = {m.r:g} osoba^-1·den^-1, a = {m.a:g} den^-1, b = 1/B = "
          f"1/{m.immunity_days:g} = {b:.6g} den^-1; {fmt_state(spec, spec.y0)}")
    printed: set[str] = set()
    run = run_model(spec, cfg, printed)
    print_end_states(spec, run, cfg)
    guides: dict[str, float] = {}
    eq = sirs_equilibrium(m.r, m.a, b, n)
    if eq[1] > 0:           # endemický stav existuje (I* > 0)
        lam = sirs_eigenvalues(m.r, m.a, b, n)
        print(f"Endemický rovnovážný stav: {fmt_state(spec, eq)}")
        line = (f"Vlastní čísla linearizace: {lam[0].real:.6f} ± {abs(lam[0].imag):.6f}i "
                "den^-1")
        if abs(lam[0].imag) > 0:
            line += (f"; tlumené oscilace s periodou 2π/|Im λ| = "
                     f"{2 * np.pi / abs(lam[0].imag):.4g} dne")
        print(line)
        for _, short, (t, y) in solutions(run, cfg):
            print(f"  {short}: odchylka stavu v t = {t[-1]:g} dne od "
                  f"rovnováhy {float(np.max(np.abs(y[-1] - eq))):.3g} osob")
        guides = guides_for(spec.states, eq, n)
    else:
        print("Endemický rovnovážný stav neexistuje (I* ≤ 0, pod prahem): nákaza vymizí.")
    plot_model(cfg.plotting, out_dir, "sirs", spec.title, spec.states, run.numerical,
               run.reference, numerical_label(cfg), reference_label(cfg, run),
               accurate_reference(cfg.reference), guides=guides,
               detail_end=min(365.0, m.t_end) if m.t_end > 365.0 else None)


def checked_beta(beta_fn: Callable[[np.ndarray], object], t: np.ndarray) -> np.ndarray:
    """Vypočte β(t) funkcí ``seasonal_transmission`` pro pole časů t a ověří výsledek:
    pole tvaru t bez záporných hodnot."""
    try:
        values = beta_fn(t)
    except (ValueError, TypeError) as exc:      # např. vestavěná funkce max() s polem
        raise NotImplementedError(
            "Úkol: Funkce seasonal_transmission selhala pro pole časů t "
            f"({type(exc).__name__}: {exc}). Výpočet musí pracovat s celým polem po prvcích; "
            "vestavěné funkce max a min pracují jen s jednotlivými čísly. Opravte ji "
            "(epidemic/model.py).") from exc
    beta = np.asarray(values, dtype=float) if values is not None else None
    if beta is None or beta.shape != t.shape or np.any(beta < 0) or not np.all(
            np.isfinite(beta)):
        raise NotImplementedError(
            "Úkol: Funkce seasonal_transmission nevrací pro pole časů t pole stejného tvaru "
            "s nezápornými hodnotami (saturace nulou). Opravte ji (epidemic/model.py).")
    return beta


def yearly_maxima(t: np.ndarray, infective: np.ndarray, period: float) -> list[tuple[float, float]]:
    """Vrátí pro každý celý rok (periodu) maximum počtu nakažených a jeho čas od začátku
    roku [(I_max, t)]."""
    result = []
    for year in range(int(np.floor(t[-1] / period + 1e-9))):
        mask = (t >= year * period) & (t <= (year + 1) * period)
        if np.any(mask):
            k = int(np.argmax(infective[mask]))
            result.append((float(infective[mask][k]), float(t[mask][k] - year * period)))
    return result


def print_negative_step(raw: Series, beta: Callable[[np.ndarray], np.ndarray],
                        a: float) -> None:
    """Vypíše délky kroků řešiče solve_ivp v úseku β(t) = 0 a krok, po kterém je počet
    nakažených poprvé záporný (experiment reference_no_max_step; výstup bez skoků stavu,
    délky kroků se čtou z bodů kroků řešiče ``solver_steps``)."""
    t, y = solver_steps(*raw)
    steps = np.diff(t)
    zero = np.asarray(beta(t[:-1])) == 0
    first = int(np.flatnonzero(y[:, 1] < 0)[0])
    if np.any(zero):
        print(f"Kroky solve_ivp v úseku β(t) = 0: {np.count_nonzero(zero)} kroků délky "
              f"{steps[zero].min():.3g} až {steps[zero].max():.3g} dne")
    if first > 0:
        h = steps[first - 1]
        print(f"I < 0 poprvé po kroku z t = {t[first - 1]:.4g} na {t[first]:.4g} dne: délka "
              f"kroku {h:.4g} dne, a·h = {a * h:.3g}; I = {y[first - 1, 1]:.3g} → "
              f"{y[first, 1]:.3g} osob")


def phase_sirs_seasonal(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 4: model SIRS se sezónním přenosem β(t) (úkol 5; mbe_cv06_SIRSmodel, větev
    „SIRS – opakované“)."""
    m = cfg.seasonal
    spec = seasonal_spec(m)
    print("\n== Model SIRS se sezónním přenosem ==")
    print("β(t) = max(0; bias − amplitude·sin(2π·t/T + φ)),  dS/dt = −β(t)·S·I + b·R, …")
    print(f"Parametry: amplitude = {m.amplitude:g}, bias = {m.bias:g} osoba^-1·den^-1, "
          f"T = {m.period:g} dne, φ = {m.phase:.6g} rad; a = {m.a:g} den^-1, b = "
          f"1/{m.immunity_days:g} den^-1; {fmt_state(spec, spec.y0)}")
    printed: set[str] = set()
    beta_fn = beta_of(m)
    t_fine = np.arange(0.0, m.period, BETA_STEP)
    beta_year = attempt(lambda: checked_beta(beta_fn, t_fine), printed)
    if beta_year is None:
        return
    zero_days = np.count_nonzero(beta_year == 0) * BETA_STEP
    print(f"β(t): největší {beta_year.max():.6g}, průměr za rok {beta_year.mean():.6g} "
          f"osoba^-1·den^-1; β(t) = 0 (saturace) po dobu {zero_days:.4g} dne v roce")
    ext = spec.extinction
    if ext is not None and ext.threshold > 0:
        print(f"Práh vymření: klesne-li od t = {ext.start:g} dne počet nakažených pod práh "
              f"I = {ext.threshold:g}, zbylí nakažení přejdou do R (I = 0).")
    if ext is not None and ext.import_day >= 0:
        print(f"Zavlečení: každý rok v den {ext.import_day:g} přejdou nakažení zvenčí ze "
              f"skupiny S do I (počet zavlečených {ext.import_count:g}).")
    run = run_model(spec, cfg, printed)
    if run.raw is not None and np.any(run.raw[1][:, 1] < 0):
        print_negative_step(run.raw, beta_fn, m.a)
    print_end_states(spec, run, cfg)
    for _, short, (t, y) in solutions(run, cfg):
        if ext is not None:
            times = extinction_times(spec, t, y)
            print(f"  {short}: vymření (I = 0) v t = "
                  + (", ".join(f"{v:.1f}" for v in times) if times.size else "–") + " dne")
        k = int(np.argmin(y[:, 1]))
        if y[k, 1] > 0:
            print(f"  {short}: nejmenší I = {y[k, 1]:.4g} osob v t = {t[k]:.4g} dne "
                  "(model počítá s neceločíselnými osobami)")
        maxima = yearly_maxima(t, y[:, 1], m.period)
        if maxima:
            print("    maxima I v jednotlivých letech [osoby (den roku)]: "
                  + ", ".join(f"{v:.2f} ({d:.0f})" for v, d in maxima))
    t_plot = np.arange(0.0, m.t_end + BETA_PLOT_STEP / 2, BETA_PLOT_STEP)
    plot_seasonal(cfg.plotting, out_dir, t_plot, np.asarray(beta_fn(t_plot)), run.numerical,
                  run.reference, numerical_label(cfg), reference_label(cfg, run),
                  accurate_reference(cfg.reference) and run.diverged_at is None)


def phase_seirs(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 5: model SEIRS bez demografie (úkol 6; mbe_cv06_SEIRmodel bez úmrtnosti, D79)."""
    m = cfg.seirs
    spec = seirs_spec(m)
    g, a, b = seirs_rates(m)
    n = float(np.sum(spec.y0))
    print("\n== Model SEIRS (bez demografie) ==")
    print("dS/dt = b·R − r·S·I,  dE/dt = r·S·I − g·E,  dI/dt = g·E − a·I,  dR/dt = a·I − b·R")
    print(f"Parametry (ilustrační): r = {m.r:g} osoba^-1·den^-1, g = 1/{m.incubation_days:g}, "
          f"a = 1/{m.infectious_days:g}, b = 1/{m.immunity_days:g} den^-1; "
          f"{fmt_state(spec, spec.y0)}")
    printed: set[str] = set()
    print_reproduction(m.r, a, spec.y0, printed)
    run = run_model(spec, cfg, printed)
    print_end_states(spec, run, cfg)
    guides: dict[str, float] = {}
    eq = seirs_equilibrium(m.r, g, a, b, n)
    if eq[2] > 0:           # endemický stav existuje (I* > 0)
        print(f"Endemický rovnovážný stav: {fmt_state(spec, eq)}")
        for _, short, (t, y) in solutions(run, cfg):
            print(f"  {short}: odchylka stavu v t = {t[-1]:g} dne od "
                  f"rovnováhy {float(np.max(np.abs(y[-1] - eq))):.3g} osob")
        guides = guides_for(spec.states, eq, n)
    else:
        print("Endemický rovnovážný stav neexistuje (I* ≤ 0, pod prahem): nákaza vymizí.")
    plot_model(cfg.plotting, out_dir, "seirs", spec.title, spec.states, run.numerical,
               run.reference, numerical_label(cfg), reference_label(cfg, run),
               accurate_reference(cfg.reference), guides=guides)


def automaton_rules(au: AutomatonConfig, closure: bool, cure: bool) -> Rules:
    """Vrátí pravidla automatu z konfigurace; ``closure`` a ``cure`` zapnou opatření."""
    return Rules(p_infect=au.p_infect, p_train=au.p_train, train=au.train,
                 infectious_steps=au.infectious_steps, immunity_steps=au.immunity_steps,
                 close_step=au.close_step if closure else -1,
                 close_threshold=au.close_threshold if closure else 0.0,
                 cure_step=au.cure_step if cure else -1,
                 cure_infectious_steps=au.cure_infectious_steps,
                 vaccination_rate=au.vaccination_rate)


def scenarios_of(au: AutomatonConfig) -> list[tuple[str, bool, bool]]:
    """Scénáře statistiky: (název, uzavření, lék)."""
    return [("bez opatření", False, False), ("uzavření", True, False), ("lék", False, True)]


def describe_run(run: AutomatonRun) -> str:
    """Vrátí text s kroky zasažení měst, koncem epidemie a počtem nakažených."""
    reached = ", ".join(f"{name} v kroku {run.reached[name]}"
                        if run.reached[name] != NOT_REACHED else f"{name} nezasaženo"
                        for name in CITY_NAMES)
    total, population = run.ever_infected["celkem"], run.population["celkem"]
    end = (f"skončila v kroku {run.ended_at}" if run.ended_at < len(run.counts["A"]) - 1
           or not np.any(run.counts["A"][-1, 1] + run.counts["B"][-1, 1]
                         + run.counts["C"][-1, 1]) else "trvá i v posledním kroku")
    closed = (f"; silnice a vlak uzavřeny v kroku {run.closed_at}"
              if run.closed_at != NOT_REACHED else "")
    return (f"nákaza zasáhla {reached}; {end}{closed}; nákazu prodělalo {total} z "
            f"{population} osob ({100 * total / population:.1f} %)")


def phase_automaton(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 6: rozšiřující úkol, celulární automat šíření nákazy mezi městy A, B, C (D79)."""
    au = cfg.automaton
    layout = make_layout(au.rows, au.cols, {"A": tuple(au.city_a), "B": tuple(au.city_b),
                                            "C": tuple(au.city_c)}, au.road_width)
    print("\n== Celulární automat: šíření nákazy mezi městy (rozšiřující úkol) ==")
    print(f"Mřížka {au.rows} × {au.cols} buněk; hustota osob ve městech {au.density_city:g}, "
          f"mimo města {au.density_rural:g}; silnice A–B a B–C šířky {au.road_width}; "
          f"rychlovlak A–C: {'ano, p_vlak = ' + format(au.p_train, 'g') if au.train else 'ne'}")
    print(f"Pravidla: přenos od nakaženého souseda p = {au.p_infect:g} za krok, doba nemoci "
          f"{au.infectious_steps} kroků, imunita "
          f"{'trvalá' if au.immunity_steps == 0 else f'{au.immunity_steps} kroků'}")
    measures = []
    if au.closure:
        measures.append(f"uzavření silnic a vlaku v kroku {au.close_step}" if au.close_step >= 0
                        else "uzavření silnic a vlaku při podílu nakažených v některém městě "
                             f"nad {au.close_threshold:g}")
    if au.cure:
        measures.append(f"lék od kroku {au.cure_step} (doba nemoci {au.cure_infectious_steps} "
                        f"kroky, očkování {au.vaccination_rate:g} za krok)")
    print(f"Opatření v hlavním běhu: {', '.join(measures) if measures else 'žádná'}")
    rules = automaton_rules(au, au.closure, au.cure)
    run = simulate_automaton(layout, rules, au.density_city, au.density_rural,
                             tuple(au.start_cell), au.initial_infected, au.steps, au.seed,
                             tuple(au.snapshots))
    print("Osob ve městech: " + ", ".join(f"{name} {run.population[name]}"
                                          for name in CITY_NAMES)
          + f"; celkem včetně okolí a silnic {run.population['celkem']}")
    print(f"Seed {au.seed}: {describe_run(run)}")
    last = min(au.steps, run.ended_at + 5)
    plot_automaton_snapshots(cfg.plotting, out_dir, layout, run.snapshots, au.train,
                             run.closed_at, rules.cure_step)
    plot_automaton_cities(cfg.plotting, out_dir, run.counts, last, run.closed_at,
                          rules.cure_step)
    seeds = range(au.seed, au.seed + au.statistics_runs)
    print(f"Statistika přes {au.statistics_runs} běhů (seed {seeds[0]} až {seeds[-1]}):")
    print(f"  {'scénář':<14} {'zasaženo B':>10} {'zasaženo C':>10} {'medián kroku C':>14} "
          f"{'nakaženo [%]':>12}")
    stats = []
    for label, closure, cure in scenarios_of(au):
        scenario_rules = automaton_rules(au, closure, cure)
        reached_b, reached_c, attack = [], [], []
        for seed in seeds:
            one = simulate_automaton(layout, scenario_rules, au.density_city,
                                     au.density_rural, tuple(au.start_cell),
                                     au.initial_infected, au.steps, seed)
            reached_b.append(one.reached["B"])
            reached_c.append(one.reached["C"])
            attack.append(one.ever_infected["celkem"] / one.population["celkem"])
        rc, ac = np.array(reached_c), np.array(attack)
        hit = rc[rc != NOT_REACHED]
        median = f"{np.median(hit):.1f}" if hit.size else "–"
        print(f"  {label:<14} {np.count_nonzero(np.array(reached_b) != NOT_REACHED):>10} "
              f"{hit.size:>10} {median:>14} {100 * ac.mean():>12.1f}")
        stats.append((label, rc, ac))
    plot_automaton_statistics(cfg.plotting, out_dir, stats, au.steps)


PHASES = (phase_sir, phase_sir_analysis, phase_sirs, phase_sirs_seasonal, phase_seirs,
          phase_automaton)
