"""Fáze cvičení 2; spouští je ``main.py`` v pořadí podle zadání.

Každá fáze si spočítá, co potřebuje, a nedokončený úkol (``NotImplementedError``)
ukončí jen tuto fázi. Fáze srovnání metod jsou výjimkou: hlášku nedokončeného úkolu
vypíší a pokračují s tím, co už funguje (např. vykreslí Eulerovu metodu a analytické
řešení, i když RK4 ještě není doplněná). Fáze dostává konfiguraci a adresář výstupů běhu
(``output/<experiment>/``), do kterého ukládá grafy.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import sympy as sp

from .config import AppConfig, ReferenceConfig
from .model import (SYM_K, SYM_P, SYM_P0, SYM_R, SYM_T, analytical_solution, capacity,
                    classify_stability, equilibria, symbolic_solution, symbolic_to_function)
from .plotting import plot_comparison, plot_variable_capacity, year_unit
from .solver import load_integrator, make_rhs, simulate, simulate_reference

METHOD_LABELS = {"euler": "Eulerova metoda", "rk2": "Rungeova-Kuttova metoda 2. řádu",
                 "rk4": "Rungeova-Kuttova metoda 4. řádu"}
SHORT_LABELS = {"euler": "Euler", "rk2": "RK2", "rk4": "RK4"}

# Přesné řešení pro výpis odchylek u proměnné kapacity (model nemá analytické řešení)
# a pro rozpoznání divergence metod s pevným krokem v grafech (plotting.fit_axes).
PRECISE = ReferenceConfig(method="DOP853", rtol=1e-10, atol=1e-12, max_step=0.0)

# Pravé strany Malthusova (s. 7) a logistického modelu (s. 10) pro rovnovážné stavy.
MODELS = {
    "Malthusův model": SYM_R * SYM_P,
    "Logistický model": SYM_R * SYM_P * (1 - SYM_P / SYM_K),
}

Result = TypeVar("Result")


def fine_grid(t_end: float, h_plot: float) -> np.ndarray:
    """Vrátí rovnoměrnou mřížku na [0, t_end] s krokem nejvýše h_plot (pro vykreslení)."""
    n = max(1, math.ceil(t_end / h_plot - 1e-9))
    return np.linspace(0.0, t_end, n + 1)


def describe_reference(cfg: AppConfig) -> str:
    """Vrátí popis nastavení solve_ivp pro výpis (metoda, tolerance, největší krok)."""
    ref = cfg.reference
    text = f"{ref.method}, rtol = {ref.rtol:g}, atol = {ref.atol:g}"
    return text + (f", max_step = {ref.max_step:g}" if ref.max_step > 0 else "")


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


Series = tuple[np.ndarray, np.ndarray]


def run_methods(methods: list[str], f: Callable[[float, np.ndarray], np.ndarray], P0: float,
                t_end: float, h: float, printed: set[str]) -> dict[str, Series]:
    """Simuluje model vlastním integrátorem pro každou metodu; nedokončené metody vynechá.

    Přetečení při nestabilním výpočtu (příliš velký krok) neohlásí numpy varováním; výpis
    ho ukáže hodnotou, která není konečná (``fmt_value``).
    """
    numerical: dict[str, Series] = {}
    for method in methods:
        with np.errstate(over="ignore", invalid="ignore"):
            result = attempt(lambda: simulate(load_integrator(method), f, P0, t_end, h), printed)
        if result is not None:
            numerical[method] = result
    return numerical


def fmt_value(value: float) -> str:
    """Vrátí hodnotu populace pro výpis; nekonečnou nebo obrovskou hodnotu označí."""
    if not math.isfinite(value) or abs(value) > 1e6:
        return f"{value:.3g} (výpočet je s tímto krokem nestabilní)"
    return f"{value:.6f}"


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Vrátí největší absolutní rozdíl dvou polí (inf, není-li některá hodnota konečná)."""
    with np.errstate(over="ignore", invalid="ignore"):
        d = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return float(np.max(d)) if np.all(np.isfinite(d)) else math.inf


def checked_symbolic(expr: object) -> sp.Expr:
    """Ověří výsledek ``symbolic_solution``; častou chybu ohlásí hláškou ``Úkol:`` s návodem."""
    if isinstance(expr, sp.Equality):
        raise NotImplementedError(
            "Úkol: Funkce symbolic_solution vrací rovnici (Eq), ne výraz. Opravte ji: vraťte "
            "pravou stranu řešení, atribut rhs (logistic/model.py).")
    if not isinstance(expr, sp.Expr):
        raise NotImplementedError(
            f"Úkol: Funkce symbolic_solution vrací {type(expr).__name__}, ne výraz sympy. "
            "Opravte ji (logistic/model.py).")
    extra = expr.free_symbols - {SYM_T, SYM_R, SYM_K, SYM_P0}
    if extra:
        names = ", ".join(sorted(str(s) for s in extra))
        raise NotImplementedError(
            f"Úkol: Symbolické řešení obsahuje volnou konstantu nebo neznámý symbol ({names}). "
            "Opravte funkci symbolic_solution: zadejte počáteční podmínku P(0) = P0 parametrem "
            "ics funkce sp.dsolve a použijte symboly SYM_T, SYM_R, SYM_K a SYM_P0 "
            "(logistic/model.py).")
    return expr


def phase_symbolic(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 1: symbolické řešení (sympy) a jeho shoda s analytickým řešením."""
    print("== Symbolické řešení (sympy) ==")
    expr = checked_symbolic(symbolic_solution())
    simplified = sp.simplify(expr)  # simplify(PPa) v MATLABu
    print(f"P(t) = {expr}")
    print(f"Po úpravě (sp.simplify): P(t) = {simplified}")
    m = cfg.model
    t = fine_grid(cfg.time.t_end, cfg.analytical.h_plot)
    p_sym = np.broadcast_to(symbolic_to_function(simplified)(t, m.P0, m.r, m.K), t.shape)
    p_ana = analytical_solution(t, m.P0, m.r, m.K)
    diff = float(np.max(np.abs(p_sym - p_ana)))
    print(f"Největší rozdíl od analytického řešení na [0; {cfg.time.t_end:g}] roků: {diff:.3g}")


def phase_equilibria(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 2: rovnovážné stavy Malthusova a logistického modelu a jejich stabilita."""
    print("\n== Rovnovážné stavy a stabilita ==")
    m = cfg.model
    values = {SYM_R: m.r, SYM_K: m.K}
    for name, rhs in MODELS.items():
        print(f"{name}: dP/dt = {rhs}")
        for p_eq, s in equilibria(rhs):
            s_value = float(sp.sympify(s).subs(values))
            p_value = float(sp.sympify(p_eq).subs(values))
            print(f"  P* = {p_eq} (= {p_value:g}), S = {s} (= {s_value:g}): "
                  f"{classify_stability(s_value)} pro r = {m.r:g}")


def phase_compare(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 3: Eulerova metoda, RK2, RK4, analytické řešení a solve_ivp (konstantní K).

    Odpovídá skriptům mbe_cv02_logisticky_2026.m (první část) a
    mbe_cv02_srovnani_numerickych_metod_2026.m.
    """
    s, m, ref = cfg.solver, cfg.model, cfg.reference
    print(f"\n== Srovnání numerických metod (konstantní kapacita K = {m.K:g}), "
          f"h = {s.h:g} {year_unit(s.h)} ==")
    printed: set[str] = set()
    t_end = cfg.time.t_end
    f = make_rhs(m)

    t_ana = fine_grid(t_end, cfg.analytical.h_plot)
    p_ana = attempt(lambda: analytical_solution(t_ana, m.P0, m.r, m.K), printed)
    exact = None if p_ana is None else (lambda t: analytical_solution(t, m.P0, m.r, m.K))

    # solve_ivp vrací body podle vlastní volby kroku, jako ode45 v MATLABu.
    reference = attempt(lambda: simulate_reference(f, m.P0, None, ref, t_end=t_end), printed)

    numerical = run_methods(s.methods, f, m.P0, t_end, s.h, printed)

    if numerical:
        t = next(iter(numerical.values()))[0]
        rows = min(cfg.output.table_rows, len(t))
        if rows:
            names = [SHORT_LABELS[k] for k in numerical] + (["analytické"] if exact else [])
            print(f"{'n':>4}  {'t [roky]':>9}" + "".join(f"  {n:>12}" for n in names))
            for n in range(rows):
                values = [p[n] for _, p in numerical.values()]
                if exact:
                    values.append(float(exact(t[n])))
                print(f"{n:>4}  {t[n]:>9.2f}" + "".join(f"  {v:>12.6g}" if abs(v) > 1e6
                                                        else f"  {v:>12.6f}" for v in values))
            if rows < len(t):
                print(f"  … (celkem {len(t)} hodnot)")
        if len(t) > 1 and t[-1] - t[-2] < s.h * (1 - 1e-9):
            last = t[-1] - t[-2]
            print(f"Konec simulace není násobkem kroku: poslední krok je {last:.6g} "
                  f"{year_unit(round(last, 9))}.")
    for method, (t, p) in numerical.items():
        line = f"{METHOD_LABELS[method]}: P({t[-1]:g}) = {fmt_value(p[-1])}"
        if exact:
            line += f", největší odchylka od analytického řešení {max_abs(p, exact(t)):.3g}"
        print(line)
    if reference is not None:
        line = f"solve_ivp ({describe_reference(cfg)}): {len(reference[0])} bodů"
        if exact:
            err = np.max(np.abs(reference[1] - exact(reference[0])))
            line += f", největší odchylka od analytického řešení {err:.3g}"
        print(line)

    if numerical or p_ana is not None or reference is not None:
        exact = simulate_reference(f, m.P0, t_ana, PRECISE) if numerical else None
        plot_comparison(cfg.plotting, out_dir, numerical, METHOD_LABELS, s.h,
                        None if p_ana is None else (t_ana, p_ana), reference, ref.method, exact)


def phase_variable_capacity(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 4: logistický model s proměnnou kapacitou K(t) (zadání g).

    Odpovídá druhé části skriptu mbe_cv02_logisticky_2026.m. Kapacita se vyhodnocuje
    v čase, ve kterém metoda pravou stranu potřebuje (spojitý model, D37).
    """
    s, m, c, ref = cfg.solver, cfg.model, cfg.capacity, cfg.reference
    print(f"\n== Proměnná kapacita K(t) = {c.amplitude:g}·sin(2π·{c.frequency:g}·t) + {c.bias:g}, "
          f"h = {s.h:g} {year_unit(s.h)} ==")
    printed: set[str] = set()
    t_end = cfg.time.t_end
    f = make_rhs(m, c)

    t_fine = fine_grid(t_end, cfg.analytical.h_plot)
    k_line = attempt(lambda: (t_fine, np.broadcast_to(
        capacity(t_fine, c.amplitude, c.frequency, c.bias), t_fine.shape)), printed)
    reference = attempt(lambda: simulate_reference(f, m.P0, None, ref, t_end=t_end), printed)

    numerical = run_methods(s.methods, f, m.P0, t_end, s.h, printed)

    if numerical:
        t = next(iter(numerical.values()))[0]
        _, p_precise = simulate_reference(f, m.P0, t, PRECISE)
        for method, (_, p) in numerical.items():
            print(f"{METHOD_LABELS[method]}: P({t[-1]:g}) = {fmt_value(p[-1])}, největší "
                  f"odchylka od přesného řešení {max_abs(p, p_precise):.3g}")
        print(f"(Přesné řešení: solve_ivp {PRECISE.method}, rtol = {PRECISE.rtol:g}, "
              f"atol = {PRECISE.atol:g}.)")
    if reference is not None:
        _, p_precise = simulate_reference(f, m.P0, reference[0], PRECISE)
        print(f"solve_ivp ({describe_reference(cfg)}): {len(reference[0])} bodů, "
              f"P({reference[0][-1]:g}) = {reference[1][-1]:.6f}, největší odchylka od "
              f"přesného řešení {np.max(np.abs(reference[1] - p_precise)):.3g}")

    if numerical or k_line is not None or reference is not None:
        exact = simulate_reference(f, m.P0, t_fine, PRECISE) if numerical else None
        plot_variable_capacity(cfg.plotting, out_dir, numerical, METHOD_LABELS, s.h, k_line,
                               reference, ref.method, exact)


PHASES = (phase_symbolic, phase_equilibria, phase_compare, phase_variable_capacity)
