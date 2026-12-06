"""Fáze cvičení 3; spouští je ``main.py`` v pořadí podle zadání.

Každá fáze si spočítá, co potřebuje, a nedokončený úkol (``NotImplementedError``)
ukončí jen tuto fázi. Fáze srovnání metod jsou výjimkou: hlášku nedokončeného úkolu
vypíší a pokračují s tím, co už funguje (např. vykreslí Eulerovu metodu a řešení
``solve_ivp``, i když RK4 ještě není doplněná). Fáze dostává konfiguraci a adresář výstupů
běhu (``output/<experiment>/``), do kterého ukládá grafy.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import sympy as sp

from .automaton import simulate_automaton
from .config import AppConfig, ReferenceConfig
from .model import (SYM_P, SYM_Q, SYM_R, SYM_T, SYM_K, SYM_a, SYM_b, SYM_c, SYM_d, SYM_e,
                    SYM_r, SYM_s, classify_stability, eigenvalues, equilibria, jacobian,
                    lotka_volterra_symbolic, three_species_symbolic)
from .plotting import (fmt_g, plot_automaton, plot_cobweb, plot_phase, plot_sweep,
                       plot_three_species, plot_time_courses, year_unit)
from .solver import (DivergenceError, load_integrator, make_lv_rhs, make_three_species_rhs,
                     simulate, simulate_reference, sweep_model, sweep_values,
                     three_species_initial)

METHOD_LABELS = {"euler": "Eulerova metoda", "rk2": "Rungeova-Kuttova metoda 2. řádu",
                 "rk4": "Rungeova-Kuttova metoda 4. řádu"}
SHORT_LABELS = {"euler": "Euler", "rk2": "RK2", "rk4": "RK4"}
VARIANT_TITLES = {"a": "varianta a) s absolutním přírůstkem trávy R",
                  "b": "varianta b) s kapacitou prostředí K"}

# Přesné řešení pro výpis odchylek (model nemá analytické řešení); rtol 2,3e-14 je nejmenší,
# kterou DOP853 přijme.
PRECISE = ReferenceConfig(method="DOP853", rtol=2.3e-14, atol=1e-13, max_step=0.0)
# Přesné řešení pro rozpoznání divergence metod s pevným krokem v grafech (plotting.fit_axes):
# stačí rozsah hodnot, práh je 100 % jeho šířky. Od PRECISE se liší nejvýš o 1e-7 (WP-3.7,
# experiment_sweep_P0) a je asi 2× rychlejší (testy mezí os).
EXACT = ReferenceConfig(method="DOP853", rtol=1e-10, atol=1e-10, max_step=0.0)
EXACT_POINTS = 2001   # počet bodů přesného řešení pro rozpoznání divergence v grafech

Result = TypeVar("Result")
Series = tuple[np.ndarray, np.ndarray]


def describe_reference(ref: ReferenceConfig) -> str:
    """Vrátí popis nastavení solve_ivp pro výpis (metoda, tolerance, největší krok)."""
    text = f"{ref.method}, rtol = {ref.rtol:g}, atol = {ref.atol:g}"
    return text + (f", max_step = {ref.max_step:g}" if ref.max_step > 0 else "")


def attempt(func: Callable[[], Result], printed: set[str]) -> Result | None:
    """Vrátí výsledek funkce; nedokončený úkol nebo divergenci solve_ivp vypíše (každou
    hlášku jednou) a vrátí None."""
    try:
        return func()
    except (NotImplementedError, DivergenceError) as exc:
        message = str(exc)
        if message not in printed:
            printed.add(message)
            print(message)
        return None


def run_methods(methods: list[str], f: Callable[[float, np.ndarray], np.ndarray],
                y0: np.ndarray, t_end: float, h: float, printed: set[str]) -> dict[str, Series]:
    """Simuluje model vlastním integrátorem pro každou metodu; nedokončené metody vynechá.

    Přetečení při nestabilním výpočtu (příliš velký krok) neohlásí numpy varováním; výpis
    ho ukáže hodnotou, která není konečná (``fmt_value``).
    """
    numerical: dict[str, Series] = {}
    for method in methods:
        with np.errstate(over="ignore", invalid="ignore"):
            result = attempt(lambda: simulate(load_integrator(method), f, y0, t_end, h), printed)
        if result is not None:
            numerical[method] = result
    return numerical


def exact_solution(f: Callable[[float, np.ndarray], np.ndarray], y0: np.ndarray,
                   t_end: float, printed: set[str]) -> Series | None:
    """Vrátí přesné řešení (``EXACT``) na jemné mřížce; podle jeho rozsahu grafy poznají
    divergenci metod s pevným krokem. Divergenci ``solve_ivp`` vypíše a vrátí None."""
    t = np.linspace(0.0, t_end, EXACT_POINTS)
    return attempt(lambda: simulate_reference(f, y0, t, EXACT), printed)


def fmt_value(value: float) -> str:
    """Vrátí hodnotu populace pro výpis; nekonečnou nebo obrovskou hodnotu označí."""
    if not math.isfinite(value) or abs(value) > 1e6:
        return f"{value:.3g} (výpočet je s tímto krokem nestabilní)"
    return f"{value:.4f}"


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Vrátí největší absolutní rozdíl dvou polí (inf, není-li některá hodnota konečná)."""
    with np.errstate(over="ignore", invalid="ignore"):
        d = np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return float(np.max(d)) if np.all(np.isfinite(d)) else math.inf


def fmt_complex(z: complex) -> str:
    """Vrátí komplexní číslo pro výpis; zaokrouhlovací zbytky reálné a imaginární části
    (pod 1e-12 vůči velikosti čísla) vypustí."""
    tol = 1e-12 * max(1.0, abs(z))
    re = z.real if abs(z.real) > tol else 0.0
    im = z.imag if abs(z.imag) > tol else 0.0
    if im == 0.0:
        return f"{re:.6g}"
    sign = "+" if im > 0 else "−"
    return f"{re:.6g} {sign} {abs(im):.6g}i" if re != 0.0 else f"{im:.6g}i"


def checked_equilibria(result: object, states: list[sp.Symbol]) -> list[dict]:
    """Ověří výsledek ``equilibria``; častou chybu ohlásí hláškou ``Úkol:`` s návodem."""
    if not isinstance(result, list) or not all(isinstance(eq, dict) for eq in result):
        raise NotImplementedError(
            f"Úkol: Funkce equilibria vrací {type(result).__name__}, ne seznam slovníků "
            "{stavová proměnná: hodnota}. Opravte ji: použijte sp.solve s parametrem "
            "dict=True (predator_prey/model.py).")
    for eq in result:
        if set(eq) != set(states):
            raise NotImplementedError(
                "Úkol: Rovnovážný stav z funkce equilibria neobsahuje hodnoty všech stavových "
                f"proměnných ({', '.join(map(str, states))}). Opravte ji: řešte soustavu "
                "vůči všem stavovým proměnným (predator_prey/model.py).")
    return result


def checked_jacobian(result: object, states: list[sp.Symbol]) -> sp.Matrix:
    """Ověří výsledek ``jacobian``; častou chybu ohlásí hláškou ``Úkol:`` s návodem."""
    n = len(states)
    if not isinstance(result, sp.MatrixBase) or result.shape != (n, n):
        shape = getattr(result, "shape", None)
        raise NotImplementedError(
            f"Úkol: Funkce jacobian vrací {type(result).__name__}"
            + (f" rozměru {shape[0]} × {shape[1]}" if shape and len(shape) == 2 else "")
            + f", ne matici sympy {n} × {n}. Opravte ji: Jacobiho matice je matice parciálních "
            "derivací pravých stran (řádky) podle stavových proměnných (sloupce); vraťte ji jako "
            "matici sympy (sp.Matrix) (predator_prey/model.py).")
    return result


def report_equilibria(rhs: list[sp.Expr], states: list[sp.Symbol],
                      values: dict[sp.Symbol, float], symbolic_eigs: bool) -> None:
    """Vypíše rovnovážné stavy, vlastní čísla Jacobiho matice v nich a stabilitu."""
    matrix = checked_jacobian(jacobian(rhs, states), states)
    for eq in checked_equilibria(equilibria(rhs, states), states):
        point = ", ".join(f"{s} = {eq[s]}" for s in states)
        numbers = ", ".join(f"{float(sp.sympify(eq[s]).subs(values)):.6g}" for s in states)
        at_eq = matrix.subs(eq)
        eigs = eigenvalues(at_eq, values)
        print(f"  Rovnovážný stav {point} (= {numbers})")
        if symbolic_eigs:
            sym = ", ".join(str(v) for v in at_eq.eigenvals(multiple=True))
            print(f"    vlastní čísla Jacobiho matice: {sym}")
        print(f"    po dosazení: {', '.join(fmt_complex(complex(v)) for v in eigs)} "
              f"→ {classify_stability(eigs)}")


def lv_values(cfg: AppConfig) -> dict[sp.Symbol, float]:
    """Vrátí číselné hodnoty parametrů modelu dravec–kořist pro dosazení do výrazů sympy."""
    m = cfg.model
    return {SYM_r: m.r, SYM_a: m.a, SYM_b: m.b, SYM_s: m.s}


def three_species_values(cfg: AppConfig) -> dict[sp.Symbol, float]:
    """Vrátí číselné hodnoty parametrů trojdruhového modelu pro dosazení do výrazů sympy."""
    ts = cfg.three_species
    return {SYM_a: ts.a, SYM_b: ts.b, SYM_d: ts.d, SYM_e: ts.e, SYM_s: ts.s,
            SYM_R: cfg.variant_a.R, SYM_c: cfg.variant_b.c, SYM_K: cfg.variant_b.K}


def phase_equilibria(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 1: rovnovážné stavy modelu dravec–kořist, Jacobiho matice a stabilita."""
    print("== Rovnovážné stavy a stabilita modelu dravec–kořist ==")
    rhs = lotka_volterra_symbolic()
    print(f"dP/dt = {rhs[0]}")
    print(f"dQ/dt = {rhs[1]}")
    matrix = checked_jacobian(jacobian(rhs, [SYM_P, SYM_Q]), [SYM_P, SYM_Q])
    print(f"Jacobiho matice: {matrix.tolist()}")
    m = cfg.model
    print(f"Parametry: r = {m.r:g}, a = {m.a:g}, b = {m.b:g}, s = {m.s:g}")
    report_equilibria(rhs, [SYM_P, SYM_Q], lv_values(cfg), symbolic_eigs=True)


def phase_compare(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 2: model dravec–kořist Eulerovou metodou, RK2, RK4 a funkcí solve_ivp.

    Odpovídá skriptu mbe_cv03_dravec_korist_2026.m (zadání, úkol 1 a, c).
    """
    s, m, ref = cfg.solver, cfg.model, cfg.reference
    print(f"\n== Model dravec–kořist: srovnání numerických metod, h = {s.h:g} "
          f"{year_unit(s.h)} ==")
    printed: set[str] = set()
    t_end = cfg.time.t_end
    f = make_lv_rhs(m)
    y0 = np.array([m.P0, m.Q0])
    reference = attempt(lambda: simulate_reference(f, y0, None, ref, t_end=t_end), printed)
    numerical = run_methods(s.methods, f, y0, t_end, s.h, printed)

    if numerical:
        t = next(iter(numerical.values()))[0]
        rows = min(cfg.output.table_rows, len(t))
        if rows:
            header = "".join(f"  {SHORT_LABELS[k] + ' P':>10}  {SHORT_LABELS[k] + ' Q':>10}"
                             for k in numerical)
            print(f"{'n':>4}  {'t [roky]':>9}" + header)
            for n in range(rows):
                cells = "".join(f"  {y[n, 0]:>10.4f}  {y[n, 1]:>10.4f}"
                                for _, y in numerical.values())
                print(f"{n:>4}  {t[n]:>9.2f}" + cells)
            if rows < len(t):
                print(f"  … (celkem {len(t)} hodnot)")
        precise = attempt(lambda: simulate_reference(f, y0, t, PRECISE), printed)
        for method, (t, y) in numerical.items():
            line = (f"{METHOD_LABELS[method]}: P({t[-1]:g}) = {fmt_value(y[-1, 0])}, "
                    f"Q({t[-1]:g}) = {fmt_value(y[-1, 1])}")
            if precise is not None:
                line += f", největší odchylka od přesného řešení {max_abs(y, precise[1]):.3g}"
            print(line)
        keys = list(numerical)
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1:]:
                print(f"Největší rozdíl {SHORT_LABELS[k1]} − {SHORT_LABELS[k2]}: "
                      f"{max_abs(numerical[k1][1], numerical[k2][1]):.3g}")
        print(f"(Přesné řešení: solve_ivp {PRECISE.method}, rtol = {PRECISE.rtol:g}, "
              f"atol = {PRECISE.atol:g}.)")
    if reference is not None:
        precise = attempt(lambda: simulate_reference(f, y0, reference[0], PRECISE), printed)
        print(f"solve_ivp ({describe_reference(ref)}): {len(reference[0])} bodů, "
              f"P({reference[0][-1]:g}) = {reference[1][-1, 0]:.4f}, "
              f"Q({reference[0][-1]:g}) = {reference[1][-1, 1]:.4f}"
              + ("" if precise is None else ", největší odchylka od přesného řešení "
                 f"{max_abs(reference[1], precise[1]):.3g}"))

    series: dict[str, Series] = dict(numerical)
    labels = {k: f"{METHOD_LABELS[k]} (h = {fmt_g(s.h)} {year_unit(s.h)})" for k in numerical}
    if reference is not None:
        series["reference"] = reference
        labels["reference"] = f"solve_ivp ({ref.method})"
    exact = exact_solution(f, y0, t_end, printed) if numerical else None
    if series:
        plot_time_courses(cfg.plotting, out_dir, series, labels, exact)
        equilibrium = (m.s / (m.a * m.b), m.r / m.a) if m.a * m.b != 0 else None
        plot_phase(cfg.plotting, out_dir, series, labels, equilibrium, exact)
    if numerical:
        plot_cobweb(cfg.plotting, out_dir, numerical, labels, exact)


def phase_sweep(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 3: fázové diagramy pro různé hodnoty jedné veličiny (zadání, úkol 1 b).

    Odpovídá skriptu mbe_cv03_dravec_korist_parametry_2026.m.
    """
    sw = cfg.sweep
    print(f"\n== Vliv veličiny {sw.parameter}: {sw.count} hodnot od {sw.start:g} do {sw.stop:g}, "
          f"{SHORT_LABELS[sw.method]}, h = {sw.h:g} {year_unit(sw.h)} ==")
    integrator = load_integrator(sw.method)
    curves, exact = [], []
    printed: set[str] = set()
    for value in sweep_values(sw):
        model = sweep_model(cfg.model, sw.parameter, value)
        f, y0 = make_lv_rhs(model), np.array([model.P0, model.Q0])
        with np.errstate(over="ignore", invalid="ignore"):
            _, y = simulate(integrator, f, y0, cfg.time.t_end, sw.h)
        curves.append((float(value), y))
        solution = exact_solution(f, y0, cfg.time.t_end, printed)
        if solution is not None:
            exact.append(solution[1])
        eq = (f"rovnovážný stav P = {model.s / (model.a * model.b):.4g}, "
              f"Q = {model.r / model.a:.4g}" if model.a * model.b != 0 else "")
        print(f"  {sw.parameter} = {value:.4g}: P od {fmt_value(np.min(y[:, 0]))} do "
              f"{fmt_value(np.max(y[:, 0]))}, Q od {fmt_value(np.min(y[:, 1]))} do "
              f"{fmt_value(np.max(y[:, 1]))}; {eq}")
    plot_sweep(cfg.plotting, out_dir, curves, sw.parameter, exact)


def phase_three_species(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 4: trojdruhový model tráva–ovce–vlk (zadání, úkol 2; model v Simulinku)."""
    ts, ref = cfg.three_species, cfg.reference
    values = three_species_values(cfg)
    states = [SYM_T, SYM_P, SYM_Q]
    for variant in ts.variants:
        print(f"\n== Trojdruhový model, {VARIANT_TITLES[variant]}, "
              f"{SHORT_LABELS[ts.method]}, h = {ts.h:g} {year_unit(ts.h)} ==")
        printed: set[str] = set()
        f = make_three_species_rhs(ts, variant, cfg.variant_a, cfg.variant_b)
        y0 = three_species_initial(ts, variant, cfg.variant_a, cfg.variant_b)
        print(f"Počáteční stav: T(0) = {y0[0]:g}, P(0) = {y0[1]:g}, Q(0) = {y0[2]:g}")
        reference = attempt(lambda: simulate_reference(f, y0, None, ref, t_end=ts.t_end),
                            printed)
        result = run_methods([ts.method], f, y0, ts.t_end, ts.h, printed)
        numerical = result.get(ts.method)
        if numerical is not None:
            t, y = numerical
            precise = attempt(lambda: simulate_reference(f, y0, t, PRECISE), printed)
            print(f"{METHOD_LABELS[ts.method]}: T({t[-1]:g}) = {fmt_value(y[-1, 0])}, "
                  f"P = {fmt_value(y[-1, 1])}, Q = {fmt_value(y[-1, 2])}"
                  + ("" if precise is None else "; největší odchylka od přesného řešení "
                     f"{max_abs(y, precise[1]):.3g}"))
        if reference is not None:
            precise = attempt(lambda: simulate_reference(f, y0, reference[0], PRECISE), printed)
            print(f"solve_ivp ({describe_reference(ref)}): {len(reference[0])} bodů"
                  + ("" if precise is None else ", největší odchylka od přesného řešení "
                     f"{max_abs(reference[1], precise[1]):.3g}"))
        attempt(lambda: report_equilibria(three_species_symbolic(variant), states, values,
                                          symbolic_eigs=False), printed)
        if numerical is not None or reference is not None:
            exact = exact_solution(f, y0, ts.t_end, printed) if numerical is not None else None
            plot_three_species(cfg.plotting, out_dir, variant,
                               f"Trojdruhový model, {VARIANT_TITLES[variant]}", numerical,
                               f"{SHORT_LABELS[ts.method]}, h = {fmt_g(ts.h)}",
                               reference, ref.method, exact)


def phase_automaton(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 5: populační celulární automat ovce–vlk (mbe_cv03_populacni_automat.m)."""
    au = cfg.automaton
    print(f"\n== Populační automat: prostor {au.size} × {au.size}, p1 = {au.p1:g}, "
          f"p2 = {au.p2:g}, p3 = {au.p3:g}, seed = {au.seed} ==")
    run = simulate_automaton(au.size, au.sheep, au.wolves_side, au.p1, au.p2, au.p3,
                             au.iterations, au.seed)
    print(f"{'iterace':>8}  {'ovce':>6}  {'vlci':>6}")
    last = run.stopped_at if run.stopped_at is not None else au.iterations
    for i in range(0, last + 1):
        if i % cfg.output.automaton_every == 0 or i == last:
            print(f"{i:>8}  {run.sheep[i]:>6}  {run.wolves[i]:>6}")
    if run.stopped_at is not None:
        reason = ("obě populace vymřely" if run.sheep[last] == 0
                  else "ovce zaplnily celý prostor")
        print(f"Simulace skončila po iteraci {last}: {reason}, stav se dál nemění.")
    print(f"Největší počet vlků {int(np.max(run.wolves))}, největší počet ovcí "
          f"{int(np.max(run.sheep))}.")
    plot_automaton(cfg.plotting, out_dir, run.initial, run.final, run.sheep[:last + 1],
                   run.wolves[:last + 1], last)


PHASES = (phase_equilibria, phase_compare, phase_sweep, phase_three_species, phase_automaton)
