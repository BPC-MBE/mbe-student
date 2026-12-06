"""Fáze cvičení 1; spouští je ``main.py`` v pořadí podle zadání.

Každá fáze si spočítá, co potřebuje, a nedokončený úkol (``NotImplementedError``)
ukončí jen tuto fázi. Fáze dostává konfiguraci a adresář výstupů běhu
(``output/<experiment>/``), do kterého ukládá grafy.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .config import AppConfig
from .model import analytical_solution, symbolic_solution, symbolic_to_function
from .plotting import plot_comparison
from .solver import load_integrator, simulate, simulate_reference

METHOD_LABELS = {"euler": "Eulerova metoda", "rk2": "RK2", "rk4": "RK4"}


def fine_grid(t_end: float, h_plot: float) -> np.ndarray:
    """Vrátí rovnoměrnou mřížku na [0, t_end] s krokem nejvýše h_plot (pro vykreslení)."""
    n = max(1, math.ceil(t_end / h_plot - 1e-9))
    return np.linspace(0.0, t_end, n + 1)


def phase_symbolic(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 1: symbolické řešení (sympy) a jeho shoda s analytickým řešením."""
    print("== Symbolické řešení (sympy) ==")
    expr = symbolic_solution()
    print(f"τ(t) = {expr}")
    m = cfg.model
    t = fine_grid(cfg.time.t_end, cfg.analytical.h_plot)
    tau_sym = np.broadcast_to(symbolic_to_function(expr)(t, m.tau0, m.tau_p, m.k), t.shape)
    tau_ana = analytical_solution(t, m.tau0, m.tau_p, m.k)
    diff = float(np.max(np.abs(tau_sym - tau_ana)))
    print(f"Největší rozdíl od analytického řešení na [0; {cfg.time.t_end:g}] h: {diff:.3g} °C")


def phase_simulation(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 2: diskrétní simulace vlastním integrátorem a tabulka hodnot."""
    s, m = cfg.solver, cfg.model
    print(f"\n== Diskrétní simulace: {METHOD_LABELS[s.method]}, h = {s.h:g} h ==")
    integrator = load_integrator(s.method)
    t, tau = simulate(integrator, m, cfg.time.t_end, s.h)
    rows = min(cfg.output.table_rows, len(t))
    if rows:
        print(f"{'n':>4}  {'t [h]':>8}  {'τ_n [°C]':>12}")
        for n in range(rows):
            print(f"{n:>4}  {t[n]:>8.2f}  {tau[n]:>12.6f}")
        if rows < len(t):
            print(f"  … (celkem {len(t)} hodnot)")
    if len(t) > 1 and t[-1] - t[-2] < s.h * (1 - 1e-9):
        print(f"Konec simulace není násobkem kroku: poslední krok je {t[-1] - t[-2]:.6g} h.")
    print(f"τ({t[-1]:g} h) = {tau[-1]:.6f} °C")


def phase_compare(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 3: srovnání s analytickým řešením a solve_ivp v jednom grafu.

    Pořadí výpočtů odpovídá pořadí úkolů: analytické řešení, spojitá simulace
    (solve_ivp, potřebuje pravou stranu modelu), diskrétní simulace (integrators.py).
    """
    s, m, ref = cfg.solver, cfg.model, cfg.reference
    print("\n== Srovnání s analytickým řešením ==")
    t_ana = fine_grid(cfg.time.t_end, cfg.analytical.h_plot)
    tau_ana = analytical_solution(t_ana, m.tau0, m.tau_p, m.k)

    # solve_ivp vrací body podle vlastní volby kroku, jako ode45 v MATLABu.
    t_ref, tau_ref = simulate_reference(m, None, ref, t_end=cfg.time.t_end)
    err_ref = float(np.max(np.abs(tau_ref - analytical_solution(t_ref, m.tau0, m.tau_p, m.k))))
    print(f"solve_ivp ({ref.method}, rtol = {ref.rtol:g}, atol = {ref.atol:g}): "
          f"{len(t_ref)} bodů, největší odchylka {err_ref:.3g} °C")

    integrator = load_integrator(s.method)
    t, tau = simulate(integrator, m, cfg.time.t_end, s.h)
    err_num = float(np.max(np.abs(tau - analytical_solution(t, m.tau0, m.tau_p, m.k))))
    print(f"{METHOD_LABELS[s.method]} (h = {s.h:g} h): {len(t)} bodů, "
          f"největší odchylka {err_num:.3g} °C")

    plot_comparison(cfg.plotting, out_dir, METHOD_LABELS[s.method], s.h, t, tau,
                    t_ana, tau_ana, t_ref, tau_ref, ref.method)


PHASES = (phase_symbolic, phase_simulation, phase_compare)
