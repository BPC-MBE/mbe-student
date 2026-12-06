"""Fáze cvičení 5; spouští je ``main.py`` v pořadí podle zadání.

Každá fáze si spočítá, co potřebuje, a nedokončený úkol (``NotImplementedError``)
ukončí jen tuto fázi. Simulace jsou výjimkou: nedokončený vlastní integrátor nebo
divergenci ``solve_ivp`` fáze vypíše a pokračuje s tím, co už funguje (např. vykreslí
řešení ``solve_ivp``, i když ``integrators.py`` ještě není doplněný).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import numpy as np

from scipy.optimize import brentq

from .config import AppConfig, ReferenceConfig
from .model import (ML_PER_L, MINUTES_PER_HOUR, auc_intervals, bateman_concentration,
                    bolus_concentration, dosing_rate, elimination_constant, fit_parameters,
                    half_life, im_rhs, infusion_concentration, one_compartment_rhs,
                    peak_time)
from .plotting import Curve, Panel, fmt_g, plot_panels, table_curves
from .solver import (DivergenceError, accumulation_factor, dosing_schedule, exact_auc,
                     exact_piecewise, integrate, load_integrator, own_solver,
                     reference_solver, steady_state)

METHOD_LABELS = {"euler": "Eulerova metoda", "rk2": "Rungeova-Kuttova metoda 2. řádu",
                 "rk4": "Rungeova-Kuttova metoda 4. řádu"}
SHORT_LABELS = {"euler": "Euler", "rk2": "RK2", "rk4": "RK4"}
FINE_POINTS = 801       # body jemné mřížky pro vykreslení analytického řešení
DETAIL_FROM = 0.375     # detail koncentrace v plazmě od 3/8 doby simulace (3 h z 8 h)
LN2 = float(np.log(2.0))

Result = TypeVar("Result")
Series = tuple[np.ndarray, np.ndarray]
Rate = Callable[[float], float]

# Řešení solve_ivp je přesná reference (meze os a divergence v grafech, D77) jen s omezeným
# krokem a tolerancí nejvýše jako v zadání (Simulink: RelTol 1e-3, MaxStep 0,01 h).
REFERENCE_MAX_RTOL = 1e-3


def accurate_reference(ref: ReferenceConfig) -> bool:
    """True, je-li řešení solve_ivp s konfigurací ``ref`` přesnou referencí: omezený krok
    (``max_step`` > 0) a ``rtol`` nejvýše ``REFERENCE_MAX_RTOL``."""
    return ref.max_step > 0 and ref.rtol <= REFERENCE_MAX_RTOL


def describe_reference(ref: ReferenceConfig) -> str:
    """Vrátí popis nastavení solve_ivp pro výpis (metoda, tolerance, největší krok)."""
    text = f"{ref.method}, rtol = {ref.rtol:g}, atol = {ref.atol:g}"
    text += f", max_step = {ref.max_step:g} h" if ref.max_step > 0 else ", bez max_step"
    return text + ("" if ref.split else ", bez dělení na úseky")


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


def first_crossing(func: Callable[[float], float], t: np.ndarray, values: np.ndarray,
                   level: float) -> float | None:
    """Vrátí první čas, kdy rostoucí průběh ``func`` dosáhne hodnoty ``level``.

    Interval mezi body mřížky ``t`` (hodnoty ``values`` = func(t)), ve kterém průběh hodnotu
    překročí, se zpřesní metodou ``brentq`` volající ``func``. Nedosáhne-li průběh hodnoty
    v mřížce, vrátí None.
    """
    above = np.flatnonzero(np.asarray(values, dtype=float) >= level)
    if not above.size:
        return None
    i = int(above[0])
    if i == 0:
        return float(t[0])
    return float(brentq(lambda x: func(x) - level, float(t[i - 1]), float(t[i]), xtol=1e-12))


def fine_grid(t_end: float) -> np.ndarray:
    """Vrátí jemnou rovnoměrnou mřížku [0, t_end] jen pro vykreslení analytického řešení."""
    return np.linspace(0.0, t_end, FINE_POINTS)


def numerical_label(cfg: AppConfig) -> str:
    """Popisek průběhu vlastního integrátoru do legendy grafu."""
    return f"{SHORT_LABELS[cfg.solver.method]}, h = {fmt_g(cfg.solver.h)} h"


def describe_solver(cfg: AppConfig) -> str:
    """Popisek vlastního integrátoru do výpisu."""
    split = "" if cfg.solver.split else ", bez dělení na úseky"
    return f"{METHOD_LABELS[cfg.solver.method]}, h = {cfg.solver.h:g} h{split}"


@dataclass
class DosedRun:
    """Simulace jednokompartmentového modelu: vlastní integrátor a solve_ivp (t, c)."""

    numerical: Series | None
    reference: Series | None


def run_dosed(cfg: AppConfig, rate: Rate, c0: float, edges: np.ndarray, t_end: float,
              ke: float, printed: set[str]) -> DosedRun:
    """Simuluje jednokompartmentový model s přívodem rate(t) vlastním integrátorem
    a funkcí solve_ivp; vypíše, co nejde spočítat."""
    def rhs(t: float, y: np.ndarray, u: float) -> np.ndarray:
        return one_compartment_rhs(t, y, u, ke)

    def own() -> Series:
        solve = own_solver(load_integrator(cfg.solver.method), cfg.solver.h)
        t, y = integrate(solve, rhs, rate, np.array([c0]), edges, t_end, cfg.solver.split)
        return t, np.asarray(y)[:, 0]

    def ref() -> Series:
        t, y = integrate(reference_solver(cfg.reference), rhs, rate, np.array([c0]), edges,
                         t_end, cfg.reference.split)
        return t, np.asarray(y)[:, 0]

    return DosedRun(attempt(own, printed), attempt(ref, printed))


def report_deviation(cfg: AppConfig, run: DosedRun,
                     exact: Callable[[np.ndarray], np.ndarray], unit: str) -> None:
    """Vypíše největší odchylku obou simulací od přesného řešení."""
    for title, series in ((describe_solver(cfg), run.numerical),
                          (f"solve_ivp ({describe_reference(cfg.reference)})", run.reference)):
        if series is None:
            continue
        t, c = series
        dev = float(np.max(np.abs(c - exact(t))))
        print(f"  {title}: {len(t)} bodů, největší odchylka od přesného řešení "
              f"{dev:.3g} {unit}")


def dosed_curves(cfg: AppConfig, run: DosedRun, label: str, color: str,
                 ref_color: str) -> list[Curve]:
    """Vrátí průběhy simulace pro graf: vlastní integrátor a solve_ivp."""
    curves = []
    if run.numerical is not None:
        curves.append(Curve(*run.numerical, f"{label} ({numerical_label(cfg)})", "numerical",
                            color))
    if run.reference is not None:
        curves.append(Curve(*run.reference, f"{label} (solve_ivp)", "reference", ref_color))
    return curves


def constant(value: float) -> Rate:
    """Vrátí konstantní přívod u(t) = value."""
    def rate(t: float) -> float:
        return value
    return rate


def phase_basic(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 1: nitrožilní injekce (bolus) a infúze, normované hodnoty (úkoly 1–3;
    Simulink „Bolus“ a „Infuse“)."""
    b = cfg.basic
    colors = cfg.plotting.colors
    print("== Jednokompartmentový model: nitrožilní injekce (bolus) a infúze ==")
    print("dc/dt = u − ke·c")
    print(f"Parametry: ke = {b.ke:g} h^-1; bolus: u = 0, c(0) = {b.c0:g} mg/l; infúze: "
          f"u = k0/Vd = {b.rate:g} mg/(l·h), c(0) = 0")
    printed: set[str] = set()
    t_fine = fine_grid(b.t_end)
    edges = np.array([0.0, b.t_end])
    panels = []
    c_infusion = None   # analytické řešení infúze (úkol 2) na jemné mřížce
    cases = (("Nitrožilní injekce (bolus)", 0.0, b.c0,
              lambda t: bolus_concentration(t, b.c0, b.ke)),
             ("Infúze", b.rate, 0.0, lambda t: infusion_concentration(t, b.rate, b.ke)))
    for title, u, c0, analytic in cases:
        print(f"{title}:")
        run = run_dosed(cfg, constant(u), c0, edges, b.t_end, b.ke, printed)
        rates = np.array([u])

        def exact(t: np.ndarray, rates: np.ndarray = rates, c0: float = c0) -> np.ndarray:
            return exact_piecewise(t, edges, rates, c0, b.ke)

        report_deviation(cfg, run, exact, "mg/l")
        c_ana = attempt(lambda: np.asarray(analytic(t_fine), dtype=float), printed)
        if c_ana is not None:
            c_one = float(np.asarray(analytic(1.0)))
            print(f"  analytické řešení: c(1 h) = {c_one:.6f} mg/l")
            if u > 0:
                c_infusion = c_ana
        panel = Panel(title, "c [mg/l]", dosed_curves(cfg, run, "c(t)",
                                                       colors.get("numerical", "blue"),
                                                       colors.get("reference", "red")),
                      [(t_fine, exact(t_fine))])
        if c_ana is not None:
            panel.curves.append(Curve(t_fine, c_ana, "analytické řešení", "analytical",
                                      colors.get("analytical", "black")))
        panels.append(panel)
    t_half = attempt(lambda: half_life(b.ke), printed)
    if t_half is not None:
        print(f"Biologický poločas eliminace t½ = {t_half:.4f} h; AUC po nitrožilní injekci "
              f"(0 až ∞) = c(0)/ke = {b.c0 / b.ke:.4f} mg·h/l")
    if b.rate > 0:
        steady = b.rate / b.ke
        text = f"Infúze: ustálená koncentrace u/ke = {steady:.4f} mg/l"
        if c_infusion is not None:      # čas 95 % z analytického řešení infúze (úkol 2)
            t95 = first_crossing(
                lambda x: float(np.asarray(infusion_concentration(x, b.rate, b.ke))),
                t_fine, c_infusion, 0.95 * steady)
            text += (f"; analytické řešení dosáhne 95 % ustálené hodnoty v čase {t95:.4f} h"
                     if t95 is not None else
                     f"; analytické řešení 95 % ustálené hodnoty do {b.t_end:g} h nedosáhne")
        print(text)
    plot_panels(cfg.plotting, out_dir, "cv05_bolus_infuze",
                "Jednokompartmentový model (normované hodnoty)", panels)


@dataclass(frozen=True)
class Dosing:
    """Parametry opakované infúze v jednotkách modelu."""

    volume: float           # distribuční objem [l]
    ke: float               # rychlostní konstanta eliminace [h^-1]
    dose: float             # dávka [mg]
    infusion_time: float    # doba infúze [h]
    interval: float         # dávkovací interval [h]

    @property
    def rate(self) -> float:
        """Přívod během infúze u = D/(Vd·t_inf) [mg/(l·h)]."""
        return self.dose / (self.volume * self.infusion_time)

    def schedule(self, t_end: float) -> tuple[np.ndarray, np.ndarray]:
        """Hrany a přívod po úsecích (``dosing_schedule``)."""
        return dosing_schedule(t_end, self.infusion_time, self.interval, self.rate)

    def rate_function(self) -> Rate:
        """Přívod u(t) z úkolu 4 (``dosing_rate``)."""
        def rate(t: float) -> float:
            return float(dosing_rate(t, self.rate, self.infusion_time, self.interval))
        return rate


def infusion_dosing(cfg: AppConfig) -> Dosing:
    """Vrátí parametry opakované infúze ze sekce ``infusion``; ke z clearance je úkol 3."""
    inf = cfg.infusion
    volume = inf.weight * inf.volume_per_kg
    ke = inf.ke if inf.clearance is None else elimination_constant(inf.clearance, volume)
    return Dosing(volume, float(ke), inf.dose, inf.infusion_time, inf.interval)


def last_interval(t: np.ndarray, c: np.ndarray, interval: float) -> tuple[float, float]:
    """Vrátí nejvyšší a nejnižší koncentraci v posledním celém dávkovacím intervalu."""
    k = np.floor(t[-1] / interval + 1e-9) - 1
    mask = (t >= k * interval - 1e-9) & (t <= (k + 1) * interval + 1e-9)
    return float(np.max(c[mask])), float(np.min(c[mask]))


def phase_infusion(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 2: opakovaná infúze a plocha pod křivkou (úkoly 3–5; Simulink „Opakovaná
    infuse“ a Display „Integrace po jednu periodu“)."""
    inf = cfg.infusion
    colors = cfg.plotting.colors
    print(f"\n== Opakovaná infúze: {inf.name} ==")
    dosing = infusion_dosing(cfg)
    printed: set[str] = set()
    source = (f"CL = {inf.clearance:g} ml/min, ke = CL/Vd" if inf.clearance is not None
              else "zadaná ke")
    print(f"Vd = {inf.volume_per_kg:g} l/kg · {inf.weight:g} kg = {dosing.volume:.4g} l; "
          f"{source} = {dosing.ke:.4g} h^-1 (CL = ke·Vd = {dosing.ke * dosing.volume:.4g} l/h)")
    t_half = attempt(lambda: half_life(dosing.ke), printed)
    if t_half is not None:
        print(f"Biologický poločas eliminace t½ = {t_half:.4f} h")
    print(f"Dávka {inf.dose:g} mg infúzí po dobu {inf.infusion_time:g} h á "
          f"{inf.interval:g} h: u = D/(Vd·t_inf) = {dosing.rate:.6g} mg/(l·h), "
          f"ustálená koncentrace při trvalé infúzi u/ke = {dosing.rate / dosing.ke:.6g} mg/l")
    edges, rates = dosing.schedule(inf.t_end)

    def exact(t: np.ndarray) -> np.ndarray:
        return exact_piecewise(t, edges, rates, 0.0, dosing.ke)

    first = exact(np.array([inf.infusion_time, inf.interval]))
    top, bottom = steady_state(dosing.rate, inf.infusion_time, inf.interval, dosing.ke)
    print(f"Přesné řešení: po 1. dávce c_max = {first[0]:.4f} mg/l (t = "
          f"{inf.infusion_time:g} h), před 2. dávkou {first[1]:.4f} mg/l; ustálený stav "
          f"c_max,ss = {top:.4f} mg/l, c_min,ss = {bottom:.4f} mg/l, kumulační faktor "
          f"R = {accumulation_factor(dosing.ke, inf.interval):.5f}")
    u_check = attempt(lambda: dosing.rate_function()(0.0), printed)
    if u_check is None:
        return      # úkol 4 (dosing_rate) není doplněn: simulace nejde spustit
    run = run_dosed(cfg, dosing.rate_function(), 0.0, edges, inf.t_end, dosing.ke, printed)
    report_deviation(cfg, run, exact, "mg/l")
    if run.numerical is not None:
        hi, lo = last_interval(*run.numerical, inf.interval)
        print(f"  {SHORT_LABELS[cfg.solver.method]}, poslední celý interval: c_max = {hi:.4f}, "
              f"c_min = {lo:.4f} mg/l")
    n = int(np.floor(inf.t_end / inf.interval + 1e-9))
    exact_areas = exact_auc(edges, rates, 0.0, dosing.ke, inf.interval * np.arange(n + 1))
    series = run.numerical or run.reference
    areas = None
    if series is not None:
        areas = attempt(lambda: np.asarray(auc_intervals(*series, inf.interval), dtype=float),
                        printed)
    source = "vlastní integrátor" if run.numerical is not None else "solve_ivp"
    print(f"AUC [mg·h/l] po dávkovacích intervalech (lichoběžníková metoda, {source}; "
          "přesně z bilance látky):")
    for k, exact_area in enumerate(exact_areas):
        value = (f"{areas[k]:10.4f}" if areas is not None and k < len(areas)
                 else f"{'–':>10}")
        print(f"  {k * inf.interval:5g}–{(k + 1) * inf.interval:<5g} h  {value}  "
              f"(přesně {exact_area:.4f})")
    total = f"{np.sum(areas):.4f}" if areas is not None else "–"
    print(f"  celkem 0–{n * inf.interval:g} h: {total} (přesně {np.sum(exact_areas):.4f}); "
          f"interval v ustáleném stavu = AUC jedné dávky 0–∞ = D/(Vd·ke) = "
          f"{inf.dose / (dosing.volume * dosing.ke):.4f}")
    conc = Panel(f"Koncentrace v plazmě, {fmt_g(inf.dose, 6)} mg á {fmt_g(inf.interval, 6)} h",
                 "c [mg/l]",
                 dosed_curves(cfg, run, "c(t)", colors.get("numerical", "blue"),
                              colors.get("reference", "red")))
    t_fine = fine_grid(inf.t_end)
    conc.exact.append((t_fine, exact(t_fine)))
    if run.reference is not None and accurate_reference(cfg.reference):
        conc.exact.append(run.reference)
    rate_panel = Panel("Přívod léčiva", "u [mg/(l·h)]",
                       [Curve(edges, np.append(rates, rates[-1]), "u(t) = k0/Vd", "step",
                              colors.get("dosing", "black"))])
    plot_panels(cfg.plotting, out_dir, "cv05_opakovana_infuze",
                f"Opakovaná infúze: {inf.name}", [conc, rate_panel])


def phase_renal(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 3: výpadek funkce ledvin, bez úpravy a s úpravou dávkování (zadání 5)."""
    rn, inf = cfg.renal, cfg.infusion
    if not rn.enabled:
        print("\n== Výpadek funkce ledvin: přeskočeno (renal.enabled: false; viz "
              "experimenty s léčivem Meronem) ==")
        return
    print(f"\n== Výpadek funkce ledvin: {inf.name} ==")
    printed: set[str] = set()
    normal = infusion_dosing(cfg)
    cases = [("normální funkce", 1.0, normal, normal)]
    for factor, fraction, interval in zip(rn.auc_factors, rn.dose_fractions, rn.intervals):
        same = Dosing(normal.volume, normal.ke / factor, normal.dose, normal.infusion_time,
                      normal.interval)
        adjusted = Dosing(normal.volume, normal.ke / factor, normal.dose * fraction,
                          normal.infusion_time, interval)
        cases.append((f"CL/{factor:g}", factor, same, adjusted))
    daily_normal = 24.0 / normal.interval * normal.dose / (normal.volume * normal.ke)
    print("Clearance klesne tolikrát, kolikrát vzroste AUC; distribuční objem se nemění.")
    print(f"{'stupeň':>16}  {'CL [ml/min]':>11}  {'t½ [h]':>7}  {'dávkování':>16}  "
          f"{'c_max,ss':>9}  {'c_min,ss':>9}  {'AUC/24 h':>9}  {'poměr':>6}")
    panels = {False: Panel("Bez úpravy dávkování", "c [mg/l]"),
              True: Panel("S úpravou dávkování", "c [mg/l]")}
    palette = [cfg.plotting.colors.get(f"renal{i}", default)
               for i, default in enumerate(("black", "blue", "orange", "red"))]
    for index, (label, factor, same, adjusted) in enumerate(cases):
        # Clearance ze zadání (ml/min); bez ní (zadaná ke) se sloupec nevyplní.
        clearance = (f"{inf.clearance / factor:.4g}" if inf.clearance is not None else "–")
        color = palette[index % len(palette)]
        for adjust, dosing in ((False, same), (True, adjusted)):
            if index == 0 and adjust:
                dosing = normal
            top, bottom = steady_state(dosing.rate, dosing.infusion_time, dosing.interval,
                                       dosing.ke)
            daily = 24.0 / dosing.interval * dosing.dose / (dosing.volume * dosing.ke)
            scheme = f"{dosing.dose:g} mg á {dosing.interval:g} h"
            if not (index == 0 and adjust):
                print(f"{label + (' s úpravou' if adjust else ''):>16}  {clearance:>11}  "
                      f"{half_life(dosing.ke):>7.3f}  {scheme:>16}  {top:>9.3f}  {bottom:>9.3f}  "
                      f"{daily:>9.1f}  {daily / daily_normal:>6.2f}")
            edges, rates = dosing.schedule(rn.t_end)
            u_check = attempt(lambda: dosing.rate_function()(0.0), printed)
            if u_check is None:
                return
            t_fine = fine_grid(rn.t_end)
            exact_c = exact_piecewise(t_fine, edges, rates, 0.0, dosing.ke)
            run_own = attempt(lambda: integrate(
                own_solver(load_integrator(cfg.solver.method), cfg.solver.h),
                lambda t, y, u: one_compartment_rhs(t, y, u, dosing.ke),
                dosing.rate_function(), np.zeros(1), edges, rn.t_end, cfg.solver.split),
                printed)
            text = f"{label.replace('.', ',')}, {scheme}"
            panel = panels[adjust]
            panel.exact.append((t_fine, exact_c))
            if run_own is not None:
                t, y = run_own
                panel.curves.append(Curve(t, np.asarray(y)[:, 0], text, "numerical", color))
            else:   # bez vlastního integrátoru: přesné řešení po úsecích
                panel.curves.append(Curve(t_fine, exact_c, text + " (přesně)", "analytical",
                                          color))
    print(f"Ustálené hodnoty jsou přesné (vzorec ustáleného stavu); grafy: "
          f"{describe_solver(cfg)}, 0–{rn.t_end:g} h.")
    plot_panels(cfg.plotting, out_dir, "cv05_vypadek_ledvin",
                f"Výpadek funkce ledvin: {inf.name}", [panels[False], panels[True]])


def phase_loading(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 4: úvodní dávka a udržovací infúze (experimenty s teofylinem)."""
    ld = cfg.loading
    colors = cfg.plotting.colors
    if not ld.enabled:
        print("\n== Úvodní dávka a udržovací infúze: přeskočeno (loading.enabled: false; "
              "viz experimenty s teofylinem) ==")
        return
    print(f"\n== Úvodní dávka a udržovací infúze: {ld.name} ==")
    printed: set[str] = set()
    ke = LN2 / ld.half_life
    c0 = ld.salt_factor * ld.loading_dose / ld.volume_per_kg
    rates = np.array([ld.salt_factor * r / ld.volume_per_kg for r in ld.rates])
    edges = np.append(np.asarray(ld.rate_times, dtype=float), ld.t_end)
    print(f"t½ = {ld.half_life:g} h, ke = ln 2/t½ = {ke:.5f} h^-1; Vd = {ld.volume_per_kg:g} "
          f"l/kg; podíl účinné látky S = {ld.salt_factor:.4f}")
    print(f"Úvodní dávka {ld.loading_dose:g} mg/kg: c(0) = S·D/Vd = {c0:.4f} mg/l")
    for start, r, u in zip(ld.rate_times, ld.rates, rates):
        print(f"Od t = {start:g} h infúze {r:g} mg/(kg·h): u = S·r/Vd = {u:.5f} mg/(l·h), "
              f"ustálená koncentrace u/ke = {u / ke:.4f} mg/l")

    def rate(t: float) -> float:
        index = int(np.searchsorted(edges, t, side="right")) - 1
        return float(rates[min(max(index, 0), len(rates) - 1)])

    def exact(t: np.ndarray) -> np.ndarray:
        return exact_piecewise(t, edges, rates, c0, ke)

    run = run_dosed(cfg, rate, c0, edges, ld.t_end, ke, printed)
    report_deviation(cfg, run, exact, "mg/l")
    times = np.array([t for t in (1.0, 12.0, 24.0, 48.0, 72.0) if t <= ld.t_end])
    print("Přesné řešení: " + ", ".join(f"c({t:g} h) = {c:.3f}" for t, c in
                                        zip(times, exact(times))) + " mg/l")
    t_fine = fine_grid(ld.t_end)
    c_fine = exact(t_fine)
    inside = (c_fine >= ld.target_low) & (c_fine <= ld.target_high)
    c_range = exact(np.union1d(t_fine, edges))  # extrémy leží i na hranách změny přívodu
    print(f"Terapeutické rozmezí {ld.target_low:g}–{ld.target_high:g} mg/l: přesné řešení "
          f"v něm leží {np.mean(inside) * 100:.1f} % času 0–{ld.t_end:g} h, rozsah "
          f"{c_range.min():.3f}–{c_range.max():.3f} mg/l")
    panel = Panel(f"Koncentrace v plazmě, {ld.name}", "c [mg/l]",
                  dosed_curves(cfg, run, "c(t)", colors.get("numerical", "blue"),
                               colors.get("reference", "red")), [(t_fine, c_fine)])
    for value in (ld.target_low, ld.target_high):
        panel.curves.append(Curve(np.array([0.0, ld.t_end]), np.array([value, value]),
                                  "terapeutické rozmezí", "limit",
                                  colors.get("target", "green")))
    plot_panels(cfg.plotting, out_dir, "cv05_uvodni_davka",
                f"Úvodní dávka a udržovací infúze: {ld.name}", [panel])


def range_status(value: float, low: float, high: float) -> str:
    """Vrátí „OK“/„MIMO“ pro rozmezí, nebo relativní odchylku pro jedinou hodnotu."""
    if low == high:
        return f"odchylka {(value - low) / low * 100:+.1f} %"
    return "OK" if low <= value <= high else "MIMO"


def report_table(t: np.ndarray, c: np.ndarray, low: list[float], high: list[float],
                 unit: str) -> int:
    """Vypíše koncentrace v časech tabulky a jejich srovnání s tabulkou; vrátí počet
    hodnot mimo rozmezí."""
    outside = 0
    for ti, ci, lo, hi in zip(t, c, low, high):
        status = range_status(float(ci), lo, hi)
        outside += status == "MIMO"
        bounds = f"{lo:g}" if lo == hi else f"{lo:g}–{hi:g}"
        print(f"  t = {ti:4g} h: c = {ci:9.4f} {unit}  (tabulka {bounds})  {status}")
    return outside


def report_window(title: str, value: float, window: list[float], unit: str) -> None:
    """Vypíše hodnotu a její srovnání se zadaným rozmezím (prázdné = bez srovnání)."""
    text = f"{title} = {value:.4f} {unit}"
    if window:
        low, high = window
        bounds = (f"srovnávací hodnota {low:g}" if low == high
                  else f"zadání {low:g}–{high:g}")
        text += f"  ({bounds} {unit})  {range_status(value, low, high)}"
    print(text)


def phase_intramuscular(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 5: nitrosvalová injekce, model sval → plazma (úkoly 6, 7; zadání 6;
    Simulink mbe_cv5_intramuskularni_reseni)."""
    im = cfg.intramuscular
    colors = cfg.plotting.colors
    unit = f"{im.unit}/ml"
    c0 = im.dose / (ML_PER_L * im.volume)
    print(f"\n== Nitrosvalová injekce, model sval → plazma: {im.name} ==")
    print("dc_sv/dt = −k12·c_sv,  dc_pl/dt = k12·c_sv − ke·c_pl")
    print(f"Dávka {im.dose:g} {im.unit}, V = {im.volume:g} l ({im.volume / im.weight:.4g} l/kg "
          f"při {im.weight:g} kg): c_sv(0) = D/V = {c0:.4f} {unit}; k12 = {im.k12:g} h^-1, "
          f"ke = {im.ke:g} h^-1")
    printed: set[str] = set()
    y0 = np.array([c0, 0.0])

    def f(t: float, y: np.ndarray) -> np.ndarray:
        return im_rhs(t, y, im.k12, im.ke)

    numerical = attempt(lambda: own_solver(load_integrator(cfg.solver.method),
                                           cfg.solver.h)(f, (0.0, im.t_end), y0), printed)
    reference = attempt(lambda: reference_solver(cfg.reference)(f, (0.0, im.t_end), y0),
                        printed)
    t_fine = fine_grid(im.t_end)
    bateman = attempt(lambda: np.asarray(bateman_concentration(t_fine, c0, im.k12, im.ke),
                                         dtype=float), printed)
    table_t = np.asarray(im.table_t, dtype=float)
    if bateman is not None:
        for title, series in ((describe_solver(cfg), numerical),
                              (f"solve_ivp ({describe_reference(cfg.reference)})", reference)):
            if series is not None:
                t, y = series
                exact_pl = np.asarray(bateman_concentration(t, c0, im.k12, im.ke), dtype=float)
                print(f"  {title}: největší odchylka c_pl od Batemanovy rovnice "
                      f"{float(np.max(np.abs(np.asarray(y)[:, 1] - exact_pl))):.3g} {unit}")
        c_table = np.asarray(bateman_concentration(table_t, c0, im.k12, im.ke), dtype=float)
        source = "Batemanova rovnice"
    elif numerical is not None or reference is not None:
        t, y = numerical or reference
        c_table = np.interp(table_t, t, np.asarray(y)[:, 1])
        source = "simulace"
    else:
        c_table = None
    if c_table is not None:
        print(f"Koncentrace v plazmě v časech tabulky ({source}):")
        outside = report_table(table_t, c_table, im.table_low, im.table_high, unit)
        if any(lo != hi for lo, hi in zip(im.table_low, im.table_high)):
            print(f"  mimo rozmezí tabulky: {outside} z {len(table_t)}")
    t_max = attempt(lambda: peak_time(im.k12, im.ke), printed)
    if t_max is not None:
        report_window("Čas maxima t_max", t_max, im.peak_time_range, "h")
        print(f"  t_max = {t_max * MINUTES_PER_HOUR:.2f} min")
        if bateman is not None:
            c_peak = float(np.asarray(bateman_concentration(t_max, c0, im.k12, im.ke)))
            print(f"Maximální koncentrace c_max = {c_peak:.4f} {unit}")
    t_half = attempt(lambda: half_life(im.ke), printed)
    if t_half is not None:
        report_window("Biologický poločas eliminace ln 2/ke", t_half, im.half_life_range, "h")
    print(f"AUC (0 až ∞) = D/(V·ke) = {c0 / im.ke:.4f} {unit}·h (nezávisí na k12)")
    plasma = Panel("Koncentrace v plazmě c_pl", f"c [{unit}]")
    detail = Panel(f"Koncentrace v plazmě c_pl, detail od {fmt_g(DETAIL_FROM * im.t_end)} h "
                   "(logaritmická osa)", f"c [{unit}]", t_from=DETAIL_FROM * im.t_end,
                   log_y=True)
    muscle = Panel("Léčivo ve svalu c_sv = M_sv/V", f"c [{unit}]")
    for series, kind, color, label in (
            (numerical, "numerical", colors.get("numerical", "blue"), numerical_label(cfg)),
            (reference, "reference", colors.get("reference", "red"), "solve_ivp")):
        if series is not None:
            t, y = series
            plasma.curves.append(Curve(t, np.asarray(y)[:, 1], f"c_pl ({label})", kind, color))
            muscle.curves.append(Curve(t, np.asarray(y)[:, 0], f"c_sv ({label})", kind, color))
    if reference is not None and accurate_reference(cfg.reference):
        plasma.exact.append((reference[0], np.asarray(reference[1])[:, 1]))
        muscle.exact.append((reference[0], np.asarray(reference[1])[:, 0]))
    if bateman is not None:
        plasma.curves.append(Curve(t_fine, bateman, "Batemanova rovnice", "analytical",
                                   colors.get("analytical", "black")))
        plasma.exact.append((t_fine, bateman))
    if plasma.curves:
        plasma.curves += table_curves(im.table_t, im.table_low, im.table_high,
                                      colors.get("table", "green"))
        detail.curves, detail.exact = plasma.curves, plasma.exact
    plot_panels(cfg.plotting, out_dir, "cv05_intramuskularni",
                f"Nitrosvalová injekce: {im.name}", [plasma, detail, muscle])


def phase_fit(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 6: odhad parametrů Batemanovy rovnice z tabulky (rozšiřující úkol, D46 b)."""
    im = cfg.intramuscular
    colors = cfg.plotting.colors
    unit = f"{im.unit}/ml"
    t = np.asarray(im.table_t, dtype=float)
    low, high = np.asarray(im.table_low), np.asarray(im.table_high)
    c = 0.5 * (low + high)
    data = ("hodnoty tabulky" if np.array_equal(low, high) else "středy rozmezí tabulky")
    print(f"\n== Odhad parametrů Batemanovy rovnice (rozšiřující úkol): {im.name} ==")
    print(f"Data: {data}; kritérium Σ (ln c_model − ln c_i)²; počáteční "
          f"odhad c0, k12, ke = {', '.join(f'{v:g}' for v in cfg.fit.initial)}")
    c0, k12, ke = fit_parameters(t, c, tuple(cfg.fit.initial))
    model = np.asarray(bateman_concentration(t, c0, k12, ke), dtype=float)
    residual = float(np.sum((np.log(model) - np.log(c)) ** 2))
    print(f"Výsledek: c0 = {c0:.4f} {unit}, k12 = {k12:.4f} h^-1, ke = {ke:.4f} h^-1, "
          f"součet čtverců {residual:.6g}")
    volume = im.dose / (ML_PER_L * c0)
    clearance = ke * volume
    branches = [("nalezená větev", c0, k12, ke), ("záměna k12 ↔ ke (flip-flop)",
                                                  c0 * k12 / ke, ke, k12)]
    for title, cc, a, e in branches:
        v = im.dose / (ML_PER_L * cc)
        print(f"  {title}: k12 = {a:.4f}, ke = {e:.4f} h^-1, t½ = ln 2/ke = {half_life(e):.4f} h, "
              f"V = {v:.4f} l ({v / im.weight:.4f} l/kg), CL = ke·V = {e * v:.4f} l/h")
    print(f"Obě větve dávají stejnou křivku; jednoznačně určené jsou jen CL = {clearance:.4f} "
          f"l/h a AUC = D/CL = {c0 / ke:.4f} {unit}·h, čas maxima "
          f"{peak_time(k12, ke) * MINUTES_PER_HOUR:.2f} min.")
    print("Koncentrace odhadnutého modelu v časech tabulky:")
    report_table(t, model, im.table_low, im.table_high, unit)
    t_fine = fine_grid(im.t_end)
    fitted = np.asarray(bateman_concentration(t_fine, c0, k12, ke), dtype=float)
    panel = Panel("Koncentrace v plazmě", f"c [{unit}]",
                  [Curve(t_fine, fitted, "odhadnutý model", "analytical",
                         colors.get("analytical", "black")),
                   *table_curves(im.table_t, im.table_low, im.table_high,
                                 colors.get("table", "green")),
                   Curve(t, c, "data pro odhad", "fitdata", colors.get("fit", "purple"))])
    plot_panels(cfg.plotting, out_dir, "cv05_odhad_parametru",
                f"Odhad parametrů: {im.name}", [panel])


PHASES = (phase_basic, phase_infusion, phase_renal, phase_loading, phase_intramuscular,
          phase_fit)
