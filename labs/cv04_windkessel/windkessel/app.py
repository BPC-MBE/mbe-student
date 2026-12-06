"""Fáze cvičení 4; spouští je ``main.py`` v pořadí podle zadání.

Každá fáze si spočítá, co potřebuje, a nedokončený úkol (``NotImplementedError``)
ukončí jen tuto fázi. Simulace modelů jsou výjimkou: nedokončený vlastní integrátor nebo
divergenci ``solve_ivp`` fáze vypíše a pokračuje s tím, co už funguje (např. vykreslí
řešení ``solve_ivp``, i když ``integrators.py`` ještě není doplněný).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

import numpy as np
from scipy.integrate import quad

from .config import AppConfig, ReferenceConfig
from .model import cumulative_volume, regulated_amplitude, stroke_volume_analytic
from .plotting import (fmt_g, plot_backflow, plot_cells, plot_cycles, plot_model,
                       plot_vasodilation, plot_volume)
from .solver import (MODELS, SECONDS_PER_MINUTE, DivergenceError, WindkesselParams,
                     cell_params, flow_of, load_integrator, model_params, sample_grid,
                     simulate, simulate_reference)

METHOD_LABELS = {"euler": "Eulerova metoda", "rk2": "Rungeova-Kuttova metoda 2. řádu",
                 "rk4": "Rungeova-Kuttova metoda 4. řádu"}
SHORT_LABELS = {"euler": "Euler", "rk2": "RK2", "rk4": "RK4"}
ML_PER_L = 1000.0

Result = TypeVar("Result")
Series = tuple[np.ndarray, np.ndarray]


@dataclass
class ModelRun:
    """Výsledky simulace jednoho modelu: vlastní integrátor, solve_ivp a přesné řešení."""

    numerical: Series | None        # (t, y) vlastním integrátorem
    reference: Series | None        # (t, y) funkcí solve_ivp
    outputs: dict[str, np.ndarray] | None   # Q, P, … na mřížce vlastního integrátoru
    ref_outputs: dict[str, np.ndarray] | None


# Řešení solve_ivp je přesná reference (meze os a divergence v grafech, D77) jen s omezeným
# krokem a tolerancí nejvýše jako v zadání (Simulink: RelTol 1e-3, MaxStep 0,01 s). Bez
# omezení kroku má odchylku až 9,5 mmHg (experiment reference_no_max_step).
REFERENCE_MAX_RTOL = 1e-3


def accurate_reference(ref: ReferenceConfig) -> bool:
    """True, je-li řešení solve_ivp s konfigurací ``ref`` přesnou referencí: omezený krok
    (``max_step`` > 0) a ``rtol`` nejvýše ``REFERENCE_MAX_RTOL``."""
    return ref.max_step > 0 and ref.rtol <= REFERENCE_MAX_RTOL


def describe_reference(ref: ReferenceConfig) -> str:
    """Vrátí popis nastavení solve_ivp pro výpis (metoda, tolerance, největší krok)."""
    text = f"{ref.method}, rtol = {ref.rtol:g}, atol = {ref.atol:g}"
    return text + (f", max_step = {ref.max_step:g} s" if ref.max_step > 0 else "")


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


def last_period(t: np.ndarray, p: np.ndarray, period: float) -> tuple[np.ndarray, np.ndarray]:
    """Vrátí časy a hodnoty v poslední periodě, tj. přesně na intervalu [t_end − T, t_end].

    Hodnota v počátečním čase t_end − T, který obecně neleží na mřížce, se lineárně
    interpoluje, takže délka okna nezávisí na kroku výstupu.
    """
    start = t[-1] - period
    k = int(np.searchsorted(t, start, side="right"))
    tt = np.concatenate(([start], t[k:]))
    pp = np.concatenate(([np.interp(start, t, p)], p[k:]))
    return tt, pp


def pressure_summary(t: np.ndarray, p: np.ndarray, period: float) -> tuple[float, float, float]:
    """Vrátí systolický (největší), diastolický (nejmenší) a střední tlak v poslední periodě.

    Střední tlak je integrál tlaku přes jednu periodu (lichoběžníková metoda) dělený
    periodou.
    """
    tt, pp = last_period(t, p, period)
    mean = float(np.sum(np.diff(tt) * (pp[:-1] + pp[1:]) / 2) / period)
    return float(np.max(pp)), float(np.min(pp)), mean


def fmt_pressure(t: np.ndarray, p: np.ndarray, period: float) -> str:
    """Vrátí text se systolickým, diastolickým a středním tlakem v poslední periodě."""
    sys_p, dia_p, mean = pressure_summary(t, p, period)
    return (f"systolický {sys_p:.2f} mmHg, diastolický {dia_p:.2f} mmHg, "
            f"střední {mean:.2f} mmHg")


def run_model(name: str, params: WindkesselParams, cfg: AppConfig, printed: set[str],
              method: str | None = None) -> ModelRun:
    """Simuluje model vlastním integrátorem a funkcí solve_ivp; vypíše, co nejde spočítat."""
    spec = MODELS[name]
    f = spec.make_rhs(params)
    y0 = np.array(params.y0)
    t_end = cfg.time.t_end
    method = method or cfg.solver.method
    numerical = attempt(lambda: simulate(load_integrator(method), f, y0, t_end, cfg.solver.h),
                        printed)
    reference = attempt(lambda: simulate_reference(f, y0, None, cfg.reference, t_end=t_end),
                        printed)
    outputs = ref_outputs = None
    if numerical is not None:
        outputs = attempt(lambda: spec.outputs(*numerical, params), printed)
    if reference is not None:
        ref_outputs = attempt(lambda: spec.outputs(*reference, params), printed)
    return ModelRun(numerical, reference, outputs, ref_outputs)


def report_model(name: str, params: WindkesselParams, run: ModelRun, cfg: AppConfig,
                 printed: set[str]) -> None:
    """Vypíše tlaky v poslední periodě a odchylky od přesného (analytického) řešení."""
    spec = MODELS[name]
    period = params.period
    label = f"{METHOD_LABELS[cfg.solver.method]}, h = {cfg.solver.h:g} s"
    for title, series, outputs in ((label, run.numerical, run.outputs),
                                   (f"solve_ivp ({describe_reference(cfg.reference)})",
                                    run.reference, run.ref_outputs)):
        if series is None or outputs is None:
            continue
        t, y = series
        print(f"{title}: {len(t)} bodů; poslední perioda: {fmt_pressure(t, outputs['P'], period)}")
        exact = spec.exact(t, params)
        exact_out = attempt(lambda: spec.outputs(t, exact, params), printed)
        if exact_out is not None:
            dev = float(np.max(np.abs(outputs["P"] - exact_out["P"])))
            print(f"  největší odchylka tlaku P od analytického řešení: {dev:.3g} mmHg")


@dataclass(frozen=True)
class Notch:
    """Dikrotický zářez: první lokální minimum tlaku po konci systoly a následné maximum."""

    t_min: float    # čas minima od konce systoly [s]
    p_min: float    # tlak v minimu [mmHg]
    t_max: float    # čas následného maxima od konce systoly [s]
    p_max: float    # tlak v maximu [mmHg]

    @property
    def rise(self) -> float:
        """Vzestup tlaku za zářezem (hloubka zářezu) [mmHg]."""
        return self.p_max - self.p_min


def end_of_systole(t: np.ndarray, period: float) -> float:
    """Vrátí čas konce systoly v poslední celé periodě simulace [s]."""
    return (np.floor(t[-1] / period + 1e-9) - 1 + 0.5) * period


def notch_summary(t: np.ndarray, p: np.ndarray, t_start: float,
                  t_stop: float) -> Notch | None:
    """Najde dikrotický zářez tlaku p(t) na intervalu [t_start, t_stop].

    Zářez je první lokální minimum, za kterým tlak roste, a nejbližší následné lokální
    maximum. Klesá-li tlak na celém intervalu (zlom průběhu bez lokálního minima),
    vrátí None.
    """
    mask = (t >= t_start - 1e-12) & (t <= t_stop + 1e-12)
    tt, pp = t[mask], p[mask]
    rising = np.flatnonzero(np.diff(pp) > 0)
    if rising.size == 0:
        return None
    i = int(rising[0])                          # p[i] je lokální minimum
    falling = np.flatnonzero(np.diff(pp[i:]) < 0)
    j = i + (int(falling[0]) if falling.size else len(pp) - 1 - i)   # následné maximum
    return Notch(float(tt[i] - t_start), float(pp[i]), float(tt[j] - t_start), float(pp[j]))


def backflow_volumes(params: WindkesselParams) -> tuple[float, float]:
    """Vrátí regurgitovaný objem a čistý tepový objem [l] (integrály funkcí quad).

    Regurgitovaný objem je velikost integrálu záporného průtoku od konce systoly T/2 do
    T/2 + d, čistý tepový objem integrál průtoku přes celou periodu.
    """
    q = flow_of(params)
    half, d = params.period / 2, params.backflow_duration
    back, _ = quad(lambda t: float(q(t)), half, half + d)
    net, _ = quad(lambda t: float(q(t)), 0.0, params.period, points=[half, half + d])
    return -back, net


@dataclass(frozen=True)
class CellSummary:
    """Tlaky v buňkách dvoubuněčného modelu v poslední celé periodě."""

    sys1: float     # systolický tlak P1 (aorta) [mmHg]
    dia1: float     # diastolický tlak P1 [mmHg]
    mean1: float    # střední tlak P1 [mmHg]
    sys2: float     # systolický tlak P2 (periferie) [mmHg]
    dia2: float     # diastolický tlak P2 [mmHg]
    mean2: float    # střední tlak P2 [mmHg]
    delay: float    # zpoždění maxima P2 za maximem P1 [s]

    @property
    def pulse1(self) -> float:
        """Pulsový tlak v aortě (systolický − diastolický) [mmHg]."""
        return self.sys1 - self.dia1

    @property
    def pulse2(self) -> float:
        """Pulsový tlak na periferii [mmHg]."""
        return self.sys2 - self.dia2


def cell_summary(t: np.ndarray, p1: np.ndarray, p2: np.ndarray, period: float) -> CellSummary:
    """Vrátí tlaky P1 a P2 v poslední celé periodě [k·T, (k + 1)·T] (od začátku systoly)
    a zpoždění maxima P2 za maximem P1.

    Střední tlak je integrál přes periodu dělený T (lichoběžníková metoda); hodnoty
    v okrajích periody, které obecně neleží na mřížce, se lineárně interpolují.
    """
    k = np.floor(t[-1] / period + 1e-9) - 1
    start, stop = k * period, (k + 1) * period
    inner = (t > start) & (t < stop)
    tt = np.concatenate(([start], t[inner], [stop]))
    values = []
    for p in (p1, p2):
        pp = np.concatenate(([np.interp(start, t, p)], p[inner], [np.interp(stop, t, p)]))
        mean = float(np.sum(np.diff(tt) * (pp[:-1] + pp[1:]) / 2) / period)
        values.append((float(np.max(pp)), float(np.min(pp)), mean, float(tt[np.argmax(pp)])))
    (s1, d1, m1, t1), (s2, d2, m2, t2) = values
    return CellSummary(s1, d1, m1, s2, d2, m2, t2 - t1)


def phase_wk2(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 1: dvouprvkový model (zadání a, b; model v Simulinku, bod 2, 3)."""
    m = cfg.wk2
    params = model_params(m)
    print(f"== {MODELS['wk2'].title} ==")
    print("dP/dt = −1/(R·C)·P + Q/C")
    print(f"Parametry: R = {m.R:g} mmHg·min/l = {params.R:g} mmHg·s/l, C = {m.C:g} l/mmHg, "
          f"Qm = {m.q_max:g} l/min, TF = {m.heart_rate:g} min^-1 (perioda "
          f"{params.period:.4g} s), P(0) = {m.P0:g} mmHg")
    tau = params.R * params.C
    print(f"Časová konstanta τ = R·C = {tau:.4g} s: v diastole (Q = 0) tlak klesá "
          f"exponenciálně, P(t) = P(td)·exp(−(t − td)/τ).")
    printed: set[str] = set()
    run = run_model("wk2", params, cfg, printed)
    report_model("wk2", params, run, cfg, printed)
    if run.outputs is not None:
        t, p = run.numerical[0], run.outputs["P"]
        # Poslední celá diastola: od poloviny poslední periody do jejího konce.
        start = (np.floor(t[-1] / params.period) - 0.5) * params.period
        mask = (t >= start) & (t <= start + params.period / 2)
        if np.count_nonzero(mask) > 1:
            td, pd = t[mask][0], p[mask][0]
            decay = pd * np.exp(-(t[mask] - td) / tau)
            print(f"Diastola od t = {td:.4g} s: tlak klesne z {pd:.2f} na {p[mask][-1]:.2f} mmHg; "
                  "největší odchylka od exponenciály P(td)·exp(−(t − td)/τ) "
                  f"{float(np.max(np.abs(p[mask] - decay))):.3g} mmHg")
    plot_model(cfg.plotting, out_dir, "wk2", MODELS["wk2"].title, run.numerical,
               run.outputs, run.reference, run.ref_outputs,
               f"{SHORT_LABELS[cfg.solver.method]}, h = {fmt_g(cfg.solver.h)} s",
               cfg.reference.method, accurate_reference(cfg.reference))


def volumes(params: WindkesselParams, t_end: float, h: float) -> tuple[np.ndarray, np.ndarray,
                                                                        np.ndarray, float, float]:
    """Vrátí časy, průtok, objem V(t), tepový objem [l] a minutový objem [l/min]."""
    t = sample_grid(t_end, h)
    q = np.asarray(flow_of(params)(t), dtype=float)
    v = np.asarray(cumulative_volume(t, q), dtype=float)
    if v.shape != t.shape:
        raise NotImplementedError(
            f"Úkol: Funkce cumulative_volume vrací pole tvaru {v.shape}, ne {t.shape} "
            "(objem v každém čase t, první hodnota 0). Opravte ji (windkessel/model.py).")
    stroke = float(np.interp(params.period, t, v) - v[0])
    minute = float((v[-1] - v[0]) / t_end * SECONDS_PER_MINUTE)
    return t, q, v, stroke, minute


def phase_volumes(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 2: tepový a minutový objem integrací průtoku (zadání c)."""
    vc = cfg.volumes
    print(f"\n== Tepový a minutový objem: integrace průtoku Q(t) přes {vc.t_end:g} s, "
          f"krok {cfg.solver.h:g} s ==")
    print(f"{'model':>6}  {'Qm [l/min]':>10}  {'TF [min^-1]':>11}  {'TO [ml]':>9}  "
          f"{'MO [l/min]':>10}  {'TO analyticky [ml]':>18}  {'MO = TO·TF [l/min]':>18}")
    plotted = None
    for name in ("wk2", "wk3", "wk4"):
        m = getattr(cfg, name)
        params = model_params(m)
        t, q, v, stroke, minute = volumes(params, vc.t_end, cfg.solver.h)
        exact = stroke_volume_analytic(m.q_max, m.heart_rate)
        print(f"{name.upper():>6}  {m.q_max:>10g}  {m.heart_rate:>11g}  "
              f"{stroke * ML_PER_L:>9.2f}  {minute:>10.4f}  {exact * ML_PER_L:>18.2f}  "
              f"{exact * m.heart_rate:>18.4f}")
        if plotted is None:
            plotted = (t, q, v, stroke, params.period)
    if plotted is not None:
        plot_volume(cfg.plotting, out_dir, *plotted)
    # Ověření amplitudy po regulaci (zadání d): numericky integrovaný TO se nemá změnit.
    base, vd = cfg.wk2, cfg.vasodilation
    q_reg = regulated_amplitude(base.q_max, base.heart_rate, vd.heart_rate)
    params = model_params(replace(base, q_max=q_reg, heart_rate=vd.heart_rate))
    _, _, _, stroke, minute = volumes(params, vc.t_end, cfg.solver.h)
    label = "WK2'"
    print(f"{label:>6}  {q_reg:>10.4g}  {vd.heart_rate:>11g}  {stroke * ML_PER_L:>9.2f}  "
          f"{minute:>10.4f}")
    print("WK2' = dvouprvkový model po regulaci: TF' = vasodilation.heart_rate, amplituda Qm' "
          "z funkce regulated_amplitude (TO se nemá změnit).")


def stroke_volume_quad(params: WindkesselParams) -> float:
    """Vrátí tepový objem [l]: integrál průtoku Q(t) přes jednu periodu (funkce quad).

    Fáze vazodilatace tak nezávisí na úkolu 1 c (cumulative_volume,
    stroke_volume_analytic), potřebuje jen průtok Q(t) a pravou stranu modelu.
    """
    q = flow_of(params)
    value, _ = quad(lambda t: float(q(t)), 0.0, params.period, points=[params.period / 2])
    return value


def phase_vasodilation(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 3: vazodilatace a odpověď regulačních mechanismů, 2WK (zadání d)."""
    base, vd = cfg.wk2, cfg.vasodilation
    print("\n== Vazodilatace a regulace (2WK) ==")
    printed: set[str] = set()
    cases = [("původní stav", base), ("vazodilatace", replace(base, R=vd.R))]
    q_max = attempt(lambda: regulated_amplitude(base.q_max, base.heart_rate, vd.heart_rate),
                    printed)
    if q_max is not None:
        print(f"Regulace: TF = {vd.heart_rate:g} min^-1, Qm = {q_max:.4g} l/min (amplituda "
              "dopočtená funkcí regulated_amplitude tak, aby se tepový objem nezměnil)")
        cases.append(("vazodilatace a regulace", replace(base, R=vd.R,
                                                         heart_rate=vd.heart_rate,
                                                         q_max=q_max)))
    curves, reference = [], []
    accurate = accurate_reference(cfg.reference)
    for label, m in cases:
        params = model_params(m)
        stroke = stroke_volume_quad(params)
        run = run_model("wk2", params, cfg, printed)
        line = (f"{label}: R = {m.R:g} mmHg·min/l, TF = {m.heart_rate:g} min^-1, "
                f"Qm = {m.q_max:.4g} l/min; TO = {stroke * ML_PER_L:.2f} ml, "
                f"MO = {stroke * m.heart_rate:.3f} l/min")
        if run.outputs is not None:
            t = run.numerical[0]
            line += "\n  " + fmt_pressure(t, run.outputs["P"], params.period)
            curves.append((label, t, run.outputs["P"]))
        if run.ref_outputs is not None and accurate:
            reference.append((run.reference[0], run.ref_outputs["P"]))
        print(line)
    if curves:
        plot_vasodilation(cfg.plotting, out_dir, curves, reference)


def phase_wk3(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 4: tříprvkový model (zadání e; model v Simulinku, bod 5)."""
    m = cfg.wk3
    params = model_params(m)
    print(f"\n== {MODELS['wk3'].title} ==")
    print("dP2/dt = −1/(R·C)·P2 + Q/C,  P = P2 + R1·Q")
    print(f"Parametry: R = {m.R:g} mmHg·min/l, C = {m.C:g} l/mmHg, R1 = {m.R1:g} mmHg·min/l, "
          f"Qm = {m.q_max:g} l/min, TF = {m.heart_rate:g} min^-1, P2(0) = {m.P0:g} mmHg")
    printed: set[str] = set()
    run = run_model("wk3", params, cfg, printed)
    report_model("wk3", params, run, cfg, printed)
    plot_model(cfg.plotting, out_dir, "wk3", MODELS["wk3"].title, run.numerical,
               run.outputs, run.reference, run.ref_outputs,
               f"{SHORT_LABELS[cfg.solver.method]}, h = {fmt_g(cfg.solver.h)} s",
               cfg.reference.method, accurate_reference(cfg.reference))


def phase_wk4(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 5: čtyřprvkový model (model v Simulinku „Čtyřprvkový model“, D47)."""
    m = cfg.wk4
    params = model_params(m)
    print(f"\n== {MODELS['wk4'].title} ==")
    print("dP2/dt = −1/(R·C)·P2 + Q/C,  dQL/dt = R1/L·(Q − QL),  P = P2 + R1·(Q − QL)")
    print(f"Parametry: R = {m.R:g} mmHg·min/l, C = {m.C:g} l/mmHg, R1 = {m.R1:g} mmHg·min/l, "
          f"L = {m.L:.4g} mmHg·min²/l = {params.L:.4g} mmHg·s²/l (R1/L = "
          f"{params.R1 / params.L:.4g} s^-1), Qm = {m.q_max:g} l/min, "
          f"TF = {m.heart_rate:g} min^-1")
    printed: set[str] = set()
    run = run_model("wk4", params, cfg, printed)
    report_model("wk4", params, run, cfg, printed)
    plot_model(cfg.plotting, out_dir, "wk4", MODELS["wk4"].title, run.numerical,
               run.outputs, run.reference, run.ref_outputs,
               f"{SHORT_LABELS[cfg.solver.method]}, h = {fmt_g(cfg.solver.h)} s",
               cfg.reference.method, accurate_reference(cfg.reference))
    # Srovnání tvaru tlaku v poslední periodě (dikrotický zářez, s. 21 přednášky 6).
    cycles, reference = [], []
    accurate = accurate_reference(cfg.reference)
    for name in ("wk2", "wk3", "wk4"):
        period = model_params(getattr(cfg, name)).period
        other = run if name == "wk4" else run_model(name, model_params(getattr(cfg, name)),
                                                    cfg, printed)
        if other.outputs is not None:
            cycles.append((name.upper(), other.numerical[0], other.outputs["P"], period))
        if other.ref_outputs is not None and accurate:
            reference.append((other.reference[0], other.ref_outputs["P"], period))
    if cycles:
        plot_cycles(cfg.plotting, out_dir, cycles, reference)


def phase_backflow(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 6: zpětný tok při uzavírání aortální chlopně a dikrotický zářez, 3WK a 4WK
    (rozšiřující úkol 7, D72, D76)."""
    bf = cfg.backflow
    print("\n== Zpětný tok při uzavírání aortální chlopně, 3WK a 4WK (rozšiřující úkol) ==")
    print(f"Zpětný tok: Qb = {bf.q_back:g} l/min, d = {bf.duration * ML_PER_L:g} ms "
          "(ilustrativní hodnoty)")
    printed: set[str] = set()
    curves, reference = [], []
    accurate = accurate_reference(cfg.reference)
    for name in ("wk3", "wk4"):
        base = model_params(getattr(cfg, name))
        cases = [("bez zpětného toku", base)]
        if bf.q_back > 0:
            with_back = replace(base, q_back=bf.q_back / SECONDS_PER_MINUTE,
                                backflow_duration=bf.duration)
            volumes_bf = attempt(lambda: backflow_volumes(with_back), printed)
            if volumes_bf is not None:
                back, net = volumes_bf
                minute = net * base.heart_rate * SECONDS_PER_MINUTE
                print(f"{name.upper()}: TO bez zpětného toku "
                      f"{stroke_volume_quad(base) * ML_PER_L:.2f} ml, regurgitovaný objem "
                      f"{back * ML_PER_L:.2f} ml, čistý TO {net * ML_PER_L:.2f} ml, "
                      f"MO {minute:.3f} l/min")
                cases.append(("se zpětným tokem", with_back))
        for label, params in cases:
            run = run_model(name, params, cfg, printed)
            for title, series, outputs in (
                    (SHORT_LABELS[cfg.solver.method], run.numerical, run.outputs),
                    ("solve_ivp", run.reference, run.ref_outputs)):
                if series is None or outputs is None:
                    continue
                t, p = series[0], outputs["P"]
                ts = end_of_systole(t, params.period)
                notch = notch_summary(t, p, ts, ts + params.period / 2)
                if notch is None:
                    text = "tlak po konci systoly klesá, lokální minimum (zářez) nemá"
                else:
                    text = (f"zářez: minimum {notch.p_min:.2f} mmHg za "
                            f"{notch.t_min * ML_PER_L:.1f} ms, maximum {notch.p_max:.2f} mmHg "
                            f"za {notch.t_max * ML_PER_L:.1f} ms po konci systoly, "
                            f"vzestup {notch.rise:.3f} mmHg")
                print(f"  {name.upper()} {label}, {title}: {text}")
            if run.outputs is not None:
                curves.append((name.upper(), label, run.numerical[0], run.outputs["Q"],
                               run.outputs["P"], params.period))
            if run.ref_outputs is not None and accurate:
                reference.append((run.reference[0], run.ref_outputs["P"], params.period))
    if curves:
        plot_backflow(cfg.plotting, out_dir, curves, reference)


def phase_cellular(cfg: AppConfig, out_dir: Path) -> None:
    """Fáze 7: rozšiřující úkol, dvoubuněčný (celulární) model (D75)."""
    params = cell_params(cfg.wk4, cfg.cellular)
    m = SECONDS_PER_MINUTE
    c2 = params.C - params.C1
    print(f"\n== {MODELS['cell2'].title} (rozšiřující úkol) ==")
    print("C1·dP1/dt = Q − Q12,  L·dQ12/dt = P1 − P2 − R12·Q12,  C2·dP2/dt = Q12 − P2/Rp")
    print(f"Parametry odvozené ze 4WK: C1 = {params.C1:g} l/mmHg, C2 = {c2:g} l/mmHg "
          f"(C1 : C2 = {cfg.cellular.c1_fraction:g} : {1 - cfg.cellular.c1_fraction:g}, "
          f"ilustrativní), R12 = R1 = {params.R1 / m:g} mmHg·min/l, Rp = R − R1 = "
          f"{params.R / m:g} mmHg·min/l, L = {params.L:.4g} mmHg·s²/l, Qm = "
          f"{params.q_max * m:g} l/min, TF = {params.heart_rate * m:g} min^-1")
    printed: set[str] = set()
    run = run_model("cell2", params, cfg, printed)
    for title, series, outputs in (
            (f"{METHOD_LABELS[cfg.solver.method]}, h = {cfg.solver.h:g} s", run.numerical,
             run.outputs),
            (f"solve_ivp ({describe_reference(cfg.reference)})", run.reference,
             run.ref_outputs)):
        if series is None or outputs is None:
            continue
        sm = cell_summary(series[0], outputs["P1"], outputs["P2"], params.period)
        print(f"{title}, poslední celá perioda:")
        print(f"  aorta P1:     systolický {sm.sys1:.2f}, diastolický {sm.dia1:.2f}, "
              f"pulsový tlak {sm.pulse1:.2f}, střední {sm.mean1:.2f} mmHg")
        print(f"  periferie P2: systolický {sm.sys2:.2f}, diastolický {sm.dia2:.2f}, "
              f"pulsový tlak {sm.pulse2:.2f}, střední {sm.mean2:.2f} mmHg")
        print(f"  maximum P2 nastane {sm.delay * ML_PER_L:.0f} ms po maximu P1; rozdíl "
              f"středních tlaků {sm.mean1 - sm.mean2:.2f} mmHg")
    reference = (None if run.ref_outputs is None
                 else (run.reference[0], run.ref_outputs))
    if run.outputs is not None:
        plot_cells(cfg.plotting, out_dir, run.numerical[0], run.outputs, params.period,
                   reference=reference if accurate_reference(cfg.reference) else None)
    elif reference is not None:     # vlastní integrátor selhal: graf z referenčního řešení
        plot_cells(cfg.plotting, out_dir, *reference, params.period, fixed_step=False)


PHASES = (phase_wk2, phase_volumes, phase_vasodilation, phase_wk3, phase_wk4, phase_backflow,
          phase_cellular)
