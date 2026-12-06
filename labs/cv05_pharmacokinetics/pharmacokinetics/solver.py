"""Dávkování po úsecích, přesné řešení jednokompartmentového modelu a volání řešičů:
vlastní integrátor (``integrators.py``) a referenční ``solve_ivp``.

Modul ``integrators`` se načítá až ve funkci ``load_integrator``. Nefunkční soubor
``integrators.py`` (např. se syntaktickou chybou) proto neznemožní načtení tohoto modulu,
spuštění ostatních fází ani testy úloh cvičení.

Přívod léčiva při opakované infúzi je nespojitý (začátek a konec každé infúze). Metoda
s pevným krokem přes nespojitost ztrácí řád a ``solve_ivp`` s velkým krokem může krátkou
infúzi celou přeskočit. Proto se integruje po úsecích mezi hranami dávkování, na každém
úseku s konstantním přívodem (``integrate``; STYLE.md §3.5).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from .config import ReferenceConfig

if TYPE_CHECKING:
    from integrators import Integrator

RightHandSide = Callable[[float, np.ndarray], np.ndarray]
# Pravá strana s přívodem jako parametrem: rhs(t, y, u), u = k0/Vd [mg/(l·h)].
DosedRightHandSide = Callable[[float, np.ndarray, float], np.ndarray]
# Řešič jednoho úseku: solve(f, (t0, t1), y0) -> (t, y).
SegmentSolver = Callable[[RightHandSide, tuple[float, float], np.ndarray],
                         tuple[np.ndarray, np.ndarray]]

ODE45_REFINE = 4  # ode45 v MATLABu vrací na každý krok řešiče 4 body (vlastnost Refine)
# solve_ivp se zastaví, přesáhne-li některá složka stavu tento násobek největší složky
# počátečního stavu (nejméně 1). Divergující řešení (např. chybné znaménko v pravé straně)
# by jinak rostlo nade všechny meze a výpočet by trval neúměrně dlouho.
BLOW_UP_FACTOR = 1e4
EDGE_RTOL = 1e-9  # hrany dávkování bližší než EDGE_RTOL·t_end se slučují


class DivergenceError(RuntimeError):
    """Řešení solve_ivp roste nade všechny meze (fáze ho ohlásí a pokračují)."""


def describe_load_error(exc: BaseException) -> str:
    """Vrátí stručný popis chyby při načtení modulu: druh chyby a řádek, bez cesty."""
    if isinstance(exc, SyntaxError) and exc.lineno:
        return f"syntaktická chyba na řádku {exc.lineno}"
    tb = exc.__traceback__
    line = None
    while tb is not None:  # poslední rámec v souboru integrators.py
        if tb.tb_frame.f_code.co_filename.endswith("integrators.py"):
            line = tb.tb_lineno
        tb = tb.tb_next
    where = f" na řádku {line}" if line else ""
    return f"chyba {type(exc).__name__}{where}"


def load_integrator(method: str) -> Integrator:
    """Vrátí ``FixedStepIntegrator`` ze souboru ``integrators.py`` pro zadanou metodu.

    Nejde-li soubor načíst, vyvolá ``NotImplementedError`` s hláškou ``Úkol:``, kterou
    ``main.py`` vypíše; ostatní fáze cvičení běží dál.
    """
    try:
        integrator_cls = importlib.import_module("integrators").FixedStepIntegrator
    except Exception as exc:  # SyntaxError, NameError, ImportError … ve studentově souboru
        raise NotImplementedError(
            f"Úkol: Soubor integrators.py nelze načíst ({describe_load_error(exc)}). "
            "Opravte ho, nebo do něj zkopírujte funkční verzi z předchozího cvičení "
            "(integrators.py).") from None
    return integrator_cls(method)


def simulate_reference(f: RightHandSide, y0: np.ndarray, span: tuple[float, float],
                       ref: ReferenceConfig) -> tuple[np.ndarray, np.ndarray]:
    """Vyřeší úlohu funkcí ``solve_ivp`` (obdoba ``ode45``) na intervalu ``span``.

    Výstup jsou body podle vlastní volby kroku řešiče, každý krok doplněný o 3 body
    interpolace jako výstup ode45 (Refine = 4). Kontroluje stav řešiče: divergenci ohlásí
    výjimkou ``DivergenceError``, jiné selhání výjimkou ``RuntimeError``; řešení se nikdy
    neextrapoluje za poslední krok řešiče.

    Vrací:
        Časy t (m,) [h] a stavy y (m, d).
    """
    max_step = ref.max_step if ref.max_step > 0 else np.inf
    y0 = np.asarray(y0, dtype=float)
    limit = BLOW_UP_FACTOR * max(1.0, float(np.max(np.abs(y0))))

    def blow_up(t: float, y: np.ndarray) -> float:
        return limit - float(np.max(np.abs(y)))

    blow_up.terminal = True  # type: ignore[attr-defined]
    sol = solve_ivp(f, (float(span[0]), float(span[1])), y0, method=ref.method,
                    rtol=ref.rtol, atol=ref.atol, max_step=max_step, dense_output=True,
                    events=blow_up)
    if sol.status == 1:
        raise DivergenceError(
            f"Upozornění: řešení solve_ivp přesáhlo v čase t = {sol.t[-1]:.4g} h hodnotu "
            f"{limit:.3g} (10 000násobek počátečního stavu, nejméně 1) a výpočet byl "
            "zastaven. Model s těmito parametry diverguje, nebo je v pravé straně modelu "
            "chyba (pharmacokinetics/model.py).")
    if not sol.success:
        raise RuntimeError(f"Řešič solve_ivp selhal: {sol.message}")
    fractions = np.arange(ODE45_REFINE) / ODE45_REFINE
    t_out = np.append((sol.t[:-1, None] + np.diff(sol.t)[:, None] * fractions).ravel(),
                      sol.t[-1])
    return t_out, sol.sol(t_out).T


def own_solver(integrator: Integrator, h: float) -> SegmentSolver:
    """Vrátí řešič úseku vlastním integrátorem s krokem h."""
    def solve(f: RightHandSide, span: tuple[float, float],
              y0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return integrator.solve(f, span, np.asarray(y0, dtype=float), h)
    return solve


def reference_solver(ref: ReferenceConfig) -> SegmentSolver:
    """Vrátí řešič úseku funkcí ``solve_ivp`` s nastavením ``ref``."""
    def solve(f: RightHandSide, span: tuple[float, float],
              y0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return simulate_reference(f, y0, span, ref)
    return solve


def merge_edges(edges: Sequence[float], t_end: float) -> np.ndarray:
    """Vrátí seřazené hrany úseků v [0, t_end] včetně 0 a t_end, bez téměř shodných."""
    points = np.sort(np.concatenate(([0.0, t_end], np.asarray(edges, dtype=float))))
    points = points[(points >= 0.0) & (points <= t_end)]
    keep = np.concatenate(([True], np.diff(points) > EDGE_RTOL * t_end))
    points = points[keep]
    points[-1] = t_end
    return points


def integrate(solve: SegmentSolver, rhs: DosedRightHandSide, rate: Callable[[float], float],
              y0: np.ndarray, edges: Sequence[float], t_end: float,
              split: bool) -> tuple[np.ndarray, np.ndarray]:
    """Simuluje model s přívodem rate(t) na [0, t_end].

    Parametry:
        solve: řešič úseku (``own_solver`` nebo ``reference_solver``).
        rhs: pravá strana rhs(t, y, u) s přívodem u jako parametrem.
        rate: přívod u(t) [mg/(l·h)] (např. ``dosing_rate`` s parametry dávkování).
        y0: počáteční stav.
        edges: hrany dávkování (časy, kdy se přívod mění skokem).
        t_end: konec simulace [h].
        split: True = po úsecích mezi hranami, na každém úseku konstantní přívod
            u = rate(střed úseku); False = jedním voláním řešiče s přívodem rate(t)
            vyhodnocovaným v každém čase (metoda s pevným krokem pak přes hranu ztrácí řád).

    Vrací:
        Časy t (m,) [h] a stavy y (m, d); hrany úseků jsou v t jednou.
    """
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    if not split:
        def f(t: float, y: np.ndarray) -> np.ndarray:
            return rhs(t, y, float(rate(t)))
        return solve(f, (0.0, float(t_end)), y0)
    points = merge_edges(edges, t_end)
    times, states = [np.array([0.0])], [y0[None, :]]
    y = y0
    for a, b in zip(points[:-1], points[1:]):
        u = float(rate(0.5 * (a + b)))

        def f_segment(t: float, yy: np.ndarray, u: float = u) -> np.ndarray:
            return rhs(t, yy, u)

        t_seg, y_seg = solve(f_segment, (float(a), float(b)), y)
        times.append(t_seg[1:])
        states.append(np.asarray(y_seg)[1:])
        y = np.asarray(y_seg)[-1]
    return np.concatenate(times), np.concatenate(states)


def dosing_schedule(t_end: float, infusion_time: float, interval: float,
                    rate: float) -> tuple[np.ndarray, np.ndarray]:
    """Vrátí hrany a přívod opakované infúze po úsecích.

    Infúze začínají v časech 0, τ, 2τ, … (τ = ``interval``) a trvají ``infusion_time``
    (nejvýše τ). Hrany úseků jsou začátky a konce infúzí; přívod má právě ten úsek, který
    začíná začátkem některé infúze (končí jejím koncem, nebo koncem simulace).

    Vrací:
        Hrany úseků (n + 1,) od 0 do t_end a konstantní přívod na každém úseku (n,)
        [mg/(l·h)]: ``rate`` během infúze, jinak 0.
    """
    starts = np.arange(0.0, t_end, interval)
    points = merge_edges(np.concatenate((starts, starts + infusion_time)), t_end)
    at_start = np.min(np.abs(points[:-1, None] - starts[None, :]), axis=1) <= EDGE_RTOL * t_end
    return points, np.where(at_start, float(rate), 0.0)


def exact_piecewise(t: np.ndarray, edges: np.ndarray, rates: np.ndarray, c0: float,
                    ke: float) -> np.ndarray:
    """Vrátí přesné řešení dc/dt = u − ke·c pro přívod u konstantní po úsecích.

    Na úseku s konstantním přívodem je rovnice lineární se stavem x = [c, u]
    a maticí A = [[−ke, 1], [0, 0]]; řešení v čase a + s je exp(A·s)·x(a) (maticová
    exponenciála, ``scipy.linalg.expm``, přesná až na zaokrouhlení). Hodnota na konci
    úseku je počátek dalšího.

    Parametry:
        t: časy (m,) [h] v [edges[0], edges[-1]].
        edges: hrany úseků (n + 1,), rates: přívod na úsecích (n,), c0: c(edges[0]).
        ke: rychlostní konstanta eliminace [h^-1].
    """
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    system = np.array([[-float(ke), 1.0], [0.0, 0.0]])
    c_start = float(c0)
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        last = i == len(rates) - 1
        mask = (t >= a) & ((t <= b) if last else (t < b))
        steps = np.append(t[mask] - a, b - a)
        transfer = expm(system[None, :, :] * steps[:, None, None])
        values = transfer[:, 0, 0] * c_start + transfer[:, 0, 1] * float(rates[i])
        out[mask] = values[:-1]
        c_start = float(values[-1])
    return out


def exact_auc(edges: np.ndarray, rates: np.ndarray, c0: float, ke: float,
              bounds: Sequence[float]) -> np.ndarray:
    """Vrátí přesnou AUC mezi sousedními časy ``bounds`` z bilance látky.

    Z dc/dt = u − ke·c plyne ∫ c dt = (∫ u dt − [c(t1) − c(t0)])/ke: co přiteče a nezvýší
    koncentraci, bylo eliminováno.
    """
    bounds = np.asarray(bounds, dtype=float)
    c = exact_piecewise(bounds, edges, rates, c0, ke)
    lengths = np.diff(edges)
    supplied = np.array([np.sum(rates * np.clip(np.minimum(edges[1:], b) - edges[:-1], 0.0,
                                                lengths)) for b in bounds])
    return (np.diff(supplied) - np.diff(c)) / ke


def steady_state(rate: float, infusion_time: float, interval: float,
                 ke: float) -> tuple[float, float]:
    """Vrátí nejvyšší a nejnižší koncentraci v ustáleném stavu opakované infúze.

    c_max,ss = u/ke·(1 − e^(−ke·t_inf))/(1 − e^(−ke·τ)) na konci infúze,
    c_min,ss = c_max,ss·e^(−ke·(τ − t_inf)) před další dávkou.
    """
    top = rate / ke * -np.expm1(-ke * infusion_time) / -np.expm1(-ke * interval)
    return float(top), float(top * np.exp(-ke * (interval - infusion_time)))


def accumulation_factor(ke: float, interval: float) -> float:
    """Vrátí kumulační faktor R = 1/(1 − e^(−ke·τ)) (poměr c_max,ss a c_max po 1. dávce)."""
    return float(-1.0 / np.expm1(-ke * interval))
