"""Společné pomůcky testů: DummyIntegrator nezávislý na studentském integrátoru (D16),
referenční řešení modelů (tests/data/reference_cv06.npz) a vyrovnávací paměť řešení
solve_ivp pro testy grafů.

Soubor záměrně neimportuje ``integrators.py``: testy úloh cvičení se musí dát sebrat
a spustit i tehdy, když studentův ``integrators.py`` chybí, není doplněný nebo nejde načíst.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

DATA = Path(__file__).resolve().parent / "data"
GRID_RTOL = 1e-9  # stejná hodnota jako integrators.GRID_RTOL
DUMMY_STEP_LIMIT = 50_000  # nejvýše kroků DOP853 (správné modely potřebují nejvýše 4 200)


def reference_grid(t_span: tuple[float, float], h: float) -> np.ndarray:
    """Vrátí mřížku t0, t0 + h, …, t0 + n·h, doplněnou o t_end, není-li délka násobkem h.

    Vlastní kopie algoritmu ``integrators.time_grid``.
    """
    t0, t_end = (float(v) for v in t_span)
    if not h > 0 or not t_end > t0:
        raise ValueError("Musí platit h > 0 a t_end > t0.")
    n = math.floor((t_end - t0) / h + GRID_RTOL)
    t = t0 + h * np.arange(n + 1)
    if t_end - t[-1] > GRID_RTOL * h:
        t = np.append(t, t_end)
    return t


class DummyIntegrator:
    """Referenční integrátor se stejným rozhraním jako ``FixedStepIntegrator``.

    Řeší úlohu metodou DOP853 a vrací hodnoty na stejné mřížce, jakou vytváří
    ``integrators.time_grid``. Výchozí absolutní tolerance je 1e-30 osoby: počet nakažených
    v sezónním modelu klesá až na 6e-21 osoby a s větší tolerancí (např. 1e-12) řešení
    sezónního modelu diverguje (docs/wp_log/WP-3.6.md).
    """

    def __init__(self, rtol: float = 1e-10, atol: float = 1e-30) -> None:
        self.rtol, self.atol = rtol, atol

    def solve(self, f: Callable[[float, np.ndarray], np.ndarray], t_span: tuple[float, float],
              y0: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        t = reference_grid(t_span, h)
        y0 = np.atleast_1d(np.asarray(y0, dtype=float))
        limit = 1e15 * max(1.0, float(np.max(np.abs(y0))))

        def blow_up(tt: float, yy: np.ndarray) -> float:
            # Divergující řešení (chybná pravá strana) by DOP853 počítal neúměrně dlouho.
            return limit - float(np.max(np.abs(yy)))

        steps = [-1, np.inf]      # počet kroků (1. volání v počátečním bodě), čas překročení

        def step_limit(tt: float, yy: np.ndarray) -> float:
            # Chybná pravá strana může úlohu učinit tuhou (extrémně krátké kroky DOP853).
            steps[0] += 1
            if steps[0] > DUMMY_STEP_LIMIT and not np.isfinite(steps[1]):
                steps[1] = tt
            return steps[1] - tt if np.isfinite(steps[1]) else 1.0

        blow_up.terminal = True
        step_limit.terminal = True
        sol = solve_ivp(lambda tt, yy: np.asarray(f(tt, yy), dtype=float), (t[0], t[-1]), y0,
                        method="DOP853", t_eval=t, rtol=self.rtol, atol=self.atol,
                        events=[blow_up, step_limit])
        if sol.status == 1:
            raise RuntimeError(f"Řešení přesáhlo hodnotu {limit:g} nebo {DUMMY_STEP_LIMIT} "
                               f"kroků v čase t = {sol.t[-1]:g} (diverguje; zkontrolujte "
                               "pravou stranu modelu).")
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.t, sol.y.T


@pytest.fixture(autouse=True)
def output_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Testy nezapisují do adresáře ``output/`` cvičení: ``main.py`` ukládá výstupy běhu
    do dočasného adresáře testu (``tmp_path/output``)."""
    import main

    monkeypatch.setattr(main, "OUTPUT_ROOT", tmp_path / "output")


@pytest.fixture
def dummy_integrator() -> DummyIntegrator:
    """Vrátí referenční integrátor (DOP853, rtol 1e-10, atol 1e-30) pro testy úloh cvičení."""
    return DummyIntegrator()


def load_npz(name: str) -> dict[str, np.ndarray]:
    """Načte referenční data z ``tests/data/<name>.npz`` (klíč ``source`` popisuje původ)."""
    with np.load(DATA / f"{name}.npz") as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="session")
def reference() -> dict[str, np.ndarray]:
    """Referenční řešení modelů podle zadání (base.yaml), DOP853 rtol 1e-13, atol 1e-30
    (docs/wp_log/WP-3.6/make_reference.py).

    Klíče: ``t_sir``, ``y_sir`` (0:0,1:30 dne), ``t_sirs``, ``y_sirs`` (0:1:3650),
    ``t_seasonal``, ``y_seasonal`` (0:1:3650), ``t_seirs``, ``y_seirs`` (0:0,1:365),
    parametry ``r``, ``a``, ``b_sirs``, ``amplitude``, ``bias``, ``period``, ``phase``,
    ``g_seirs``, ``a_seirs``, ``b_seirs``, počáteční stavy ``y0_sir``, ``y0_seirs``.
    """
    return load_npz("reference_cv06")


# Vyrovnávací paměť řešení solve_ivp pro testy fází a grafů (STYLE.md §4: tatáž simulace
# se počítá jednou za běh pytestu; fáze se spouští pro mnoho konfigurací a referenční
# řešení sezónního modelu trvá 1,3 s). Klíčem jsou všechny vstupy ``simulate_reference``:
# všechna pole ModelSpec (pravá strana hodnotami ve dvou bodech, které odliší různé
# parametry i chybu modelu), nastavení řešiče a časy výstupu. Vrací se kopie; hlášky
# vypisuje až volající fáze (``app.run_model``), opakují se proto jako bez mezipaměti.
# Vlastní integrátor, testy úloh a gate mezipaměť nepoužívají.
_REFERENCE_CACHE: dict[tuple, object] = {}
_PROBES = (np.array([700.0, 20.0, 43.0]), np.array([500.0, 30.0, 20.0, 213.0]))
SPEC_FIELDS = ("title", "states", "rhs", "y0", "t_end", "extinction")   # pole klíče


def _probe(spec) -> tuple:
    y = _PROBES[0] if len(spec.states) == 3 else _PROBES[1]
    return tuple(tuple(np.asarray(spec.rhs(t, y), dtype=float).round(15).tolist())
                 for t in (13.7, 200.3))


def _copy(value):
    """Kopie výsledku (t, y) nebo výjimky DivergenceError s kopií polí."""
    if isinstance(value, Exception):
        if hasattr(value, "t") and hasattr(value, "y"):     # DivergenceError(zpráva, t, y)
            return type(value)(str(value), np.array(value.t), np.array(value.y))
        return value
    return tuple(np.array(v) for v in value)


def cached_reference(simulate_reference: Callable) -> Callable:
    """Obalí ``simulate_reference`` vyrovnávací pamětí (včetně ``DivergenceError``)."""
    def wrapper(spec, ref, t_eval=None):
        fields = tuple(f.name for f in dataclasses.fields(spec))
        assert fields == SPEC_FIELDS, (
            f"ModelSpec má pole {fields}; doplňte nová pole do klíče mezipaměti.")
        key = (spec.title, spec.states, _probe(spec), spec.y0.tobytes(), spec.t_end,
               spec.extinction, ref, None if t_eval is None else t_eval.tobytes())
        if key not in _REFERENCE_CACHE:
            try:
                _REFERENCE_CACHE[key] = simulate_reference(spec, ref, t_eval)
            except Exception as exc:
                _REFERENCE_CACHE[key] = exc
        value = _copy(_REFERENCE_CACHE[key])
        if isinstance(value, Exception):
            raise value
        return value
    return wrapper


SHORT_T_END = 1095.0    # 3 roky: dva propady I a vymření i zavlečení v testech fází a grafů


def shorten(cfg):
    """Vrátí konfiguraci s modely SIRS a sezónním zkrácenými na 3 roky (doba běhu testů;
    celých 10 let ověřují test_model.py, test_solver.py a docs/wp_log/WP-3.6). Statistika
    automatu se počítá ze 3 běhů místo 30."""
    from dataclasses import replace
    return replace(cfg, sirs=replace(cfg.sirs, t_end=min(cfg.sirs.t_end, SHORT_T_END)),
                   seasonal=replace(cfg.seasonal, t_end=min(cfg.seasonal.t_end, SHORT_T_END)),
                   automaton=replace(cfg.automaton, statistics_runs=3))
