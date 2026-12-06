"""Společné pomůcky testů: DummyIntegrator nezávislý na studentském integrátoru (D16)
a přesné (analytické) řešení modelů Windkessel (tests/data/reference_cv04.npz).

Soubor záměrně neimportuje ``integrators.py``: testy úloh cvičení se musí dát sebrat
a spustit i tehdy, když studentův ``integrators.py`` chybí, není doplněný nebo nejde načíst.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from windkessel.solver import WindkesselParams

DATA = Path(__file__).resolve().parent / "data"
GRID_RTOL = 1e-9  # stejná hodnota jako integrators.GRID_RTOL


def reference_grid(t_span: tuple[float, float], h: float) -> np.ndarray:
    """Vrátí mřížku t0, t0 + h, …, t0 + n·h, doplněnou o t_end, není-li délka násobkem h.

    Vlastní kopie algoritmu ``integrators.time_grid`` (shodu ověřuje test integrátorů).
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

    Řeší úlohu metodou DOP853 s malou tolerancí a vrací hodnoty na stejné mřížce,
    jakou vytváří ``integrators.time_grid`` (včetně zkráceného posledního kroku).
    """

    def __init__(self, rtol: float = 1e-10, atol: float = 1e-12) -> None:
        self.rtol, self.atol = rtol, atol

    def solve(self, f: Callable[[float, np.ndarray], np.ndarray], t_span: tuple[float, float],
              y0: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray]:
        t = reference_grid(t_span, h)
        y0 = np.atleast_1d(np.asarray(y0, dtype=float))
        limit = 1e4 * max(1.0, float(np.max(np.abs(y0))))

        def blow_up(tt: float, yy: np.ndarray) -> float:
            # Divergující řešení (chybná pravá strana) by DOP853 počítal neúměrně dlouho.
            return limit - float(np.max(np.abs(yy)))

        blow_up.terminal = True
        sol = solve_ivp(lambda tt, yy: np.asarray(f(tt, yy), dtype=float), (t[0], t[-1]), y0,
                        method="DOP853", t_eval=t, rtol=self.rtol, atol=self.atol,
                        events=blow_up)
        if sol.status == 1:
            raise RuntimeError(f"Řešení přesáhlo hodnotu {limit:g} v čase t = {sol.t[-1]:g} "
                               "(diverguje; zkontrolujte pravou stranu modelu).")
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.t, sol.y.T


@pytest.fixture(autouse=True)
def output_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Testy nezapisují do adresáře ``output/`` cvičení: ``main.py`` ukládá výstupy běhu
    do dočasného adresáře testu (``tmp_path/output``)."""
    import main

    monkeypatch.setattr(main, "OUTPUT_ROOT", tmp_path / "output")


# Sekce konfigurace, které čte app.run_model (krok, metoda, čas, nastavení solve_ivp).
RUN_MODEL_SECTIONS = frozenset({"solver", "time", "reference"})


class RecordingConfig:
    """Obal konfigurace, který zaznamená čtené sekce (atributy nejvyšší úrovně)."""

    def __init__(self, cfg) -> None:
        self._cfg, self.sections = cfg, set()

    def __getattr__(self, name: str):
        self.sections.add(name)
        return getattr(self._cfg, name)


class _OrderedMessages(set):
    """Množina vypsaných hlášek (``printed`` v app.py), která si pamatuje jejich pořadí."""

    def __init__(self) -> None:
        super().__init__()
        self.order: list[str] = []

    def add(self, message: str) -> None:
        if message not in self:
            self.order.append(message)
        super().add(message)


@pytest.fixture(scope="session")
def _model_runs() -> dict:
    return {}


@pytest.fixture
def cached_model_runs(_model_runs: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """Zrychlení testů (STYLE.md §4): ``app.run_model`` spočítá každou simulaci jen jednou
    za běh pytestu.

    Klíč tvoří vše, co ``run_model`` čte: model, parametry, metoda, sekce ``solver``,
    ``time`` a ``reference`` a funkce ``app.load_integrator`` (jiný integrátor = jiný
    klíč). Že ``run_model`` nečte jiné sekce konfigurace, ověří ``RecordingConfig``.
    Hlášky (``Úkol:`` …) a varování výpočtu se při každém volání zopakují stejně jako
    bez mezipaměti; vrací se hluboká kopie, takže fáze sdílená pole nezmění. Výpočet
    tedy proběhne kódem cvičení, jen se neopakuje pro konfigurace se stejnými vstupy.
    """
    from windkessel import app

    original = app.run_model

    def run_model(name, params, cfg, printed, method=None):
        key = (name, params, method or cfg.solver.method, cfg.solver, cfg.time,
               cfg.reference, app.load_integrator)
        if key not in _model_runs:
            recorder, messages = RecordingConfig(cfg), _OrderedMessages()
            with warnings.catch_warnings(record=True) as caught, \
                    contextlib.redirect_stdout(io.StringIO()):
                warnings.simplefilter("always")
                run = original(name, params, recorder, messages, method)
            assert recorder.sections <= RUN_MODEL_SECTIONS, (
                f"run_model čte i sekce {sorted(recorder.sections - RUN_MODEL_SECTIONS)}; "
                "doplňte je do RUN_MODEL_SECTIONS a do klíče mezipaměti.")
            _model_runs[key] = (run, messages.order, [(str(w.message), w.category)
                                                      for w in caught])
        run, messages, caught = _model_runs[key]
        for message in messages:        # jako app.attempt: každá hláška jednou za fázi
            if message not in printed:
                printed.add(message)
                print(message)
        for message, category in caught:
            warnings.warn(message, category, stacklevel=2)
        return copy.deepcopy(run)

    monkeypatch.setattr(app, "run_model", run_model)


@pytest.fixture
def dummy_integrator() -> DummyIntegrator:
    """Vrátí referenční integrátor (DOP853, rtol 1e-10, atol 1e-12) pro testy úloh cvičení."""
    return DummyIntegrator()


def load_npz(name: str) -> dict[str, np.ndarray]:
    """Načte referenční data z ``tests/data/<name>.npz`` (klíč ``source`` popisuje původ)."""
    with np.load(DATA / f"{name}.npz") as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="session")
def reference() -> dict[str, np.ndarray]:
    """Analytické řešení modelů 2WK, 3WK, 4WK (mpmath, 40 číslic), t = 0:0,01:10 s.

    Sady parametrů: ``wk2``, ``wk3``, ``wk4`` podle zadání a ``alt`` s jinými, navzájem
    různými hodnotami (docs/wp_log/WP-3.4/make_reference.py). Klíče: ``P2_<sada>`` (tlak
    na kondenzátoru, u 2WK tlak P), ``P3_<sada>`` (P = P2 + R1·Q), ``QL_<sada>``,
    ``P4_<sada>`` (P = P2 + R1·(Q − QL)), ``Q_<sada>``, ``V_<sada>`` (objem ∫Q dt),
    ``TO_<sada>`` a parametry ``R_<sada>``, ``C_<sada>``, ``R1_<sada>``, ``L_<sada>``,
    ``qm_<sada>``, ``hr_<sada>``, ``P0_<sada>``, ``QL0_<sada>`` v jednotkách s, mmHg, l.
    Sady ``cell`` a ``cellalt`` jsou dvoubuněčný model (rozšiřující úkol 8): ``P1_<sada>``,
    ``Q12_<sada>``, ``P2_<sada>`` a parametry ``C1``, ``C2``, ``R12``, ``L``, ``Rp``,
    ``qm``, ``hr``, ``P10``, ``Q120``, ``P20``.
    Sady ``bf3``, ``bf4`` a ``bfalt`` mají průtok se zpětným tokem (rozšiřující úkol 7)
    s parametry ``qb_<sada>``, ``d_<sada>``; ``TO_<sada>`` je čistý tepový objem
    a ``VB_<sada>`` regurgitovaný objem.
    """
    return load_npz("reference_cv04")


def backflow_params(reference: dict[str, np.ndarray], s: str, model: str) -> WindkesselParams:
    """Parametry sady se zpětným tokem z reference (jednotky simulace s, mmHg, l)."""
    g = lambda k: float(reference[f"{k}_{s}"])
    if model == "wk4":
        return WindkesselParams(R=g("R"), C=g("C"), R1=g("R1"), L=g("L"), q_max=g("qm"),
                                heart_rate=g("hr"), y0=(g("P0"), g("QL0")), q_back=g("qb"),
                                backflow_duration=g("d"))
    return WindkesselParams(R=g("R"), C=g("C"), R1=g("R1"), L=0.0, q_max=g("qm"),
                            heart_rate=g("hr"), y0=(g("P0"),), q_back=g("qb"),
                            backflow_duration=g("d"))


def cell_params_from(reference: dict[str, np.ndarray], s: str) -> WindkesselParams:
    """Parametry dvoubuněčného modelu ze sady ``cell`` / ``cellalt`` reference."""
    g = lambda k: float(reference[f"{k}_{s}"])
    return WindkesselParams(R=g("Rp"), C=g("C1") + g("C2"), R1=g("R12"), L=g("L"),
                            q_max=g("qm"), heart_rate=g("hr"),
                            y0=(g("P10"), g("Q120"), g("P20")), C1=g("C1"))
