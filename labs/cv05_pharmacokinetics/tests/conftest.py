"""Společné pomůcky testů: DummyIntegrator nezávislý na studentském integrátoru (D16)
a analytická řešení modelů (tests/data/reference_cv05.npz).

Soubor záměrně neimportuje ``integrators.py``: testy úloh cvičení se musí dát sebrat
a spustit i tehdy, když studentův ``integrators.py`` chybí, není doplněný nebo nejde načíst.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

DATA = Path(__file__).resolve().parent / "data"
GRID_RTOL = 1e-9  # stejná hodnota jako integrators.GRID_RTOL


def reference_grid(t_span: tuple[float, float], h: float) -> np.ndarray:
    """Vrátí mřížku t0, t0 + h, …, t0 + n·h, doplněnou o t_end, není-li délka násobkem h.

    Vlastní kopie algoritmu ``integrators.time_grid`` (shodu ověřuje test integrátorů
    cvičení 1).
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
    """Analytická řešení (mpmath, 30 číslic; docs/wp_log/WP-3.5/make_reference.py).

    Klíče: ``t_basic``, ``bolus``, ``infusion`` (normovaný model, ke = 1, c(0) = 1,
    k0/Vd = 1, t = 0:0,5:10 h); ``meronem_params`` (Vd [l], ke [h^-1], u [mg/(l·h)]),
    ``t_meronem``, ``c_meronem`` (Meronem 1 g á 8 h, t = 0:0,25:56 h), ``auc_meronem``
    (AUC po intervalech 0–56 h), ``ss_meronem`` (c_max,ss, c_min,ss), ``auc_normalized``
    (base.yaml, 0–24 h); ``renal_ss`` (řádky AUC 2,4×, 5×, 10×; sloupce c_max,ss, c_min,ss
    bez úpravy a s úpravou dávkování); ``t_theophylline``, ``c_theophylline`` (řádky
    nekuřák, kuřák); ``t_table``, ``c_penicillin_simulink``, ``peak_penicillin_simulink``
    (t_max [h], c_max), ``t_bateman``, ``c_bateman``, ``c_muscle`` (Penicilin, hodnoty
    Simulinku k12 = 3,776, ke = 0,76, t = 0:0,1:8 h); ``fit_penicillin``, ``fit_cefazolin``
    (odhad c0, k12, ke).
    """
    return load_npz("reference_cv05")
