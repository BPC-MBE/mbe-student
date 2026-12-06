"""Společné pomůcky testů: DummyIntegrator nezávislý na studentském integrátoru (D16)
a reference z běhů původních skriptů MATLAB v Octave (tests/data).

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


@pytest.fixture
def dummy_integrator() -> DummyIntegrator:
    """Vrátí referenční integrátor (DOP853, rtol 1e-10, atol 1e-12) pro testy úloh cvičení."""
    return DummyIntegrator()


@pytest.fixture(autouse=True)
def output_to_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Testy nezapisují do adresáře ``output/`` cvičení: ``main.py`` ukládá výstupy běhu
    do dočasného adresáře testu (``tmp_path/output``).

    Nejde-li ``main.py`` načíst (např. syntaktická chyba v modelu), žádný test ho nespustí;
    fixture pak nic nemění, aby neshodila testy, které balík cvičení nepotřebují (testy gate).
    """
    try:
        import main
    except Exception:  # chybu ohlásí testy, které main.py potřebují
        return
    monkeypatch.setattr(main, "OUTPUT_ROOT", tmp_path / "output")



def load_npz(name: str) -> dict[str, np.ndarray]:
    """Načte referenční data z ``tests/data/<name>.npz`` (klíč ``source`` popisuje původ)."""
    with np.load(DATA / f"{name}.npz") as data:
        return {key: data[key] for key in data.files}


@pytest.fixture(scope="session")
def octave_lv() -> dict[str, np.ndarray]:
    """Reference z běhu ``mbe_cv03_dravec_korist_2026.m`` v Octave (Δt = 0,1, t ≤ 200)."""
    return load_npz("octave_cv03_dravec_korist")


@pytest.fixture(scope="session")
def octave_parametry() -> dict[str, np.ndarray]:
    """Reference z běhů ``mbe_cv03_dravec_korist_parametry_2026.m`` (RK2, h = 0,01;
    šest měněných veličin po 10 hodnotách, uložen každý 100. bod)."""
    return load_npz("octave_cv03_parametry")


@pytest.fixture(scope="session")
def octave_automat() -> dict[str, np.ndarray]:
    """Počty ovcí a vlků z 48 běhů ``mbe_cv03_populacni_automat.m`` v Octave pro p2 = 0,4
    a p2 = 0,2 (sloupec 0 je počáteční stav, sloupec i stav po iteraci i)."""
    return load_npz("octave_cv03_automat")


@pytest.fixture(scope="session")
def three_species_reference() -> dict[str, np.ndarray]:
    """Přesné řešení trojdruhového modelu (solve_ivp, DOP853, rtol 2,3e-14, atol 1e-13),
    t = 0:0,5:500."""
    return load_npz("reference_cv03_three_species")
