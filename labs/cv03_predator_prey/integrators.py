"""Numerické integrátory s pevným krokem (continuity gate, D16).

Soubor je ve všech cvičeních stejný. V cvičení 1 doplňte funkci ``euler_step``,
v cvičení 2 funkce ``rk2_step`` a ``rk4_step``. Od cvičení 2 výše nahraďte tento
soubor svým souborem ``integrators.py`` z předchozího cvičení (zkopírujte celý soubor),
jinak skript cvičení skončí hláškou ``Úkol:``.

Metody odpovídají přednášce 3 (Matematické a počítačové modely) a cvičení 2:

- Eulerova metoda: y[n+1] = y[n] + h·f(t[n], y[n]),
- Rungeova-Kuttova metoda 2. řádu (střední bod):
  k1 = h·f(t, y), k2 = h·f(t + h/2, y + k1/2), y[n+1] = y[n] + k2,
- Rungeova-Kuttova metoda 4. řádu:
  k1 = h·f(t, y), k2 = h·f(t + h/2, y + k1/2), k3 = h·f(t + h/2, y + k2/2),
  k4 = h·f(t + h, y + k3), y[n+1] = y[n] + k1/6 + k2/3 + k3/3 + k4/6.

Pravá strana ``f(t, y)`` přijímá čas a stavový vektor (1-D pole) a vrací derivaci
stejného tvaru jako ``y``.

Časová mřížka: t0, t0 + h, t0 + 2h, … Není-li délka intervalu celým násobkem kroku h,
je posledním bodem konec intervalu a poslední krok je kratší než h. Výsledek je tak
vždy k dispozici v čase konce simulace, ať je krok jakkoli hrubý nebo jemný.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Protocol

import numpy as np

RightHandSide = Callable[[float, np.ndarray], np.ndarray]

# Relativní tolerance (vůči kroku h), pod kterou se zbytek intervalu považuje za
# zaokrouhlovací chybu, a ne za další, zkrácený krok (např. 0,3 / 0,1 = 2,9999999999999996).
GRID_RTOL = 1e-9


def euler_step(f: RightHandSide, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """Vrátí stav po jednom kroku Eulerovy metody z bodu (t, y) s krokem h.

    y[n+1] = y[n] + h·f(t[n], y[n])
    """
    # assert  Ověřte, že výsledek má stejný tvar jako y.
    raise NotImplementedError(
        "Úkol: Doplňte jeden krok Eulerovy metody, cvičení 1 (integrators.py).")


def rk2_step(f: RightHandSide, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """Vrátí stav po jednom kroku Rungeovy-Kuttovy metody 2. řádu (střední bod).

    k1 = h·f(t, y), k2 = h·f(t + h/2, y + k1/2), y[n+1] = y[n] + k2
    """
    # assert  Ověřte, že pro konstantní f(t, y) = c dává stejný výsledek jako Euler.
    raise NotImplementedError(
        "Úkol: Doplňte krok Rungeovy-Kuttovy metody 2. řádu, cvičení 2 (integrators.py).")


def rk4_step(f: RightHandSide, t: float, y: np.ndarray, h: float) -> np.ndarray:
    """Vrátí stav po jednom kroku Rungeovy-Kuttovy metody 4. řádu.

    k1 = h·f(t, y), k2 = h·f(t + h/2, y + k1/2), k3 = h·f(t + h/2, y + k2/2),
    k4 = h·f(t + h, y + k3), y[n+1] = y[n] + k1/6 + k2/3 + k3/3 + k4/6
    """
    # assert  Ověřte, že váhy k1 až k4 dávají v součtu 1.
    raise NotImplementedError(
        "Úkol: Doplňte krok Rungeovy-Kuttovy metody 4. řádu, cvičení 2 (integrators.py).")


STEPS: dict[str, Callable[[RightHandSide, float, np.ndarray, float], np.ndarray]] = {
    "euler": euler_step,
    "rk2": rk2_step,
    "rk4": rk4_step,
}


class Integrator(Protocol):
    """Rozhraní integrátoru pro úlohy cvičení (splňuje ho i DummyIntegrator v testech)."""

    def solve(self, f: RightHandSide, t_span: tuple[float, float], y0: np.ndarray,
              h: float) -> tuple[np.ndarray, np.ndarray]:
        """Vrátí časy t (m,) a stavy y (m, d) na mřížce podle ``time_grid``."""
        ...


def time_grid(t_span: tuple[float, float], h: float) -> np.ndarray:
    """Vrátí časovou mřížku t0, t0 + h, …, t0 + n·h, případně doplněnou o konec intervalu.

    n je počet celých kroků h, které se vejdou do intervalu. Zbývá-li do konce intervalu
    víc než ``GRID_RTOL``·h, přidá se konec intervalu jako poslední bod (zkrácený poslední
    krok). Krok h smí být i delší než celý interval (pak má mřížka dva body).

    Parametry:
        t_span: počáteční a koncový čas (t0, t_end), t_end > t0.
        h: krok, h > 0.

    Vrací:
        Rostoucí pole časů; první prvek je t0, poslední t_end (až na zaokrouhlení n·h).
    """
    t0, t_end = (float(v) for v in t_span)
    h = float(h)
    if not (math.isfinite(t0) and math.isfinite(t_end) and math.isfinite(h)):
        raise ValueError("Počáteční čas, koncový čas a krok musí být konečná čísla.")
    if h <= 0 or t_end <= t0:
        raise ValueError("Musí platit h > 0 a t_end > t0.")
    n = math.floor((t_end - t0) / h + GRID_RTOL)
    t = t0 + h * np.arange(n + 1)
    if t_end - t[-1] > GRID_RTOL * h:
        t = np.append(t, t_end)
    return t


def step_sizes(t: np.ndarray, h: float) -> np.ndarray:
    """Vrátí délky kroků mezi body mřížky z ``time_grid``: h, jen poslední krok může být kratší.

    Celé kroky mají délku přesně h (ne rozdíl sousedních časů, který se od h liší
    o zaokrouhlovací chybu); tím je výpočet shodný s cyklem ``for`` v MATLABu.
    """
    hs = np.full(len(t) - 1, float(h))
    if len(hs) and t[-1] - t[-2] < h * (1 - GRID_RTOL):
        hs[-1] = t[-1] - t[-2]
    return hs


class FixedStepIntegrator:
    """Integrátor s pevným krokem pro metody ``euler``, ``rk2`` a ``rk4``."""

    def __init__(self, method: str = "rk4") -> None:
        if method not in STEPS:
            raise ValueError(f"Neznámá metoda {method!r}; povolené jsou {sorted(STEPS)}.")
        self.method = method

    def solve(self, f: RightHandSide, t_span: tuple[float, float], y0: np.ndarray,
              h: float) -> tuple[np.ndarray, np.ndarray]:
        """Vrátí časy t (m,) a stavy y (m, d) na mřížce podle ``time_grid``."""
        t = time_grid(t_span, h)
        hs = step_sizes(t, h)
        y0 = np.atleast_1d(np.asarray(y0, dtype=float))
        y = np.empty((len(t), y0.size))
        y[0] = y0
        step = STEPS[self.method]
        for i in range(len(t) - 1):
            y[i + 1] = step(f, float(t[i]), y[i], float(hs[i]))
        return t, y
