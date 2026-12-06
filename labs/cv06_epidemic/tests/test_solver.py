# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 6
Soubor  : tests/test_solver.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy popisu modelů a volání řešičů (epidemic/solver.py): simulace s DummyIntegrator
    a referenční solve_ivp proti referenčnímu řešení (tests/data/reference_cv06.npz),
    kontrola stavu výpočtu solve_ivp (status −1, žádná extrapolace), práh vymření
    a zavlečení nakažených (experimenty extinction_*) a načtení integrators.py.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from conftest import DummyIntegrator, cached_reference
from epidemic import solver
from epidemic.config import load_config
import main as entry

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

SPECS = {"sir": solver.sir_spec, "sirs": solver.sirs_spec, "seasonal": solver.seasonal_spec,
         "seirs": solver.seirs_spec}


def load(*overlays: str):
    return load_config(*entry.CONFIG_FILES,
                       *(entry.HERE / "configs" / f"experiment_{name}.yaml" for name in overlays))


def spec_of(name: str, *overlays: str) -> solver.ModelSpec:
    return SPECS[name](getattr(load(*overlays), name))


class TestSpecs:
    def test_rates_and_states(self) -> None:
        cfg = load()
        assert solver.seirs_rates(cfg.seirs) == pytest.approx((1 / 6, 1 / 21, 1 / 180))
        assert spec_of("seirs").states == ("S", "E", "I", "R")
        assert spec_of("sir").states == spec_of("seasonal").states == ("S", "I", "R")
        assert spec_of("seasonal").extinction is None

    def test_sir_initial_state_override(self) -> None:
        spec = solver.sir_spec(load().sir, [153.0, 1.0, 609.0])
        np.testing.assert_array_equal(spec.y0, [153.0, 1.0, 609.0])

    def test_extinction_spec(self) -> None:
        ext = spec_of("seasonal", "extinction_import").extinction
        assert ext == solver.Extinction(1.0, 0.0, 60.0, 1.0, 365.0)
        assert ext.import_times(3650.0) == [60.0 + 365.0 * k for k in range(10)]
        assert solver.Extinction(1.0, 0.0, 0.0, 1.0, 365.0).import_times(800.0) == [365.0,
                                                                                    730.0]


class TestSimulate:
    @student_task
    @pytest.mark.parametrize("name, h, atol", [("sir", 0.1, 1e-6), ("sirs", 1.0, 1e-5),
                                               ("seasonal", 1.0, 2e-5), ("seirs", 0.1, 2e-6)])
    def test_dummy_against_reference(self, reference, name, h, atol) -> None:
        # DummyIntegrator (DOP853, rtol 1e-10, atol 1e-30) proti referenci (rtol 1e-13):
        # největší odchylka 2,6e-8 (SIR), 1,4e-7 (SIRS), 2,2e-6 (sezónní) a 2,0e-7 osob
        # (SEIRS) (probe_solver.py v hand-off); tolerance s rezervou ≥ 5×.
        spec = spec_of(name)
        t, y = solver.simulate(DummyIntegrator(), spec, h)
        np.testing.assert_allclose(t, reference[f"t_{name}"], rtol=0, atol=1e-9)
        np.testing.assert_allclose(y, reference[f"y_{name}"], rtol=0, atol=atol)


class TestReference:
    @student_task
    @pytest.mark.parametrize("name, atol, rtol_i", [("sir", 2e-5, 2e-7), ("seirs", 2e-7, 1e-9),
                                                    ("seasonal", 2e-3, 1.2e-5)])
    def test_against_reference(self, reference, name, atol, rtol_i) -> None:
        # solve_ivp jako ve cvičení (RK45, rtol 1e-3, atol 1e-6, max_step 0,1 dne) proti
        # referenci: odchylka 3,6e-6 / 3,3e-8 / 3,6e-4 osob, relativní odchylka I 2,1e-8 /
        # 1,1e-10 / 2,3e-6 (SIR / SEIRS / sezónní SIRS; probe_solver.py); tolerance ≥ 5×.
        # Sezónní model jen první dva roky (doba běhu testů); oba propady I jsou v nich.
        spec = spec_of(name)
        t_ref, y_ref = reference[f"t_{name}"], reference[f"y_{name}"]
        if name == "seasonal":
            spec = replace(spec, t_end=730.0)
            t_ref, y_ref = t_ref[:731], y_ref[:731]
        t, y = solver.simulate_reference(spec, load().reference, t_eval=t_ref)
        np.testing.assert_allclose(y, y_ref, rtol=0, atol=atol)
        i = spec.states.index("I")
        np.testing.assert_allclose(y[:, i], y_ref[:, i], rtol=rtol_i, atol=0)

    def test_refine(self) -> None:
        # Mezi body kroků 0, 1, 3 se doplní body ve čtvrtinách kroků z hustého výstupu;
        # body kroků zůstanou (zde stav různý od hustého výstupu, aby šly rozlišit).
        t = np.array([0.0, 1.0, 3.0])
        y = np.array([[0.0, -1.0], [1.0, -1.0], [3.0, -1.0]])
        t_out, y_out = solver.refine(t, y, lambda tt: np.vstack([tt, tt ** 2]))
        np.testing.assert_array_equal(t_out, [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3])
        np.testing.assert_array_equal(y_out[:, 0], t_out)
        np.testing.assert_array_equal(y_out[::4, 1], [-1.0, -1.0, -1.0])
        inner = np.ones(len(t_out), dtype=bool)
        inner[::4] = False
        np.testing.assert_array_equal(y_out[inner, 1], t_out[inner] ** 2)
        assert solver.refine(t[:1], y[:1], None)[0].tolist() == [0.0]

    @student_task
    def test_refine_output(self) -> None:
        # Bez t_eval vrací ODE45_REFINE = 4 body na krok řešiče (jako ode45, STYLE.md §3.5):
        # s max_step 0,1 dne 303 bodů kroků na 30 dní, tj. 4·302 + 1 = 1209 bodů.
        t, y = solver.simulate_reference(spec_of("sir"), load().reference)
        assert solver.ODE45_REFINE == 4
        assert len(t) == 1209 and y.shape == (1209, 3)
        steps, _ = solver.solver_steps(t, y)
        assert t[0] == 0.0 and t[-1] == 30.0 and len(steps) == 303
        assert np.all(np.diff(steps) <= 0.1 + 1e-12) and np.all(np.diff(t) > 0)
        # vnitřní body dělí každý krok na čtvrtiny
        np.testing.assert_allclose(t[1::4] - t[0:-1:4], np.diff(steps) / 4, rtol=1e-12)

    @student_task
    def test_no_max_step_fails_without_extrapolation(self) -> None:
        # Experiment reference_no_max_step: RK45 (rtol 1e-3, atol 1e-6) bez omezení kroku
        # skončí se status −1 v t = 94,937 dne (I ≈ −2e15); v bodech kroků je první záporné
        # I v t = 51,892 dne po kroku délky 10,129 dne (brief_lit: 94,9 / 51,89; probe_blas.py:
        # stejné na všech jádrech BLAS). Ve výstupu se 4 body na krok je I < 0 už v t = 38,321
        # dne (hustý výstup uvnitř kroku 34,88 → 41,76 dne). Řešení končí posledním
        # spočteným bodem (žádná extrapolace).
        cfg = load("reference_no_max_step")
        with pytest.raises(solver.DivergenceError, match="status −1") as info:
            solver.simulate_reference(solver.seasonal_spec(cfg.seasonal), cfg.reference)
        t_out, y_out = info.value.t, info.value.y
        assert t_out[np.flatnonzero(y_out[:, 1] < 0)[0]] == pytest.approx(38.321, abs=0.01)
        t, y = solver.solver_steps(t_out, y_out)
        assert t[-1] == t_out[-1] == pytest.approx(94.937, abs=0.01)
        assert y[-1, 1] < -1e14
        first = int(np.flatnonzero(y[:, 1] < 0)[0])
        assert t[first] == pytest.approx(51.892, abs=0.01)
        assert t[first] - t[first - 1] == pytest.approx(10.129, abs=0.01)
        assert len(t) == 85 and len(t_out) == 337

    @student_task
    def test_small_atol_without_max_step(self) -> None:
        # Experiment reference_small_atol: atol 1e-25 < min I ≈ 6e-21, řešení kladné.
        cfg = load("reference_small_atol")
        t, y = solver.simulate_reference(solver.seasonal_spec(cfg.seasonal), cfg.reference)
        assert t[-1] == 3650.0 and y[:, 1].min() > 0

    def test_blow_up_guard(self) -> None:
        # Pravá strana s chybným znaménkem (exponenciální růst I) se zastaví pojistkou.
        spec = replace(spec_of("sir"), rhs=lambda t, y: np.array([0.0, 0.5 * y[1], 0.0]),
                       t_end=3650.0)
        with pytest.raises(solver.DivergenceError, match="přesáhlo") as info:
            solver.simulate_reference(spec, load().reference)
        assert info.value.y[-1, 1] >= solver.BLOW_UP_FACTOR * 763 * (1 - 1e-9)

    def test_step_limit_guard(self, monkeypatch) -> None:
        # Mez počtu kroků (pojistka proti tuhé divergující úloze, např. při chybném znaménku
        # v pravé straně; viz docs/wp_log/WP-3.6/student_checks.sh, scénář 7). Mechanismus
        # se ověřuje na obecné soustavě y' = 0: s max_step 0,1 dne potřebuje 36 500 kroků
        # na 10 let, mez je zde zmenšena na 2000 kroků, výpočet se tedy zastaví asi v t = 200
        # (první kroky jsou kratší).
        monkeypatch.setattr(solver, "STEP_LIMIT_MIN", 2000)
        monkeypatch.setattr(solver, "STEP_LIMIT_FACTOR", 0.0)
        spec = replace(spec_of("sirs"), rhs=lambda t, y: np.zeros_like(y))
        with pytest.raises(solver.DivergenceError, match="víc než 2000 kroků") as info:
            solver.simulate_reference(spec, load().reference)
        t, y = solver.solver_steps(info.value.t, info.value.y)
        assert len(t) == 2002 and len(info.value.t) == 2001 * solver.ODE45_REFINE + 1
        assert 199.0 < t[-1] <= 200.1 + 1e-9
        np.testing.assert_array_equal(y, np.broadcast_to(spec.y0, y.shape))


def decay(t: float, y: np.ndarray) -> np.ndarray:
    return -0.1 * y


class TestReferenceCache:
    # Mezipaměť řešení solve_ivp v testech fází a grafů (conftest.cached_reference,
    # STYLE.md §4): změna kteréhokoli vstupu simulace musí vést k novému výpočtu a volající
    # dostane kopii. Místo solve_ivp se počítají volání náhradní funkce.
    @pytest.fixture
    def cached(self, monkeypatch):
        import conftest
        monkeypatch.setattr(conftest, "_REFERENCE_CACHE", {})
        calls: list[int] = []

        def simulate(spec, ref, t_eval=None):
            calls.append(1)
            if spec.t_end < 0:
                raise solver.DivergenceError("diverguje", np.zeros(2), np.zeros((2, 3)))
            return np.array([0.0, float(len(calls))]), np.zeros((2, len(spec.states)))

        return cached_reference(simulate), calls

    def test_key_has_all_inputs(self, cached) -> None:
        call, calls = cached
        # pravá strana nezávislá na studentských úkolech (klíč ji vyhodnocuje)
        spec = replace(spec_of("seasonal", "extinction_import"), rhs=decay)
        ref = load().reference
        call(spec, ref)
        call(replace(spec, y0=spec.y0.copy()), ref)
        assert len(calls) == 1, "stejné vstupy se mají počítat jednou"
        variants = {
            "title": (replace(spec, title="jiný model"), ref, None),
            "states": (replace(spec, states=("A", "B", "C")), ref, None),
            "rhs": (replace(spec, rhs=lambda t, y: 1.01 * spec.rhs(t, y)), ref, None),
            "y0": (replace(spec, y0=spec.y0 + np.array([0.0, 1.0, -1.0])), ref, None),
            "t_end": (replace(spec, t_end=spec.t_end - 1.0), ref, None),
            "extinction": (replace(spec, extinction=None), ref, None),
            "extinction.import_day": (replace(spec, extinction=replace(
                spec.extinction, import_day=90.0)), ref, None),
            "ref": (spec, replace(ref, rtol=ref.rtol / 10), None),
            "t_eval": (spec, ref, np.linspace(0.0, spec.t_end, 11)),
        }
        for name, (s, r, t_eval) in variants.items():
            before = len(calls)
            call(s, r, t_eval)
            assert len(calls) == before + 1, f"změna vstupu {name} nevede k novému výpočtu"

    def test_returns_copy(self, cached) -> None:
        call, calls = cached
        spec = replace(spec_of("sir"), rhs=decay)
        t, y = call(spec, load().reference)
        t[:] = -1.0
        y[:] = -1.0
        t2, y2 = call(spec, load().reference)
        assert len(calls) == 1 and t2.tolist() == [0.0, 1.0] and not np.any(y2)
        wrong = replace(spec, t_end=-1.0)
        for _ in range(2):
            with pytest.raises(solver.DivergenceError) as info:
                call(wrong, load().reference)
            assert not np.any(info.value.t)
            info.value.t[:] = 5.0
        assert len(calls) == 2


class TestExtinction:
    @student_task
    def test_threshold_dummy(self) -> None:
        # Experiment extinction_threshold s mřížkou 0,1 dne: vymření v t = 299,5 dne
        # (I klesne pod 1 osobu), další epidemie nenastane, S(3650) = 763 (brief_lit:
        # RK4 299,5 dne). Počet osob se zachová (1e-12).
        spec = spec_of("seasonal", "extinction_threshold")
        t, y = solver.simulate(DummyIntegrator(), spec, 0.1)
        np.testing.assert_allclose(solver.extinction_times(spec, t, y), [299.5], atol=1e-9)
        assert y[-1, 0] == pytest.approx(763.0, abs=1e-9) and y[-1, 1] == 0.0
        assert np.max(np.abs(y.sum(axis=1) - 763.0)) < 1e-9
        assert y[t <= 365, 1].max() == pytest.approx(321.158, abs=1e-3)
        assert np.all(np.diff(t) >= 0)

    @student_task
    def test_threshold_reference_event(self) -> None:
        # solve_ivp hlídá práh událostí: vymření v t = 299,44 dne (brief_lit: 299,4 dne).
        cfg = load("extinction_threshold")
        spec = solver.seasonal_spec(cfg.seasonal)
        t, y = solver.simulate_reference(spec, cfg.reference)
        times = solver.extinction_times(spec, t, y)
        assert times == pytest.approx([299.442], abs=1e-3)
        assert y[np.searchsorted(t, times[0]), 1] == pytest.approx(1.0, abs=1e-6)

    @student_task
    @pytest.mark.parametrize("name, expected", [("extinction_import", [169.643, 137.3454]),
                                                ("extinction_import_day_90",
                                                 [314.9606, 260.2728])])
    def test_import(self, name, expected) -> None:
        # Zavlečení v den 60: maxima I 169,643 (1. rok) a 137,345 (2. rok); v den 90:
        # 314,961 a 260,273 (brief_lit: 169,64 / 137,35 a 314,96 / 260,27). Vymření
        # v t = 0,1 dne a pak každý rok v den 299,5.
        spec = spec_of("seasonal", name)
        t, y = solver.simulate(DummyIntegrator(), spec, 0.1)
        times = solver.extinction_times(spec, t, y)
        np.testing.assert_allclose(times, [0.1, *(299.5 + 365.0 * k for k in range(10))],
                                   atol=1e-6)
        maxima = [y[(t >= 365 * k) & (t <= 365 * (k + 1)), 1].max() for k in range(2)]
        np.testing.assert_allclose(maxima, expected, atol=1e-3)
        assert np.max(np.abs(y.sum(axis=1) - 763.0)) < 1e-9

    def test_segments_with_stub_solver(self) -> None:
        # Spojení úseků: skok I → R v bodě vymření a S → I při zavlečení (počet osob stejný).
        spec = replace(spec_of("seasonal"), t_end=10.0,
                       extinction=solver.Extinction(0.5, 0.0, 4.0, 2.0, 5.0))

        def solve(t0, t1, y0):      # I se každý den zmenší na polovinu (přejde do R)
            t = np.arange(t0, t1 + 1e-9, 1.0)
            i = y0[1] * 0.5 ** (t - t0)
            y = np.column_stack([np.full(t.size, y0[0]), i, y0[2] + y0[1] - i])
            return t, y, solver.first_extinction(spec, t, y)

        t, y = solver.run_segments(replace(spec, y0=np.array([10.0, 1.0, 0.0])), solve)
        # I: 1 → 0,5 → 0,25 < 0,5: vymření v t = 2; zavlečení 2 osob v t = 4 a 9;
        # 2 → 1 → 0,5 → 0,25: vymření v t = 7; v t = 10 je I = 1.
        np.testing.assert_allclose(solver.extinction_times(spec, t, y), [2.0, 7.0])
        assert y[-1].tolist() == pytest.approx([6.0, 1.0, 4.0])
        np.testing.assert_allclose(y.sum(axis=1), 11.0)


class TestLoadIntegrator:
    def test_broken_file(self, tmp_path: Path, monkeypatch) -> None:
        (tmp_path / "integrators.py").write_text("def broken(:\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "integrators", raising=False)
        with pytest.raises(NotImplementedError, match="Úkol: Soubor integrators.py nelze "
                                                      "načíst \\(syntaktická chyba na řádku 1\\)"):
            solver.load_integrator("rk4")
        monkeypatch.delitem(sys.modules, "integrators", raising=False)
