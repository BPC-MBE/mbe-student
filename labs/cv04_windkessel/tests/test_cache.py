# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 4
Soubor  : tests/test_cache.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy mezipaměti simulací v testech (fixture cached_model_runs v conftest.py, STYLE.md
    §4): výsledek s mezipamětí je shodný s výsledkem bez ní pro různé parametry, metodu,
    krok, nastavení reference a integrátor; vrací se kopie (změna výsledku neovlivní další
    volání); hlášky „Úkol:“ a varování výpočtu se vypíší stejně jako bez mezipaměti; simulace
    čtoucí sekci konfigurace mimo klíč test shodí.
    Testy používají náhradní model a náhradní integrátory, nezávisí proto na stavu
    studentských úkolů ani continuity gate.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pytest

from conftest import DummyIntegrator
from windkessel import app
from windkessel.config import load_config
from windkessel.solver import ModelSpec, WindkesselParams
from main import CONFIG_FILES

TASK = "Úkol: zkušební hláška náhradního integrátoru."
WARNING = "Zkušební varování náhradního integrátoru."
PARAMS = WindkesselParams(R=2.0, C=1.0, R1=0.0, L=0.0, q_max=50.0, heart_rate=1.0,
                          y0=(80.0,))


def make_model() -> ModelSpec:
    """Náhradní model dy/dt = q_max − y/R (nezávisí na studentských úkolech)."""
    return ModelSpec("Náhradní model", ("P",),
                     lambda p: (lambda t, y: p.q_max - y / p.R),
                     lambda t, y, p: {"P": y[:, 0].copy()},
                     lambda t, p: np.zeros((len(t), 1)))


class TaskIntegrator:
    """Integrátor nedoplněného úkolu: ohlásí hlášku „Úkol:“."""

    def solve(self, f, t_span, y0, h):
        raise NotImplementedError(TASK)


class WarningIntegrator(DummyIntegrator):
    """Integrátor, který při výpočtu vydá varování (jako přetečení v numpy)."""

    def solve(self, f, t_span, y0, h):
        warnings.warn(WARNING, RuntimeWarning)
        return super().solve(f, t_span, y0, h)


@pytest.fixture
def cfg(monkeypatch):
    """Krátká simulace (1,5 s) náhradního modelu; integrátor DummyIntegrator."""
    monkeypatch.setitem(app.MODELS, "cache_test", make_model())
    monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
    base = load_config(*CONFIG_FILES)
    return replace(base, time=replace(base.time, t_end=1.5),
                   solver=replace(base.solver, method="rk4", h=0.01))


def assert_same(a: app.ModelRun, b: app.ModelRun) -> None:
    """Dva výsledky run_model jsou shodné do posledního bitu."""
    for x, y in ((a.numerical, b.numerical), (a.reference, b.reference)):
        assert (x is None) == (y is None)
        if x is not None:
            for u, v in zip(x, y):
                np.testing.assert_array_equal(u, v)
    for x, y in ((a.outputs, b.outputs), (a.ref_outputs, b.ref_outputs)):
        assert (x is None) == (y is None)
        if x is not None:
            assert x.keys() == y.keys()
            for key in x:
                np.testing.assert_array_equal(x[key], y[key])


RTOL_BY_METHOD = {"euler": 1e-4, "rk2": 1e-5, "rk4": 1e-10}


def by_method(method: str) -> DummyIntegrator:
    """Náhradní integrátor, jehož výsledek závisí na metodě (jiná tolerance)."""
    return DummyIntegrator(rtol=RTOL_BY_METHOD[method])


def coarse(method: str) -> DummyIntegrator:
    """Jiný náhradní integrátor (hrubá tolerance) pro tutéž metodu."""
    return DummyIntegrator(rtol=1e-3, atol=1e-3)


def variants(cfg) -> list[tuple[str, WindkesselParams, object, str | None, object]]:
    """Volání run_model, která se od základu liší vždy v jediném vstupu klíče (parametry,
    krok, metoda jako argument nebo v konfiguraci, čas, reference, integrátor); ostatní
    vstupy včetně funkce load_integrator jsou stejné jako u základu."""
    return [
        ("základ", PARAMS, cfg, None, by_method),
        ("parametry", replace(PARAMS, R=4.0), cfg, None, by_method),
        ("počáteční podmínka", replace(PARAMS, y0=(60.0,)), cfg, None, by_method),
        ("krok", PARAMS, replace(cfg, solver=replace(cfg.solver, h=0.05)), None, by_method),
        ("metoda (argument)", PARAMS, cfg, "euler", by_method),
        ("metoda (konfigurace)", PARAMS,
         replace(cfg, solver=replace(cfg.solver, method="rk2")), None, by_method),
        ("čas", PARAMS, replace(cfg, time=replace(cfg.time, t_end=1.0)), None, by_method),
        ("reference", PARAMS, replace(cfg, reference=replace(cfg.reference, method="RK23")),
         None, by_method),
        ("integrátor", PARAMS, cfg, None, coarse),
    ]


class TestCachedModelRuns:
    def test_same_as_without_cache(self, cfg, request, monkeypatch) -> None:
        # Každá varianta vstupů dá s mezipamětí přesně tentýž výsledek jako bez ní, i když
        # se před ní spočítaly varianty lišící se jen v jednom vstupu (úplný klíč).
        original = app.run_model
        cases, expected = variants(cfg), []
        for _, params, c, method, loader in cases:
            monkeypatch.setattr(app, "load_integrator", loader)
            expected.append(original("cache_test", params, c, set(), method))
        request.getfixturevalue("cached_model_runs")
        assert app.run_model is not original
        for _ in range(2):          # první průchod plní mezipaměť, druhý z ní čte
            for (name, params, c, method, loader), want in zip(cases, expected):
                monkeypatch.setattr(app, "load_integrator", loader)
                got = app.run_model("cache_test", params, c, set(), method)
                try:
                    assert_same(got, want)
                except AssertionError as exc:
                    raise AssertionError(f"Varianta „{name}“ se liší od výpočtu bez "
                                         "mezipaměti (neúplný klíč?).") from exc

    def test_variants_differ(self, cfg, monkeypatch) -> None:
        # Pojistka testu výše: varianty se bez mezipaměti navzájem liší.
        runs = []
        for _, params, c, method, loader in variants(cfg):
            monkeypatch.setattr(app, "load_integrator", loader)
            runs.append(app.run_model("cache_test", params, c, set(), method))
        for i, a in enumerate(runs):
            for b in runs[i + 1:]:
                with pytest.raises(AssertionError):
                    assert_same(a, b)

    @pytest.mark.usefixtures("cached_model_runs")
    def test_returns_copy(self, cfg) -> None:
        # Změna vráceného výsledku neovlivní další volání.
        first = app.run_model("cache_test", PARAMS, cfg, set())
        keep = first.outputs["P"].copy()
        first.numerical[1][:] = -1.0
        first.outputs["P"][:] = -1.0
        first.outputs["navíc"] = keep
        second = app.run_model("cache_test", PARAMS, cfg, set())
        np.testing.assert_array_equal(second.outputs["P"], keep)
        assert np.all(second.numerical[1] != -1.0)
        assert "navíc" not in second.outputs

    def test_messages_repeated(self, cfg, request, monkeypatch, capsys) -> None:
        # Hláška „Úkol:“ se vypíše při každém volání s novou fází (nová množina printed)
        # a v téže fázi jen jednou, stejně jako bez mezipaměti.
        monkeypatch.setattr(app, "load_integrator", lambda method: TaskIntegrator())
        original = app.run_model

        def outputs(run_model) -> list[str]:
            texts = []
            for printed in (set(), set()):
                for _ in range(2):
                    run_model("cache_test", PARAMS, cfg, printed)
                    texts.append(capsys.readouterr().out)
            return texts

        expected = outputs(original)
        assert expected == [TASK + "\n", "", TASK + "\n", ""]
        request.getfixturevalue("cached_model_runs")
        assert outputs(app.run_model) == expected

    def test_warnings_repeated(self, cfg, request, monkeypatch) -> None:
        # Varování výpočtu se vydá při každém volání, stejně jako bez mezipaměti.
        monkeypatch.setattr(app, "load_integrator", lambda method: WarningIntegrator())
        with pytest.warns(RuntimeWarning, match=WARNING):
            app.run_model("cache_test", PARAMS, cfg, set())
        request.getfixturevalue("cached_model_runs")
        for _ in range(2):
            with pytest.warns(RuntimeWarning, match=WARNING):
                app.run_model("cache_test", PARAMS, cfg, set())

    def test_section_outside_key_fails(self, cfg, request, monkeypatch) -> None:
        # Simulace, která čte sekci konfigurace mimo klíč (zde backflow), test shodí.
        original = app.run_model

        def reads_backflow(name, params, c, printed, method=None):
            _ = c.backflow.q_back
            return original(name, params, c, printed, method)

        monkeypatch.setattr(app, "run_model", reads_backflow)
        request.getfixturevalue("cached_model_runs")
        with pytest.raises(AssertionError, match="RUN_MODEL_SECTIONS"):
            app.run_model("cache_test", replace(PARAMS, R=3.0), cfg, set())
