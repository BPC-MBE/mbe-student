# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 4
Soubor  : tests/test_app.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy fází cvičení (windkessel/app.py): výpočet tlaků v poslední periodě, předvídatelná
    chyba v integraci průtoku se ohlásí hláškou „Úkol:“ s návodem, regulace dopočte
    amplitudu průtoku pro stejný tepový objem a fáze modelu pokračuje i tehdy, když vlastní
    integrátor ještě není doplněný; dikrotický zářez a objemy při zpětném toku (rozšiřující úkol 7);
    tlaky a zpoždění v dvoubuněčném modelu (rozšiřující úkol 8).
    Studentské úkoly jsou v testech nahrazené náhradními
    funkcemi, testy proto nezávisí na jejich stavu.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from conftest import DummyIntegrator
from windkessel import app
from windkessel.config import Wk2Config, load_config
from windkessel.solver import ModelSpec, model_params
from main import CONFIG_FILES

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")


@pytest.fixture
def cfg():
    return load_config(*CONFIG_FILES)


class TestPressureSummary:
    def test_sine(self) -> None:
        # P = 100 + 20·sin(2πt/0,8): v poslední periodě maximum 120, minimum 80, střed 100.
        t = np.linspace(0.0, 4.0, 40001)
        p = 100 + 20 * np.sin(2 * np.pi * t / 0.8)
        sys_p, dia_p, mean = app.pressure_summary(t, p, 0.8)
        assert sys_p == pytest.approx(120.0, abs=1e-6)
        assert dia_p == pytest.approx(80.0, abs=1e-6)
        assert mean == pytest.approx(100.0, abs=1e-6)

    def test_last_period_window(self) -> None:
        # Okno je přesně [t_end − T, t_end] i tehdy, když t_end − T neleží na mřížce.
        t = np.linspace(0.0, 10.0, 1001)
        tt, pp = app.last_period(t, 2 * t, 60 / 72)
        assert tt[0] == pytest.approx(10.0 - 60 / 72, abs=1e-12) and tt[-1] == 10.0
        assert pp[0] == pytest.approx(2 * (10.0 - 60 / 72), abs=1e-12)
        assert np.all(np.diff(tt) > 0)

    def test_mean_independent_of_grid(self) -> None:
        # Hrubá mřížka (krok 0,01 s), perioda 60/72 s není násobkem kroku: střední tlak
        # 100 mmHg i tak s chybou pod 1e-3 mmHg (okno zkrácené na mřížku dávalo chybu 0,07 mmHg).
        t = np.linspace(0.0, 10.0, 1001)
        period = 60 / 72
        p = 100 + 20 * np.sin(2 * np.pi * t / period + 1.0)
        _, _, mean = app.pressure_summary(t, p, period)
        assert mean == pytest.approx(100.0, abs=1e-3)


class TestVolumes:
    def test_wrong_shape_is_reported(self, cfg, monkeypatch) -> None:
        # Funkce, která vrátí jen celkový objem (číslo), se ohlásí hláškou s návodem.
        monkeypatch.setattr(app, "flow_of", lambda params: (lambda t: np.ones_like(t)))
        monkeypatch.setattr(app, "cumulative_volume", lambda t, q: float(np.sum(q)))
        params = app.model_params(cfg.wk2)
        with pytest.raises(NotImplementedError) as info:
            app.volumes(params, 1.0, 0.1)
        msg = str(info.value)
        assert msg.startswith("Úkol: Funkce cumulative_volume") and "Opravte" in msg
        assert msg.endswith("(windkessel/model.py).")

    def test_stroke_and_minute_volume(self, cfg, monkeypatch) -> None:
        # Náhradní průtok 0,6 l/s v první polovině periody, jinak 0 (TF = 72 min^-1),
        # a náhradní integrace (lichoběžníky přes numpy): TO = 0,6·(0,8333/2) = 0,25 l,
        # MO = 72·0,25 = 18 l/min (perioda 60/72 s dělí 60 s beze zbytku).
        period = 60 / 72

        def flow(params):
            return lambda t: np.where(np.mod(t, period) < period / 2, 0.6, 0.0)

        def volume(t, q):
            return np.concatenate(([0.0], np.cumsum(np.diff(t) * (q[:-1] + q[1:]) / 2)))

        monkeypatch.setattr(app, "flow_of", flow)
        monkeypatch.setattr(app, "cumulative_volume", volume)
        _, _, _, stroke, minute = app.volumes(app.model_params(cfg.wk2), 60.0, 1e-4)
        assert stroke == pytest.approx(0.25, abs=1e-4)
        assert minute == pytest.approx(18.0, abs=1e-2)


class TestVasodilation:
    def test_regulation_uses_amplitude_function(self, tmp_path, cfg, monkeypatch, capsys) -> None:
        # Amplitudu po regulaci určí regulated_amplitude (zde náhradní funkce, D74). Fáze
        # nesmí záviset na úkolu 1 c (stroke_volume_analytic); tepový objem je náhradní.
        def not_done(*args, **kw):
            raise NotImplementedError("Úkol: úkol 1 c")
        calls = []
        monkeypatch.setattr(app, "stroke_volume_analytic", not_done)
        monkeypatch.setattr(app, "cumulative_volume", not_done)
        monkeypatch.setattr(app, "regulated_amplitude",
                            lambda *args: calls.append(args) or 33.0)
        monkeypatch.setattr(app, "stroke_volume_quad", lambda params: 0.0)
        monkeypatch.setattr(app, "run_model",
                            lambda *args, **kw: app.ModelRun(None, None, None, None))
        app.phase_vasodilation(cfg, tmp_path)
        out = capsys.readouterr().out
        assert calls == [(20.0, 72.0, 100.0)]
        assert "Regulace: TF = 100 min^-1, Qm = 33 l/min" in out
        assert out.count("R = 12 mmHg·min/l") == 2 and "R = 15 mmHg·min/l" in out
        assert "TF = 100 min^-1, Qm = 33 l/min; TO" in out

    def test_regulation_not_done(self, tmp_path, cfg, monkeypatch, capsys) -> None:
        # Nedoplněná regulated_amplitude: hláška „Úkol:“, simuluje se původní stav
        # a vazodilatace.
        def not_done(*args):
            raise NotImplementedError("Úkol: Doplňte amplitudu průtoku po regulaci.")
        labels = []
        monkeypatch.setattr(app, "regulated_amplitude", not_done)
        monkeypatch.setattr(app, "stroke_volume_quad", lambda params: 0.0)
        monkeypatch.setattr(app, "run_model", lambda name, params, *args, **kw: labels.append(
            params.R) or app.ModelRun(None, None, None, None))
        app.phase_vasodilation(cfg, tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte amplitudu průtoku po regulaci.") == 1
        assert labels == [15 * 60, 12 * 60] and "vazodilatace a regulace" not in out

    @student_task
    @pytest.mark.parametrize("q_max, heart_rate, expected_ml", [
        (20.0, 72.0, 88.41941283), (25.0, 100.0, 79.57747155)])
    def test_stroke_volume_quad(self, q_max, heart_rate, expected_ml) -> None:
        # Integrál průtoku přes periodu: TO = 88,42 ml (zadání), 79,58 ml (Qm 25, TF 100;
        # verify_cv04.py). Potřebuje jen flow_rate (úkol 1).
        params = model_params(Wk2Config(R=15.0, C=0.001, q_max=q_max, heart_rate=heart_rate,
                                        P0=0.0))
        assert app.stroke_volume_quad(params) * 1000 == pytest.approx(expected_ml, abs=1e-7)


def fake_spec() -> ModelSpec:
    """Náhradní model dx/dt = −x s výstupem P = x (nezávisí na studentských úkolech)."""
    return ModelSpec(
        "Náhradní model", ("P",), lambda params: (lambda t, y: -y),
        lambda t, y, params: {"Q": np.zeros_like(t), "P": y[:, 0]},
        lambda t, params: np.exp(-t)[:, None])


class TestPartialIntegrator:
    def test_missing_integrator_is_reported_once(self, tmp_path, cfg, monkeypatch,
                                                 capsys) -> None:
        # Vlastní integrátor „není doplněný“: fáze vypíše hlášku jednou a použije solve_ivp.
        class Missing:
            def solve(self, *args):
                raise NotImplementedError("Úkol: Doplňte krok RK4 (integrators.py).")

        monkeypatch.setitem(app.MODELS, "wk2", fake_spec())
        monkeypatch.setattr(app, "load_integrator", lambda method: Missing())
        monkeypatch.setattr(app, "plot_model", lambda *args: None)
        cfg = replace(cfg, wk2=replace(cfg.wk2, P0=1.0))
        app.phase_wk2(cfg, tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte krok RK4") == 1
        assert "solve_ivp (RK45, rtol = 0.001, atol = 1e-06, max_step = 0.01 s)" in out
        assert "Rungeova-Kuttova metoda 4. řádu, h" not in out

    def test_with_integrator(self, tmp_path, cfg, monkeypatch, capsys) -> None:
        monkeypatch.setitem(app.MODELS, "wk2", fake_spec())
        monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
        monkeypatch.setattr(app, "plot_model", lambda *args: None)
        cfg = replace(cfg, wk2=replace(cfg.wk2, P0=1.0))
        app.phase_wk2(cfg, tmp_path)
        out = capsys.readouterr().out
        assert "Rungeova-Kuttova metoda 4. řádu, h = 0.001 s: 10001 bodů" in out
        assert "Diastola od t = 9.584 s" in out  # první bod mřížky po 11,5 periody


class TestNotch:
    def test_notch_found(self) -> None:
        # P = 100 − t/0,01 do 0,02 s, pak vzestup 50·(t − 0,02) do 0,04 s, pak pokles:
        # minimum 98 mmHg za 0,02 s, maximum 99 mmHg za 0,04 s, vzestup 1 mmHg.
        t = np.linspace(1.0, 1.2, 2001)
        x = t - 1.0
        p = np.where(x <= 0.02, 100 - x / 0.01,
                     np.where(x <= 0.04, 98 + 50 * (x - 0.02), 99 - 20 * (x - 0.04)))
        notch = app.notch_summary(t, p, 1.0, 1.2)
        assert (notch.t_min, notch.p_min) == pytest.approx((0.02, 98.0), abs=1e-9)
        assert (notch.t_max, notch.p_max) == pytest.approx((0.04, 99.0), abs=1e-9)
        assert notch.rise == pytest.approx(1.0, abs=1e-9)

    def test_no_notch_for_kink(self) -> None:
        # Zlom bez lokálního minima (pokles se jen zpomalí): zářez není.
        t = np.linspace(0.0, 0.4, 401)
        p = np.where(t < 0.1, 120 - 200 * t, 100 - 100 * (t - 0.1))
        assert app.notch_summary(t, p, 0.0, 0.4) is None

    def test_window(self) -> None:
        # Minimum mimo zadaný interval se nepočítá.
        t = np.linspace(0.0, 1.0, 1001)
        p = (t - 0.8) ** 2
        assert app.notch_summary(t, p, 0.0, 0.5) is None
        assert app.notch_summary(t, p, 0.0, 1.0).t_min == pytest.approx(0.8, abs=1e-9)

    def test_end_of_systole(self) -> None:
        # Poslední celá perioda do 10 s pro T = 60/72 s: 11·T + T/2 = 9,5833 s.
        assert app.end_of_systole(np.linspace(0.0, 10.0, 11), 60 / 72) == pytest.approx(
            11.5 * 60 / 72, abs=1e-12)


class TestBackflowPhase:
    @student_task
    @pytest.mark.parametrize("s", ["bf3", "bfalt"])
    def test_backflow_volumes(self, reference, s) -> None:
        # Regurgitovaný a čistý tepový objem (reference mpmath); bf3: 2,12 a 77,46 ml.
        from conftest import backflow_params
        back, net = app.backflow_volumes(backflow_params(reference, s, "wk3"))
        assert back == pytest.approx(float(reference[f"VB_{s}"]), rel=1e-9)
        assert net == pytest.approx(float(reference[f"TO_{s}"]), rel=1e-9)

    def test_not_done_is_reported_once(self, tmp_path, cfg, monkeypatch, capsys) -> None:
        # Nedoplněný rozšiřující úkol 7: hláška „Úkol:“ jednou, simulace bez zpětného toku
        # proběhnou.
        def not_done(*args):
            raise NotImplementedError("Úkol: Doplňte průtok se zpětným tokem.")
        monkeypatch.setattr(app, "backflow_volumes", not_done)
        monkeypatch.setattr(app, "run_model",
                            lambda *args, **kw: app.ModelRun(None, None, None, None))
        app.phase_backflow(cfg, tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte průtok se zpětným tokem.") == 1
        assert "Qb = 5 l/min, d = 40 ms (ilustrativní hodnoty)" in out

    def test_without_backflow(self, tmp_path, cfg, monkeypatch, capsys) -> None:
        # Qb = 0: simulují se jen modely bez zpětného toku (experiment_no_backflow.yaml).
        runs = []
        monkeypatch.setattr(app, "run_model", lambda name, params, *args, **kw: runs.append(
            (name, params.q_back)) or app.ModelRun(None, None, None, None))
        app.phase_backflow(replace(cfg, backflow=replace(cfg.backflow, q_back=0.0)), tmp_path)
        assert runs == [("wk3", 0.0), ("wk4", 0.0)]


class TestCellular:
    def test_cell_summary(self) -> None:
        # P1 = 100 + 20·sin(2πt/T), P2 = 95 + 25·sin(2π(t − 0,05)/T): pulsový tlak 40 a 50,
        # střední 100 a 95 mmHg, maximum P2 o 0,05 s později.
        period = 0.8
        t = np.linspace(0.0, 8.0, 80001)
        p1 = 100 + 20 * np.sin(2 * np.pi * t / period)
        p2 = 95 + 25 * np.sin(2 * np.pi * (t - 0.05) / period)
        sm = app.cell_summary(t, p1, p2, period)
        assert (sm.sys1, sm.dia1, sm.pulse1, sm.mean1) == pytest.approx((120, 80, 40, 100),
                                                                         abs=1e-6)
        assert (sm.sys2, sm.dia2, sm.pulse2, sm.mean2) == pytest.approx((120, 70, 50, 95),
                                                                         abs=1e-6)
        assert sm.delay == pytest.approx(0.05, abs=1e-9)

    def test_phase_without_results(self, tmp_path, cfg, monkeypatch, capsys) -> None:
        # Nedoplněný úkol: fáze vypíše jen parametry odvozené ze 4WK (C1 = 0,6·C …).
        monkeypatch.setattr(app, "run_model",
                            lambda *args, **kw: app.ModelRun(None, None, None, None))
        monkeypatch.setattr(app, "plot_cells", lambda *args: pytest.fail("graf bez dat"))
        app.phase_cellular(cfg, tmp_path)
        out = capsys.readouterr().out
        assert "C1 = 0.0006 l/mmHg, C2 = 0.0004 l/mmHg" in out
        assert "Rp = R − R1 = 16.25 mmHg·min/l" in out and "aorta P1" not in out
