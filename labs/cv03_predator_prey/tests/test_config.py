# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 3
Soubor  : tests/test_config.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy konfigurace (configs/*.yaml) a vstupního skriptu main.py.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pytest

from predator_prey import app
from predator_prey.config import config_warnings, load_config
from main import CONFIG_FILES, HERE, main

matplotlib.use("Agg")  # grafy v testech se nezobrazují

EXPERIMENTS = sorted((HERE / "configs").glob("experiment_*.yaml"))


def overlay(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overlay.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestConfig:
    def test_base_values(self) -> None:
        # Výchozí hodnoty podle zadání (s. 13) a skriptů MATLAB (D37, D45).
        cfg = load_config(*CONFIG_FILES)
        m = cfg.model
        assert (m.P0, m.Q0, m.r, m.a, m.b, m.s) == (100.0, 10.0, 0.4, 0.03, 0.1, 0.1)
        assert cfg.time.t_end == 200.0
        assert (cfg.solver.methods, cfg.solver.h) == (["euler", "rk2", "rk4"], 0.1)
        assert (cfg.reference.rtol, cfg.reference.atol, cfg.reference.max_step) == (1e-3, 1e-6, 0)
        sw = cfg.sweep
        assert (sw.parameter, sw.start, sw.stop, sw.count, sw.method, sw.h) == (
            "r", 0.05, 0.5, 10, "rk2", 0.01)
        ts = cfg.three_species
        assert (ts.a, ts.b, ts.d, ts.e, ts.s, ts.P0, ts.Q0) == (0.005, 0.2, 5e-4, 0.3, 0.1,
                                                                100.0, 10.0)
        assert (ts.variants, ts.t_end, ts.method, ts.h) == (["a", "b"], 500.0, "rk4", 0.01)
        assert (cfg.variant_a.R, cfg.variant_a.T0) == (30.0, 1000.0)
        assert (cfg.variant_b.c, cfg.variant_b.K, cfg.variant_b.T0) == (100.0, 1500.0, 1000.0)
        au = cfg.automaton
        assert (au.size, au.sheep, au.wolves_side, au.iterations) == (40, 240, 7, 600)
        assert (au.p1, au.p2, au.p3) == (0.5, 0.4, 0.2)  # D68: p2 jako ř. 15 skriptu

    def test_experiments_exist(self) -> None:
        assert len(EXPERIMENTS) >= 1

    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_experiment_loads(self, path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, path)
        assert config_warnings(cfg) == []

    def test_simulink_initial(self) -> None:
        # Počáteční podmínky z modelu v Simulinku (Integrator T 800, T1 200), D45.
        cfg = load_config(*CONFIG_FILES, HERE / "configs" / "experiment_simulink_initial.yaml")
        assert (cfg.variant_a.T0, cfg.variant_b.T0) == (800.0, 200.0)

    def test_overlay_overrides_only_given_keys(self, tmp_path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, overlay(tmp_path, "solver:\n  h: 0.25\n"))
        assert cfg.solver.h == 0.25 and cfg.solver.methods == ["euler", "rk2", "rk4"]
        assert cfg.model.r == 0.4

    @pytest.mark.parametrize("text, fragment", [
        ("solver:\n  h: 0\n", "solver.h"),
        ("solver:\n  h: abc\n", "solver.h"),
        ("solver:\n  methods: [rk45]\n", "solver.methods"),
        ("solver:\n  methods: [euler, euler]\n", "vícekrát"),
        ("solver:\n  step: 0.1\n", "Neznámý klíč"),
        ("model:\n  P0: -1\n", "model.P0"),
        ("model:\n  r: .nan\n", "model.r"),
        ("time:\n  t_end: 0\n", "time.t_end"),
        ("reference:\n  rtol: 0\n", "rtol"),
        ("reference:\n  max_step: -1\n", "max_step"),
        ("sweep:\n  parameter: K\n", "sweep.parameter"),
        ("sweep:\n  count: 0\n", "sweep.count"),
        ("sweep:\n  count: 2.5\n", "celé číslo"),
        ("sweep:\n  parameter: P0\n  start: -10\n", "sweep.start"),
        ("sweep:\n  h: -0.01\n", "sweep.h"),
        ("three_species:\n  variants: [c]\n", "three_species.variants"),
        ("three_species:\n  variants: []\n", "three_species.variants"),
        ("three_species:\n  method: ode45\n", "three_species.method"),
        ("three_species:\n  h: 0\n", "three_species.h"),
        ("variant_b:\n  K: 0\n", "variant_b.K"),
        ("variant_a:\n  T0: -5\n", "variant_a.T0"),
        ("automaton:\n  p1: 1.5\n", "p1, p2 a p3"),
        ("automaton:\n  sheep: 2000\n", "automaton.sheep"),
        ("automaton:\n  wolves_side: 41\n", "wolves_side"),
        ("automaton:\n  size: 1\n", "automaton.size"),
        ("automaton:\n  iterations: 0\n", "iterations"),
        ("automaton:\n  seed: -1\n", "seed"),
        ("output:\n  automaton_every: 0\n", "automaton_every"),
        ("extra:\n  a: 1\n", "Neznámá sekce"),
        ("solver: [1, 2\n", "YAML"),
        ("- 1\n- 2\n", "slovník"),
    ])
    def test_invalid_overlay(self, tmp_path: Path, text: str, fragment: str) -> None:
        with pytest.raises(ValueError, match=fragment):
            load_config(*CONFIG_FILES, overlay(tmp_path, text))

    @pytest.mark.parametrize("text, fragment", [
        ("model:\n  r: -0.4\n", "model.r"),
        ("model:\n  s: 0\n", "model.s"),
        ("sweep:\n  parameter: a\n  start: 0\n", "sweep.start"),
        ("three_species:\n  d: 0\n", "three_species.d"),
        ("variant_a:\n  R: -1\n", "variant_a.R"),
    ])
    def test_warnings(self, tmp_path: Path, text: str, fragment: str) -> None:
        # Nekladné parametry výpočet nezastaví, ale odchylují se od zadání (s. 8).
        messages = config_warnings(load_config(*CONFIG_FILES, overlay(tmp_path, text)))
        assert len(messages) == 1 and fragment in messages[0]

    def test_no_warning_for_base(self) -> None:
        assert config_warnings(load_config(*CONFIG_FILES)) == []

    def test_missing_key(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        base.write_text(CONFIG_FILES[0].read_text(encoding="utf-8").replace("  seed: 1", "  # s"),
                        encoding="utf-8")
        with pytest.raises(ValueError, match="chybí klíč: seed"):
            load_config(base)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Soubor neexistuje.yaml neexistuje."):
            load_config(*CONFIG_FILES, tmp_path / "neexistuje.yaml")

    def test_directory_instead_of_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="je adresář"):
            load_config(*CONFIG_FILES, tmp_path)


# Celé běhy main.py v testech grafy neukládají (doba běhu); ukládání výstupů ověřuje
# test_plotting.py a celý běh s uložením spouští tools/check_labs.py.
NO_SAVE = "plotting:\n  save: false\n"


class TestMain:
    def test_runs(self, capsys, tmp_path: Path) -> None:
        # Kód 0 i s nedokončenými úkoly (vypíší se hlášky „Úkol:“).
        assert main([str(overlay(tmp_path, NO_SAVE))]) == 0
        assert "Traceback" not in capsys.readouterr().out

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize("name", ["experiment_step_1.yaml"])
    def test_runs_with_experiment(self, name: str, capsys, tmp_path: Path,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
        # Nestabilní výpočet s velkým krokem (Eulerova metoda s krokem 1 rok) nekončí
        # výjimkou ani varováním numpy o přetečení (varování je zde chybou testu). Kvůli
        # době běhu jen experimenty kroku; všechny experimenty spouští verify_cv03.py.
        # Krok solver.h čte jen fáze srovnání metod (PHASE_SECTIONS v test_plotting.py),
        # ostatní fáze dají totéž co v test_runs.
        monkeypatch.setattr("main.PHASES", (app.phase_compare,))
        assert main([str(HERE / "configs" / name), str(overlay(tmp_path, NO_SAVE))]) == 0
        assert "Traceback" not in capsys.readouterr().out

    def test_bad_config(self, tmp_path: Path, capsys) -> None:
        assert main([str(overlay(tmp_path, "solver:\n  h: 0\n"))]) == 1
        assert "Chyba konfigurace" in capsys.readouterr().out
