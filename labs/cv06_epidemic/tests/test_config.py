# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 6
Soubor  : tests/test_config.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy konfigurace (configs/base.yaml a experimenty): výchozí hodnoty podle zadání
    a modelů v Simulinku, sloučení overlay souborů, kontrola neplatných hodnot
    a upozornění, vstupní skript main.py.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import pytest

from epidemic import app
from epidemic.config import config_warnings, load_config
import main as entry
from main import CONFIG_FILES, HERE, main

matplotlib.use("Agg")  # grafy v testech se nezobrazují

EXPERIMENTS = sorted((HERE / "configs").glob("experiment_*.yaml"))


def overlay(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overlay.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestConfig:
    def test_base_values(self) -> None:
        # Hodnoty z modelů v Simulinku (base.yaml, hlavička) a rozhodnutí D79.
        cfg = load_config(*CONFIG_FILES)
        assert (cfg.solver.method, cfg.solver.h) == ("rk4", 0.1)
        ref = cfg.reference
        assert (ref.method, ref.rtol, ref.atol, ref.max_step) == ("RK45", 1e-3, 1e-6, 0.1)
        sir = cfg.sir
        assert (sir.r, sir.a, sir.y0, sir.t_end) == (0.00218, 0.44, [762.0, 1.0, 0.0], 30.0)
        sirs = cfg.sirs
        assert (sirs.r, sirs.a, sirs.immunity_days, sirs.t_end) == (0.00218, 0.44, 90.0,
                                                                     3650.0)
        seas = cfg.seasonal
        assert (seas.amplitude, seas.bias, seas.period, seas.a, seas.immunity_days) == (
            0.0028, 0.00218, 365.0, 0.44, 90.0)
        assert seas.phase == pytest.approx(math.pi / 2, abs=1e-15)
        assert (seas.extinction_threshold, seas.import_day) == (0.0, -1.0)
        seirs = cfg.seirs
        assert (seirs.r, seirs.incubation_days, seirs.infectious_days, seirs.immunity_days,
                seirs.y0, seirs.t_end) == (0.00218, 6.0, 21.0, 180.0, [762.0, 0.0, 1.0, 0.0],
                                           365.0)
        au = cfg.automaton
        assert (au.rows, au.cols, au.seed, au.train, au.closure, au.cure) == (40, 80, 1, True,
                                                                              False, False)

    def test_experiments_exist(self) -> None:
        names = {p.stem.removeprefix("experiment_") for p in EXPERIMENTS}
        assert {"method_euler", "step_1", "reference_no_max_step", "extinction_threshold",
                "extinction_import", "subthreshold", "herd_immunity_72", "herd_immunity_75",
                "long_immunity", "automaton_no_train", "automaton_closure",
                "automaton_cure", "automaton_seed_7"} <= names

    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_experiment_loads(self, path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, path)
        assert config_warnings(cfg) == []

    def test_overlay_overrides_only_given_keys(self, tmp_path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, overlay(tmp_path, "solver:\n  h: 0.2\n"))
        assert cfg.solver.h == 0.2 and cfg.solver.method == "rk4"
        assert cfg.sir.r == 0.00218

    @pytest.mark.parametrize("text, fragment", [
        ("solver:\n  h: 0\n", "solver.h"),
        ("solver:\n  h: abc\n", "solver.h"),
        ("solver:\n  method: rk45\n", "solver.method"),
        ("solver:\n  step: 0.1\n", "Neznámý klíč"),
        ("reference:\n  rtol: 0\n", "rtol"),
        ("reference:\n  method: ode45\n", "reference.method"),
        ("reference:\n  max_step: -1\n", "max_step"),
        ("sir:\n  r: 0\n", "sir.r"),
        ("sir:\n  a: .nan\n", "sir.a"),
        ("sir:\n  y0: [762, 1]\n", "sir.y0"),
        ("sir:\n  y0: [762, -1, 0]\n", "sir.y0"),
        ("sir:\n  phase_s0: [762, 0]\n", "sir.phase_s0"),
        ("sirs:\n  immunity_days: 0\n", "sirs.immunity_days"),
        ("seasonal:\n  period: 0\n", "seasonal.period"),
        ("seasonal:\n  amplitude: -0.001\n", "seasonal.amplitude"),
        ("seasonal:\n  extinction_threshold: -1\n", "seasonal.extinction_threshold"),
        ("seasonal:\n  import_day: 400\n", "seasonal.import_day"),
        ("seasonal:\n  import_count: 0\n", "seasonal.import_count"),
        ("seirs:\n  incubation_days: 0\n", "seirs.incubation_days"),
        ("seirs:\n  y0: [762, 1, 0]\n", "seirs.y0"),
        ("automaton:\n  rows: 3\n", "automaton.rows"),
        ("automaton:\n  rows: 40.5\n", "automaton.rows"),
        ("automaton:\n  city_b: [8, 31, 10, 25]\n", "zleva doprava"),
        ("automaton:\n  city_a: [8, 31, 2]\n", "automaton.city_a"),
        ("automaton:\n  city_c: [8, 31, 58, 85]\n", "automaton.city_c"),
        ("automaton:\n  p_infect: 1.5\n", "automaton.p_infect"),
        ("automaton:\n  start_cell: [50, 4]\n", "automaton.start_cell"),
        ("automaton:\n  infectious_steps: 0\n", "infectious_steps"),
        ("automaton:\n  close_step: -2\n", "automaton.close_step"),
        ("automaton:\n  snapshots: [0, 300]\n", "automaton.snapshots"),
        ("automaton:\n  train: 1\n", "automaton.train"),
        ("plotting:\n  figsize: [9]\n", "plotting.figsize"),
        ("plotting:\n  colors: [red]\n", "plotting.colors"),
        ("extra:\n  a: 1\n", "Neznámá sekce"),
        ("sir: [1, 2\n", "YAML"),
        ("- 1\n- 2\n", "slovník"),
    ])
    def test_invalid_overlay(self, tmp_path: Path, text: str, fragment: str) -> None:
        with pytest.raises(ValueError, match=fragment):
            load_config(*CONFIG_FILES, overlay(tmp_path, text))

    @pytest.mark.parametrize("text, fragment", [
        ("sir:\n  y0: [762, 0, 1]\n", "sir.y0"),
        ("seirs:\n  y0: [762, 0, 0, 1]\n", "seirs.y0"),
        ("seasonal:\n  amplitude: 0\n", "seasonal.amplitude"),
    ])
    def test_warnings(self, tmp_path: Path, text: str, fragment: str) -> None:
        # Hodnoty, se kterými výpočet funguje, ale odchylují se od zadání.
        messages = config_warnings(load_config(*CONFIG_FILES, overlay(tmp_path, text)))
        assert len(messages) == 1 and fragment in messages[0]

    def test_no_warning_for_base(self) -> None:
        assert config_warnings(load_config(*CONFIG_FILES)) == []

    def test_missing_key(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        text = CONFIG_FILES[0].read_text(encoding="utf-8")
        base.write_text(text.replace("  import_count: 1.0", "  # import_count"),
                        encoding="utf-8")
        with pytest.raises(ValueError, match="chybí klíč: import_count"):
            load_config(base)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Soubor neexistuje.yaml neexistuje."):
            load_config(*CONFIG_FILES, tmp_path / "neexistuje.yaml")

    def test_directory_instead_of_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="je adresář"):
            load_config(*CONFIG_FILES, tmp_path)


class TestMain:
    def test_phases(self) -> None:
        assert entry.PHASES == app.PHASES == (
            app.phase_sir, app.phase_sir_analysis, app.phase_sirs, app.phase_sirs_seasonal,
            app.phase_seirs, app.phase_automaton)

    def test_runs(self, tmp_path: Path, capsys, monkeypatch) -> None:
        # Kód 0 i s nedokončenými úkoly (vypíší se hlášky „Úkol:“). Výstupy jdou do
        # output/<experiment>/ (v testech dočasný adresář, viz conftest.py) i s použitou
        # konfigurací. Kvůli době běhu jen fáze modelu SIR; všechny fáze se všemi
        # experimenty spouští test_plotting.py a ověření v docs/wp_log/WP-3.6.
        monkeypatch.setattr(entry, "PHASES", (app.phase_sir, app.phase_sir_analysis))
        path = HERE / "configs" / "experiment_subthreshold.yaml"
        assert main([str(path)]) == 0
        out = capsys.readouterr().out
        assert "Traceback" not in out
        assert "Grafy uloženy do output/experiment_subthreshold/" in out
        run = tmp_path / "output" / path.stem
        assert load_config(run / "config.yaml") == load_config(*CONFIG_FILES, path)

    def test_bad_config(self, tmp_path: Path, capsys) -> None:
        assert main([str(overlay(tmp_path, "solver:\n  h: 0\n"))]) == 1
        assert "Chyba konfigurace" in capsys.readouterr().out
