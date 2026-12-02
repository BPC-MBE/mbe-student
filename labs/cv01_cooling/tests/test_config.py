# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 1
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

from cooling.config import config_warnings, load_config
from main import CONFIG_FILES, HERE, main

matplotlib.use("Agg")  # grafy v testech se nezobrazují

EXPERIMENTS = sorted((HERE / "configs").glob("experiment_*.yaml"))


def overlay(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overlay.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestConfig:
    def test_base_values(self) -> None:
        # Výchozí hodnoty podle zadání (s. 9) a mbe_cv01_symb_euler_2026.m (D37, D45).
        cfg = load_config(*CONFIG_FILES)
        assert (cfg.model.tau0, cfg.model.tau_p, cfg.model.k) == (100.0, 20.0, 0.5)
        assert cfg.time.t_end == 10.0
        assert (cfg.solver.method, cfg.solver.h) == ("euler", 0.1)
        assert (cfg.reference.rtol, cfg.reference.atol) == (1e-3, 1e-6)

    def test_experiments_exist(self) -> None:
        assert len(EXPERIMENTS) >= 1

    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_experiment_loads(self, path: Path) -> None:
        load_config(*CONFIG_FILES, path)

    def test_overlay_overrides_only_given_keys(self, tmp_path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, overlay(tmp_path, "solver:\n  h: 0.25\n"))
        assert cfg.solver.h == 0.25 and cfg.solver.method == "euler"
        assert cfg.model.k == 0.5

    @pytest.mark.parametrize("text, fragment", [
        ("solver:\n  h: 0\n", "solver.h"),
        ("solver:\n  h: -0.1\n", "solver.h"),
        ("solver:\n  h: abc\n", "solver.h"),
        ("solver:\n  method: rk45\n", "solver.method"),
        ("solver:\n  step: 0.1\n", "Neznámý klíč"),
        ("model:\n  k: 0\n", "model.k"),
        ("time:\n  t_end: -1\n", "time.t_end"),
        ("reference:\n  rtol: 0\n", "rtol"),
        ("extra:\n  a: 1\n", "Neznámá sekce"),
        ("solver: [1, 2\n", "YAML"),
        ("- 1\n- 2\n", "slovník"),
    ])
    def test_invalid_overlay(self, tmp_path: Path, text: str, fragment: str) -> None:
        with pytest.raises(ValueError, match=fragment):
            load_config(*CONFIG_FILES, overlay(tmp_path, text))

    def test_no_warning_for_base(self) -> None:
        assert config_warnings(load_config(*CONFIG_FILES)) == []

    def test_heating_is_warning_not_error(self, tmp_path: Path) -> None:
        # τ(0) < τp: výpočet funguje (ohřev), jen se odchyluje od zadání (s. 9).
        cfg = load_config(*CONFIG_FILES, overlay(tmp_path, "model:\n  tau0: 10.0\n"))
        assert cfg.model.tau0 == 10.0
        messages = config_warnings(cfg)
        assert len(messages) == 1 and messages[0].startswith("Upozornění: τ(0)")
        assert "ohřev" in messages[0]

    def test_missing_key(self, tmp_path: Path) -> None:
        base = tmp_path / "base.yaml"
        base.write_text(CONFIG_FILES[0].read_text(encoding="utf-8").replace("  h: 0.1", "  # h"),
                        encoding="utf-8")
        with pytest.raises(ValueError, match="chybí klíč: h"):
            load_config(base)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Soubor neexistuje.yaml neexistuje."):
            load_config(*CONFIG_FILES, tmp_path / "neexistuje.yaml")

    def test_directory_instead_of_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="je adresář"):
            load_config(*CONFIG_FILES, tmp_path)


class TestMain:
    def test_runs(self, capsys) -> None:
        # Kód 0 i s nedokončenými úkoly (vypíší se hlášky „Úkol:“).
        assert main([]) == 0
        assert "Traceback" not in capsys.readouterr().out

    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_runs_with_experiment(self, path: Path) -> None:
        assert main([str(path)]) == 0

    def test_heating_prints_warning(self, tmp_path: Path, capsys) -> None:
        # Upozornění se vypíše jednou na začátku a fáze běží dál (kód 0, bez tracebacku).
        assert main([str(overlay(tmp_path, "model:\n  tau0: 10.0\n"))]) == 0
        out = capsys.readouterr().out
        assert out.count("Upozornění: τ(0) = 10 °C < τp = 20 °C") == 1
        assert "Traceback" not in out and "Chyba konfigurace" not in out

    def test_bad_config(self, tmp_path: Path, capsys) -> None:
        assert main([str(overlay(tmp_path, "solver:\n  h: 0\n"))]) == 1
        assert "Chyba konfigurace" in capsys.readouterr().out
