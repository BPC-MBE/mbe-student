# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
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

from logistic.config import config_warnings, load_config
from main import CONFIG_FILES, HERE, main

matplotlib.use("Agg")  # grafy v testech se nezobrazují

EXPERIMENTS = sorted((HERE / "configs").glob("experiment_*.yaml"))


def overlay(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overlay.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestConfig:
    def test_base_values(self) -> None:
        # Výchozí hodnoty podle zadání (s. 18) a mbe_cv02_logisticky_2026.m (D37, D45).
        cfg = load_config(*CONFIG_FILES)
        assert (cfg.model.P0, cfg.model.r, cfg.model.K) == (0.1, 1.0, 1.0)
        c = cfg.capacity
        assert (c.amplitude, c.frequency, c.bias) == (0.5, 0.5, 1.0)
        assert cfg.time.t_end == 10.0
        assert (cfg.solver.methods, cfg.solver.h) == (["euler", "rk2", "rk4"], 0.1)
        assert (cfg.reference.rtol, cfg.reference.atol, cfg.reference.max_step) == (1e-3, 1e-6, 0)

    def test_experiments_exist(self) -> None:
        assert len(EXPERIMENTS) >= 1

    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_experiment_loads(self, path: Path) -> None:
        load_config(*CONFIG_FILES, path)

    def test_overlay_overrides_only_given_keys(self, tmp_path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, overlay(tmp_path, "solver:\n  h: 0.25\n"))
        assert cfg.solver.h == 0.25 and cfg.solver.methods == ["euler", "rk2", "rk4"]
        assert cfg.model.r == 1.0

    @pytest.mark.parametrize("text, fragment", [
        ("solver:\n  h: 0\n", "solver.h"),
        ("solver:\n  h: -0.1\n", "solver.h"),
        ("solver:\n  h: abc\n", "solver.h"),
        ("solver:\n  methods: [rk45]\n", "solver.methods"),
        ("solver:\n  methods: []\n", "solver.methods"),
        ("solver:\n  methods: [euler, euler]\n", "vícekrát"),
        ("solver:\n  methods: euler\n", "seznam textů"),
        ("solver:\n  step: 0.1\n", "Neznámý klíč"),
        ("model:\n  P0: 0\n", "model.P0"),
        ("model:\n  P0: -0.1\n", "model.P0"),
        ("model:\n  K: 0\n", "model.K"),
        ("model:\n  r: .nan\n", "model.r"),
        ("capacity:\n  amplitude: 1.0\n", "K\\(t\\)"),
        ("capacity:\n  bias: 0.4\n", "K\\(t\\)"),
        ("time:\n  t_end: -1\n", "time.t_end"),
        ("reference:\n  rtol: 0\n", "rtol"),
        ("reference:\n  max_step: -1\n", "max_step"),
        ("extra:\n  a: 1\n", "Neznámá sekce"),
        ("solver: [1, 2\n", "YAML"),
        ("- 1\n- 2\n", "slovník"),
    ])
    def test_invalid_overlay(self, tmp_path: Path, text: str, fragment: str) -> None:
        with pytest.raises(ValueError, match=fragment):
            load_config(*CONFIG_FILES, overlay(tmp_path, text))

    @pytest.mark.parametrize("text", ["model:\n  r: -1.0\n", "model:\n  r: 0.0\n",
                                      "model:\n  P0: 1.6\n", "model:\n  K: 5.0\n"])
    def test_variants_of_assignment_are_valid(self, tmp_path: Path, text: str) -> None:
        # Varianty, které zkoumá zadání a model v Simulinku: bez chyby i bez upozornění.
        assert config_warnings(load_config(*CONFIG_FILES, overlay(tmp_path, text))) == []

    def test_no_warning_for_base(self) -> None:
        assert config_warnings(load_config(*CONFIG_FILES)) == []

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

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_runs_with_experiment(self, path: Path, capsys) -> None:
        # Ani nestabilní výpočet s velkým krokem (experiment_step_2_5) nekončí výjimkou
        # ani varováním numpy o přetečení (varování je zde chybou testu).
        assert main([str(path)]) == 0
        assert "Traceback" not in capsys.readouterr().out

    def test_bad_config(self, tmp_path: Path, capsys) -> None:
        assert main([str(overlay(tmp_path, "solver:\n  h: 0\n"))]) == 1
        assert "Chyba konfigurace" in capsys.readouterr().out
