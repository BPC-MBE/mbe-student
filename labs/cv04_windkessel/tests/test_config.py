# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 4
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

from windkessel.config import config_warnings, load_config
from main import CONFIG_FILES, HERE, main

matplotlib.use("Agg")  # grafy v testech se nezobrazují

EXPERIMENTS = sorted((HERE / "configs").glob("experiment_*.yaml"))


def overlay(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overlay.yaml"
    path.write_text(text, encoding="utf-8")
    return path


class TestConfig:
    def test_base_values(self) -> None:
        # Výchozí hodnoty podle zadání (s. 10, 11) a modelu v Simulinku (D45, D47).
        cfg = load_config(*CONFIG_FILES)
        assert (cfg.time.t_end, cfg.solver.method, cfg.solver.h) == (10.0, "rk4", 0.001)
        ref = cfg.reference
        assert (ref.method, ref.rtol, ref.atol, ref.max_step) == ("RK45", 1e-3, 1e-6, 0.01)
        w2, w3, w4 = cfg.wk2, cfg.wk3, cfg.wk4
        assert (w2.R, w2.C, w2.q_max, w2.heart_rate, w2.P0) == (15.0, 0.001, 20.0, 72.0, 0.0)
        assert (w3.R, w3.C, w3.R1, w3.q_max, w3.heart_rate, w3.P0) == (
            17.0, 0.001, 0.75, 18.0, 72.0, 0.0)
        assert (w4.R, w4.C, w4.R1, w4.q_max, w4.heart_rate, w4.P0, w4.QL0) == (
            17.0, 0.001, 0.75, 19.0, 72.0, 0.0, 0.0)
        # L = 0,005 mmHg·s²/ml (Maksuti et al. 2016) = 0,005·1000/3600 mmHg·min²/l.
        assert w4.L == pytest.approx(0.005 * 1000 / 3600, rel=1e-15)
        assert cfg.volumes.t_end == 60.0
        vd = cfg.vasodilation
        # Amplitudu po regulaci dopočte regulated_amplitude (D74), v konfiguraci není.
        assert (vd.R, vd.heart_rate) == (12.0, 100.0)
        # Zpětný tok (rozšiřující úkol 7, D72): ilustrativní hodnoty 5 l/min a 40 ms.
        assert (cfg.backflow.q_back, cfg.backflow.duration) == (5.0, 0.04)
        # Dvoubuněčný model (D75): ilustrativní podíl poddajnosti aorty 0,6.
        assert cfg.cellular.c1_fraction == 0.6

    def test_experiments_exist(self) -> None:
        assert len(EXPERIMENTS) >= 1

    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_experiment_loads(self, path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, path)
        assert config_warnings(cfg) == []

    def test_overlay_overrides_only_given_keys(self, tmp_path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, overlay(tmp_path, "solver:\n  h: 0.002\n"))
        assert cfg.solver.h == 0.002 and cfg.solver.method == "rk4"
        assert cfg.wk2.R == 15.0

    @pytest.mark.parametrize("text, fragment", [
        ("solver:\n  h: 0\n", "solver.h"),
        ("solver:\n  h: abc\n", "solver.h"),
        ("solver:\n  method: rk45\n", "solver.method"),
        ("solver:\n  step: 0.1\n", "Neznámý klíč"),
        ("time:\n  t_end: 0\n", "time.t_end"),
        ("reference:\n  rtol: 0\n", "rtol"),
        ("reference:\n  method: ode45\n", "reference.method"),
        ("reference:\n  max_step: -1\n", "max_step"),
        ("wk2:\n  R: 0\n", "wk2.R"),
        ("wk2:\n  C: -0.001\n", "wk2.C"),
        ("wk2:\n  R: .nan\n", "wk2.R"),
        ("wk2:\n  heart_rate: 0\n", "wk2.heart_rate"),
        ("wk3:\n  q_max: -1\n", "wk3.q_max"),
        ("wk3:\n  R1: -0.1\n", "wk3.R1"),
        ("wk4:\n  L: 0\n", "wk4.L"),
        ("wk4:\n  QL0: x\n", "wk4.QL0"),
        ("volumes:\n  t_end: 0\n", "volumes.t_end"),
        ("vasodilation:\n  R: 0\n", "vasodilation.R"),
        ("vasodilation:\n  heart_rate: -5\n", "vasodilation.heart_rate"),
        ("vasodilation:\n  q_max: 25\n", "Neznámý klíč"),  # D74: amplituda se dopočte
        ("cellular:\n  c1_fraction: 0\n", "cellular.c1_fraction"),
        ("cellular:\n  c1_fraction: 1\n", "cellular.c1_fraction"),
        ("wk4:\n  R1: 17\n", "wk4.R1"),
        ("backflow:\n  q_back: -1\n", "backflow.q_back"),
        ("backflow:\n  duration: 0\n", "backflow.duration"),
        ("backflow:\n  duration: 0.42\n", "backflow.duration"),  # T/2 = 30/72 = 0,4167 s
        ("wk4:\n  heart_rate: 150\nbackflow:\n  duration: 0.2\n", "0.2 s"),
        ("extra:\n  a: 1\n", "Neznámá sekce"),
        ("wk2: [1, 2\n", "YAML"),
        ("- 1\n- 2\n", "slovník"),
    ])
    def test_invalid_overlay(self, tmp_path: Path, text: str, fragment: str) -> None:
        with pytest.raises(ValueError, match=fragment):
            load_config(*CONFIG_FILES, overlay(tmp_path, text))

    @pytest.mark.parametrize("text, fragment", [
        ("wk2:\n  q_max: 0\n", "wk2.q_max"),
        ("wk4:\n  P0: -10\n", "wk4.P0"),
        ("vasodilation:\n  R: 20\n", "vasodilation.R"),
        ("wk3:\n  R1: 0\n", "wk3.R1"),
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
        base.write_text(text.replace("  QL0: 0.0", "  # QL0"), encoding="utf-8")
        with pytest.raises(ValueError, match="chybí klíč: QL0"):
            load_config(base)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Soubor neexistuje.yaml neexistuje."):
            load_config(*CONFIG_FILES, tmp_path / "neexistuje.yaml")

    def test_directory_instead_of_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="je adresář"):
            load_config(*CONFIG_FILES, tmp_path)


@pytest.mark.usefixtures("cached_model_runs")   # zrychlení, viz conftest.py
class TestMain:
    def test_runs(self, tmp_path: Path, capsys) -> None:
        # Kód 0 i s nedokončenými úkoly (vypíší se hlášky „Úkol:“). Výstupy jdou do
        # output/base/ (v testech dočasný adresář, viz conftest.py) i s použitou konfigurací.
        assert main([]) == 0
        out = capsys.readouterr().out
        assert "Traceback" not in out
        assert "Grafy uloženy do output/base/" in out
        saved = tmp_path / "output" / "base" / "config.yaml"
        assert load_config(saved) == load_config(*CONFIG_FILES)

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize("name", ["experiment_reference_no_max_step.yaml"])
    def test_runs_with_experiment(self, name: str, tmp_path: Path, capsys) -> None:
        # Výpočet s experimentem nekončí výjimkou ani varováním (varování je zde chybou
        # testu). Kvůli době běhu jen jeden experiment; všechny spouští verify_cv04.py.
        path = HERE / "configs" / name
        assert main([str(path)]) == 0
        out = capsys.readouterr().out
        assert "Traceback" not in out
        run = tmp_path / "output" / path.stem
        assert f"Grafy uloženy do output/{path.stem}/" in out
        assert load_config(run / "config.yaml") == load_config(*CONFIG_FILES, path)

    def test_bad_config(self, tmp_path: Path, capsys) -> None:
        assert main([str(overlay(tmp_path, "solver:\n  h: 0\n"))]) == 1
        assert "Chyba konfigurace" in capsys.readouterr().out
