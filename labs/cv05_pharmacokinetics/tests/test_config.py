# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 5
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

from pharmacokinetics.config import config_warnings, load_config
from main import CONFIG_FILES, HERE, main

matplotlib.use("Agg")  # grafy v testech se nezobrazují

EXPERIMENTS = sorted((HERE / "configs").glob("experiment_*.yaml"))


def overlay(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "overlay.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def experiment(name: str):
    return load_config(*CONFIG_FILES, HERE / "configs" / f"experiment_{name}.yaml")


class TestConfig:
    def test_base_values(self) -> None:
        # Normované hodnoty modelu v Simulinku (D80): ke = 1, c(0) = 1, k0/Vd = 1; řešič
        # RelTol 1e-3, MaxStep 0,01; Penicilin G s výchozím odhadem k12 = 2, ke = 1.
        cfg = load_config(*CONFIG_FILES)
        assert (cfg.solver.method, cfg.solver.h, cfg.solver.split) == ("rk4", 0.01, True)
        ref = cfg.reference
        assert (ref.method, ref.rtol, ref.atol, ref.max_step, ref.split) == (
            "RK45", 1e-3, 1e-6, 0.01, True)
        b = cfg.basic
        assert (b.ke, b.c0, b.rate, b.t_end) == (1.0, 1.0, 1.0, 10.0)
        inf = cfg.infusion
        assert (inf.weight * inf.volume_per_kg, inf.ke, inf.clearance) == (1.0, 1.0, None)
        assert inf.dose / (inf.weight * inf.volume_per_kg * inf.infusion_time) == 1.0
        assert (inf.infusion_time, inf.interval) == (0.5, 8.0)
        assert not cfg.renal.enabled and not cfg.loading.enabled
        im = cfg.intramuscular
        # Simulink: c_sv(0) = 1e6/(0,35·80·1000) m.j./ml.
        assert im.dose / (1000 * im.volume) == pytest.approx(1e6 / (0.35 * 80 * 1000))
        assert (im.k12, im.ke) == (2.0, 1.0)
        # Tabulka C2 (D80): v 8 h 0,05–0,07 m.j./ml (originál 0,08–0,11).
        assert im.table_t == [0.5, 1.0, 4.0, 6.0, 8.0]
        assert im.table_low == [20.0, 18.0, 1.5, 0.2, 0.05]
        assert im.table_high == [28.0, 24.0, 3.0, 0.6, 0.07]
        assert (im.peak_time_range, im.half_life_range) == ([0.25, 0.5], [0.70, 0.85])

    def test_meronem(self) -> None:
        # Anotace modelu v Simulinku: Vd = 0,25 l/kg · 80 kg = 20 l, CL = 205 ml/min,
        # 1 g po 0,5 h á 8 h (Amplitude 2000/20 = D/(Vd·t_inf) = 100), StopTime 56.
        inf = experiment("meronem_1g").infusion
        volume = inf.weight * inf.volume_per_kg
        assert (volume, inf.clearance, inf.ke) == (20.0, 205.0, None)
        assert inf.dose / (volume * inf.infusion_time) == 100.0
        assert (inf.interval, inf.t_end) == (8.0, 56.0)
        assert experiment("meronem_2g").infusion.dose == 2000.0
        rn = experiment("meronem_1g").renal
        assert rn.enabled and rn.auc_factors == [2.4, 5.0, 10.0]
        assert (rn.dose_fractions, rn.intervals) == ([1.0, 0.5, 0.5], [12.0, 12.0, 24.0])

    def test_experiments_exist(self) -> None:
        assert len(EXPERIMENTS) >= 10

    @pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.name)
    def test_experiment_loads(self, path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, path)
        assert config_warnings(cfg) == []

    def test_overlay_overrides_only_given_keys(self, tmp_path: Path) -> None:
        cfg = load_config(*CONFIG_FILES, overlay(tmp_path, "solver:\n  h: 0.002\n"))
        assert cfg.solver.h == 0.002 and cfg.solver.method == "rk4"
        assert cfg.basic.ke == 1.0

    @pytest.mark.parametrize("text, fragment", [
        ("solver:\n  h: 0\n", "solver.h"),
        ("solver:\n  h: abc\n", "solver.h"),
        ("solver:\n  method: rk45\n", "solver.method"),
        ("solver:\n  split: 1\n", "solver.split"),
        ("solver:\n  step: 0.1\n", "Neznámý klíč"),
        ("reference:\n  rtol: 0\n", "rtol"),
        ("reference:\n  method: ode45\n", "reference.method"),
        ("reference:\n  max_step: -1\n", "max_step"),
        ("basic:\n  ke: 0\n", "basic.ke"),
        ("basic:\n  c0: -1\n", "basic.c0"),
        ("basic:\n  t_end: .nan\n", "basic.t_end"),
        ("infusion:\n  clearance: 205\n", "právě jednu"),
        ("infusion:\n  ke: null\n", "právě jednu"),
        ("infusion:\n  clearance: -5\n  ke: null\n", "infusion.clearance"),
        ("infusion:\n  dose: 0\n", "infusion.dose"),
        ("infusion:\n  infusion_time: 9\n", "infusion.infusion_time"),
        ("infusion:\n  weight: x\n", "infusion.weight"),
        ("renal:\n  auc_factors: [2]\n", "stejnou délku"),
        ("renal:\n  enabled: true\n", "aspoň jeden"),
        ("renal:\n  auc_factors: [0.5]\n  dose_fractions: [1]\n  intervals: [8]\n",
         "aspoň 1"),
        ("renal:\n  auc_factors: [2]\n  dose_fractions: [1.5]\n  intervals: [8]\n",
         "dose_fractions"),
        ("renal:\n  auc_factors: [2]\n  dose_fractions: [1]\n  intervals: [0.1]\n",
         "kratší"),
        ("loading:\n  half_life: 0\n", "loading.half_life"),
        ("loading:\n  salt_factor: 1.2\n", "salt_factor"),
        ("loading:\n  rate_times: [1.0, 12.0]\n", "rate_times"),
        ("loading:\n  rates: [0.7]\n", "rate_times"),
        ("loading:\n  target_low: 30\n", "target_low"),
        ("intramuscular:\n  k12: 0\n", "intramuscular.k12"),
        ("intramuscular:\n  table_low: [1, 2]\n", "stejnou nenulovou"),
        ("intramuscular:\n  table_low: [30, 18, 1.5, 0.2, 0.05]\n", "table_low ≤ table_high"),
        ("intramuscular:\n  table_t: [0.5, 1, 4, 6, 9]\n", "table_t"),
        ("intramuscular:\n  peak_time_range: [0.5]\n", "peak_time_range"),
        ("intramuscular:\n  half_life_range: [0.9, 0.7]\n", "half_life_range"),
        ("fit:\n  initial: [1, 2]\n", "fit.initial"),
        ("extra:\n  a: 1\n", "Neznámá sekce"),
        ("basic: [1, 2\n", "YAML"),
        ("- 1\n- 2\n", "slovník"),
    ])
    def test_invalid_overlay(self, tmp_path: Path, text: str, fragment: str) -> None:
        with pytest.raises(ValueError, match=fragment):
            load_config(*CONFIG_FILES, overlay(tmp_path, text))

    @pytest.mark.parametrize("text, fragment", [
        ("solver:\n  split: false\n  h: 0.03\n", "solver.h"),
        ("intramuscular:\n  ke: 2.0\n", "k12 = ke"),
        ("loading:\n  enabled: true\n  target_low: 0\n", "target_low"),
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
        base.write_text(text.replace("  split: true         # integrace po úsecích mezi "
                                     "hranami dávkování\n", "", 1), encoding="utf-8")
        with pytest.raises(ValueError, match="chybí klíč: split"):
            load_config(base)

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Soubor neexistuje.yaml neexistuje."):
            load_config(*CONFIG_FILES, tmp_path / "neexistuje.yaml")

    def test_directory_instead_of_file(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="je adresář"):
            load_config(*CONFIG_FILES, tmp_path)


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
    @pytest.mark.parametrize("name", ["experiment_meronem_1g.yaml"])
    def test_runs_with_experiment(self, name: str, tmp_path: Path, capsys) -> None:
        # Výpočet s experimentem nekončí výjimkou ani varováním (varování je zde chybou
        # testu). Kvůli době běhu jen jeden experiment; všechny spouští TestAxisLimits.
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
