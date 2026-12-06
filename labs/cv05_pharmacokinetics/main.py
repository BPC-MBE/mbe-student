# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 5
Soubor  : main.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Vstupní skript cvičení 5 (farmakokinetické modely): načte konfiguraci a spustí fáze
    cvičení (jednokompartmentový model: nitrožilní injekce a infúze, opakovaná infúze
    a plocha pod křivkou, výpadek funkce ledvin, úvodní dávka a udržovací infúze; model
    sval → plazma po nitrosvalové injekci; rozšiřující úkol: odhad parametrů).

    Spuštění z adresáře cvičení:
        python main.py                                     # výchozí hodnoty (configs/base.yaml)
        python main.py configs/experiment_meronem_1g.yaml  # základ přepsaný experimentem

    Grafy a použitá konfigurace (config.yaml) se ukládají do output/<experiment>/, bez
    argumentu do output/base/ (ukládání vypíná plotting.save: false).
"""

from __future__ import annotations

import sys
from pathlib import Path

from pharmacokinetics.app import PHASES
from pharmacokinetics.config import config_warnings, load_config
from pharmacokinetics.output import (CONFIG_NAME, OUTPUT_DIR_NAME, prepare_run_dir,
                                     run_name, save_config)

HERE = Path(__file__).resolve().parent
CONFIG_FILES = (HERE / "configs" / "base.yaml",)
OUTPUT_ROOT = HERE / OUTPUT_DIR_NAME


def main(argv: list[str]) -> int:
    """Načte konfiguraci (základ a případné overlay soubory z argumentů), spustí fáze
    a uloží grafy a použitou konfiguraci do ``output/<experiment>/``."""
    extra = [Path(a) for a in argv]
    try:
        name = run_name(extra)
        cfg = load_config(*CONFIG_FILES, *extra)
    except ValueError as exc:
        print(f"Chyba konfigurace: {exc}")
        return 1
    messages = config_warnings(cfg)
    for message in messages:
        print(message)
    if messages:
        print()
    out_dir = OUTPUT_ROOT / name
    if cfg.plotting.save:
        out_dir = prepare_run_dir(OUTPUT_ROOT, name)
        save_config(cfg, out_dir / CONFIG_NAME)
    for phase in PHASES:
        try:
            phase(cfg, out_dir)
        except NotImplementedError as exc:
            print(exc)  # hláška „Úkol: …“
    if cfg.plotting.save:
        print(f"\nGrafy uloženy do {OUTPUT_DIR_NAME}/{name}/")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
