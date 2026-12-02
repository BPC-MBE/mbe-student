# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
Soubor  : main.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Vstupní skript cvičení 2 (logistický model populace): načte konfiguraci a spustí
    fáze cvičení (symbolické řešení, rovnovážné stavy a stabilita, srovnání numerických
    metod, proměnná kapacita).

    Spuštění z adresáře cvičení:
        python main.py                                   # výchozí hodnoty (configs/base.yaml)
        python main.py configs/experiment_step_0_2.yaml  # základ přepsaný experimentem
"""

from __future__ import annotations

import sys
from pathlib import Path

from logistic.app import PHASES
from logistic.config import config_warnings, load_config

HERE = Path(__file__).resolve().parent
CONFIG_FILES = (HERE / "configs" / "base.yaml",)


def main(argv: list[str]) -> int:
    """Načte konfiguraci (základ a případné overlay soubory z argumentů) a spustí fáze."""
    extra = [Path(a) for a in argv]
    try:
        cfg = load_config(*CONFIG_FILES, *extra)
    except ValueError as exc:
        print(f"Chyba konfigurace: {exc}")
        return 1
    messages = config_warnings(cfg)
    for message in messages:
        print(message)
    if messages:
        print()
    for phase in PHASES:
        try:
            phase(cfg)
        except NotImplementedError as exc:
            print(exc)  # hláška „Úkol: …“
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
