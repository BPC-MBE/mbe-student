# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 1
Soubor  : main.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Vstupní skript cvičení 1 (ochlazování tělesa): načte konfiguraci a spustí fáze
    cvičení (symbolické řešení, diskrétní simulace, srovnání s analytickým řešením).

    Spuštění z adresáře cvičení:
        python main.py                                   # výchozí hodnoty (configs/base.yaml)
        python main.py configs/experiment_step_1h.yaml   # základ přepsaný experimentem
"""

from __future__ import annotations

import sys
from pathlib import Path

from cooling.app import PHASES
from cooling.config import config_warnings, load_config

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
