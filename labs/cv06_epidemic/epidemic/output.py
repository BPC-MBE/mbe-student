"""Výstupy běhu (D77): grafy a použitá konfigurace v ``output/<experiment>/``.

Každý běh ukládá do podadresáře pojmenovaného podle experimentu: bez argumentu
``output/base/``, s overlay souborem ``configs/experiment_xyz.yaml`` adresář
``output/experiment_xyz/`` (název souboru bez přípony, i mimo ``configs/``). Grafy
a soubor ``config.yaml`` se při každém běhu počítají znovu a přepisují.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import yaml

from .config import AppConfig

OUTPUT_DIR_NAME = "output"
BASE_RUN = "base"
CONFIG_NAME = "config.yaml"
# Název podadresáře z názvu overlay souboru: písmena bez diakritiky, číslice, _ - .;
# nesmí začínat tečkou (vyloučí „.“, „..“ a skryté adresáře), takže nevede mimo output/.
NAME_RE = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*")


def run_name(overlays: Sequence[Path]) -> str:
    """Název běhu: ``base`` bez overlay souborů, jinak jejich názvy bez přípony
    spojené znakem ``+``.

    Vyvolá ``ValueError``, není-li název souboru bez přípony tvaru ``NAME_RE``.
    """
    stems = [Path(p).stem for p in overlays]
    for stem in stems:
        if not NAME_RE.fullmatch(stem):
            raise ValueError(f"Název konfigurace {stem!r} nelze použít jako název adresáře "
                             f"výstupů v {OUTPUT_DIR_NAME}/: použijte jen písmena bez "
                             "diakritiky, číslice a znaky _ - . (ne na začátku tečku).")
    return "+".join(stems) or BASE_RUN


def prepare_run_dir(root: Path, name: str) -> Path:
    """Vytvoří adresář běhu ``root/name`` a smaže v něm grafy a konfiguraci z dřívějšího
    běhu, aby v něm nezůstal graf, který tento běh nevytvoří."""
    out_dir = Path(root) / name
    if out_dir.resolve().parent != Path(root).resolve():
        raise ValueError(f"Adresář běhu {name!r} by ležel mimo {OUTPUT_DIR_NAME}/.")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("*.png"), out_dir / CONFIG_NAME]:
        old.unlink(missing_ok=True)
    return out_dir


def save_config(cfg: AppConfig, path: Path) -> None:
    """Uloží sloučenou konfiguraci, se kterou běh proběhl, jako YAML (lze ji znovu načíst
    funkcí ``load_config``)."""
    text = yaml.safe_dump(asdict(cfg), allow_unicode=True, sort_keys=False)
    Path(path).write_text("# Konfigurace použitá při běhu (základ sloučený s overlay "
                          "soubory).\n" + text, encoding="utf-8")
