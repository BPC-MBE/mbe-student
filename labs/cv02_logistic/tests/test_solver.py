# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 2
Soubor  : tests/test_solver.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy načtení vlastního integrátoru (logistic/solver.py): nefunkční integrators.py
    se ohlásí českou hláškou „Úkol:“ bez cesty k souboru a bez výpisu výjimky.
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from logistic.solver import load_integrator


def use_module_from(tmp_path: Path, source: str, monkeypatch) -> None:
    """Podstrčí místo integrators.py soubor se zadaným obsahem."""
    (tmp_path / "integrators.py").write_text(source, encoding="utf-8")
    # setitem zaznamená původní stav (i nepřítomnost modulu), po testu se obnoví.
    monkeypatch.setitem(sys.modules, "integrators", None)
    monkeypatch.delitem(sys.modules, "integrators")
    monkeypatch.syspath_prepend(str(tmp_path))


class TestLoadIntegrator:
    def test_syntax_error(self, tmp_path: Path, monkeypatch) -> None:
        use_module_from(tmp_path, "import numpy\n\ndef euler_step(f, t, y, h:\n    pass\n",
                        monkeypatch)
        with pytest.raises(NotImplementedError) as info:
            load_integrator("euler")
        msg = str(info.value)
        assert msg.startswith("Úkol: Soubor integrators.py nelze načíst (syntaktická chyba")
        assert "řádku 3" in msg and msg.endswith("(integrators.py).")
        assert str(tmp_path) not in msg and "SyntaxError(" not in msg

    def test_error_during_import(self, tmp_path: Path, monkeypatch) -> None:
        use_module_from(tmp_path, "x = 1\ny = undefined_name\n", monkeypatch)
        with pytest.raises(NotImplementedError) as info:
            load_integrator("euler")
        msg = str(info.value)
        assert "chyba NameError na řádku 2" in msg
        assert str(tmp_path) not in msg

    def test_missing_class(self, tmp_path: Path, monkeypatch) -> None:
        use_module_from(tmp_path, "def euler_step(f, t, y, h):\n    return y\n", monkeypatch)
        with pytest.raises(NotImplementedError, match="chyba AttributeError"):
            load_integrator("euler")

    def test_working_module(self, tmp_path: Path, monkeypatch) -> None:
        # Náhradní modul: test nezávisí na stavu studentova integrators.py.
        use_module_from(tmp_path, "class FixedStepIntegrator:\n"
                        "    def __init__(self, method):\n        self.method = method\n",
                        monkeypatch)
        assert load_integrator("euler").method == "euler"
