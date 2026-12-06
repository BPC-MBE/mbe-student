# -*- coding: utf-8 -*-
"""
Projekt : BPC-MBE – Modely v biologii a epidemiologii, cvičení 5
Soubor  : tests/test_app.py
Autoři  : tým předmětu BPC-MBE, ÚBMI FEKT VUT v Brně

Popis:
    Testy fází cvičení (pharmacokinetics/app.py): vypsané hodnoty opakované infúze,
    výpadku ledvin, úvodní dávky teofylinu, nitrosvalové injekce a odhadu parametrů
    porovnané s analytickou referencí (tests/data/reference_cv05.npz); nedokončený úkol
    nebo integrátor se ohlásí jednou hláškou „Úkol:“ a fáze pokračuje tím, co jde spočítat.
    Testy vypsaných hodnot volají skutečné funkce úkolů a jsou označené jako studentský
    úkol (xfail, dokud potřebné úkoly nejsou doplněné). Testy chování fází (hlášky,
    vynechané grafy) používají náhradní funkce bez vztahu k úkolům (nulové průběhy,
    konstanty), testy proto nezávisí na stavu úkolů. Vlastní integrátor nahrazuje
    DummyIntegrator. Grafy se nekreslí (testuje je tests/test_plotting.py).
    Spuštění: python -m pytest z adresáře cvičení.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from conftest import DummyIntegrator
from pharmacokinetics import app, model
from pharmacokinetics.config import ReferenceConfig, load_config
from main import CONFIG_FILES, HERE

student_task = pytest.mark.xfail(raises=NotImplementedError, strict=False,
                                 reason="Studentský úkol zatím není doplněn.")

STUDENT_FUNCTIONS = ("one_compartment_rhs", "bolus_concentration", "infusion_concentration",
                     "elimination_constant", "half_life", "dosing_rate", "auc_intervals",
                     "im_rhs", "bateman_concentration", "peak_time", "fit_parameters")

# Ukázková volání úkolů: nedoplněný úkol vyvolá NotImplementedError (viz require_tasks).
SAMPLE_CALLS = {
    "one_compartment_rhs": (0.0, np.array([1.0]), 1.0, 1.0),
    "bolus_concentration": (1.0, 1.0, 1.0),
    "infusion_concentration": (1.0, 1.0, 1.0),
    "elimination_constant": (205.0, 20.0),
    "half_life": (1.0,),
    "dosing_rate": (0.0, 1.0, 0.5, 8.0),
    "auc_intervals": (np.linspace(0.0, 2.0, 3), np.ones(3), 1.0),
    "im_rhs": (0.0, np.array([1.0, 0.0]), 2.0, 1.0),
    "bateman_concentration": (1.0, 1.0, 2.0, 1.0),
    "peak_time": (2.0, 1.0),
    "fit_parameters": (np.array([0.5, 1.0, 4.0, 6.0, 8.0]),
                       np.array([24.0, 21.0, 2.25, 0.4, 0.06]), (30.0, 2.0, 0.5)),
}


def experiment(name: str | None):
    extra = () if name is None else (HERE / "configs" / f"experiment_{name}.yaml",)
    return load_config(*CONFIG_FILES, *extra)


def require_tasks(*names: str) -> None:
    """Zavolá úkoly ``names`` s ukázkovými argumenty. Nedoplněný úkol vyvolá
    NotImplementedError a test označený ``student_task`` skončí xfail (studentská verze),
    nikoli selháním kontroly výpisu."""
    for name in names:
        getattr(model, name)(*SAMPLE_CALLS[name])


@pytest.fixture
def solved(monkeypatch):
    """Fáze se skutečnými funkcemi úkolů; vlastní integrátor nahradí DummyIntegrator.
    Vrátí ``require_tasks``."""
    monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())
    return require_tasks


def _zeros(x, *args):
    """Náhradní průběh: nuly tvaru prvního argumentu (času nebo stavu)."""
    return np.zeros_like(np.asarray(x, dtype=float))


@pytest.fixture
def stand_ins(monkeypatch):
    """Nahradí úkoly v app.py funkcemi bez vztahu k úkolům (nulové průběhy, konstanty)
    a vlastní integrátor DummyIntegrator; testy chování fází tak nezávisí na úkolech."""
    replacements = {
        "one_compartment_rhs": lambda t, y, *args: _zeros(y),
        "bolus_concentration": _zeros, "infusion_concentration": _zeros,
        "elimination_constant": lambda clearance, volume: 1.0,
        "half_life": lambda ke: 1.0,
        "dosing_rate": _zeros,
        "auc_intervals": lambda t, c, interval: np.zeros(1),
        "im_rhs": lambda t, y, *args: _zeros(y),
        "bateman_concentration": _zeros,
        "peak_time": lambda k12, ke: 1.0,
        "fit_parameters": lambda t, c, initial: tuple(float(v) for v in initial),
    }
    for name, func in replacements.items():
        monkeypatch.setattr(app, name, func)
    monkeypatch.setattr(app, "load_integrator", lambda method: DummyIntegrator())


def not_done(message: str):
    """Vrátí funkci, která ohlásí nedoplněný úkol."""
    def raise_task(*args, **kw):
        raise NotImplementedError(message)
    return raise_task


@pytest.fixture
def panels(monkeypatch):
    """Místo kreslení zaznamená panely grafů: {název souboru: [Panel, …]}."""
    saved: dict[str, list] = {}
    monkeypatch.setattr(app, "plot_panels",
                        lambda plot_cfg, out_dir, name, title, items: saved.update(
                            {name: items}))
    return saved


def numbers_after(text: str, label: str) -> list[float]:
    """Čísla na řádcích výpisu, které obsahují ``label``."""
    return [float(v) for line in text.splitlines() if label in line
            for v in re.findall(r"-?\d+\.\d+", line)]


def value_of(text: str, pattern: str) -> float:
    """Číslo z první skupiny regulárního výrazu ``pattern`` ve výpisu."""
    match = re.search(pattern, text)
    assert match, f"ve výpisu chybí {pattern!r}"
    return float(match[1])


def deviations(text: str) -> list[float]:
    """Největší odchylky simulací od přesného řešení z výpisu (poslední číslo řádku)."""
    return [float(m) for m in re.findall(r"největší odchylka .* (\S+) \S+$", text, re.M)]


# Poločas eliminace ve výpisech: tolerance 1e-3 připouští ln 2 ≐ 0,693 (jako test_model.py).
HALF_LIFE_REL = 1e-3
# Odhad parametrů: relativně 1e-4 připouští výchozí tolerance least_squares (test_model.py),
# absolutně 6e-5 zaokrouhlení výpisu na 4 desetinná místa.
FIT = {"rel": 1e-4, "abs": 6e-5}


class TestHelpers:
    @pytest.mark.parametrize("rtol, max_step, accurate", [
        (1e-3, 0.01, True), (1e-6, 0.01, True), (1e-2, 0.01, False), (1e-3, 0.0, False)])
    def test_accurate_reference(self, rtol, max_step, accurate) -> None:
        ref = ReferenceConfig("RK45", rtol, 1e-6, max_step, True)
        assert app.accurate_reference(ref) is accurate

    def test_describe_reference(self) -> None:
        assert app.describe_reference(ReferenceConfig("RK45", 1e-3, 1e-6, 0.01, True)) == (
            "RK45, rtol = 0.001, atol = 1e-06, max_step = 0.01 h")
        assert app.describe_reference(ReferenceConfig("LSODA", 1e-3, 1e-6, 0.0, False)) == (
            "LSODA, rtol = 0.001, atol = 1e-06, bez max_step, bez dělení na úseky")

    def test_attempt_prints_once(self, capsys) -> None:
        printed: set[str] = set()
        assert app.attempt(not_done("Úkol: Doplňte funkci."), printed) is None
        assert app.attempt(not_done("Úkol: Doplňte funkci."), printed) is None
        assert app.attempt(lambda: 5, printed) == 5
        assert capsys.readouterr().out == "Úkol: Doplňte funkci.\n"

    def test_first_crossing(self) -> None:
        # Rostoucí průběh √t (bez vztahu k úkolům): hodnoty 1,5 dosáhne v čase 2,25
        # (mezi body mřížky, zpřesněno brentq); hodnotu na začátku mřížky vrátí v t[0];
        # nedosažitelnou hodnotu ohlásí None.
        t = np.linspace(0.0, 4.0, 9)
        assert app.first_crossing(np.sqrt, t, np.sqrt(t), 1.5) == pytest.approx(2.25,
                                                                                 abs=1e-10)
        assert app.first_crossing(np.sqrt, t, np.sqrt(t), 0.0) == 0.0
        assert app.first_crossing(np.sqrt, t, np.sqrt(t), 3.0) is None

    def test_last_interval(self) -> None:
        # Kosinus s periodou 8 h a lineárním trendem do 24 h: poslední celý interval je
        # 16–24 h (ne 24–32 h), maximum 1 + 0,24 v čase 24 h, minimum blízko 20 h (−0,8).
        t = np.linspace(0.0, 24.0, 2401)
        c = np.cos(2 * np.pi * t / 8.0) + t / 100
        hi, lo = app.last_interval(t, c, 8.0)
        assert hi == pytest.approx(1.24, abs=1e-9)
        assert lo == pytest.approx(float(np.min(c[t >= 16.0])), abs=1e-12)
        assert lo == pytest.approx(-0.8, abs=1e-3)

    @pytest.mark.parametrize("value, low, high, expected", [
        (5.0, 4.0, 6.0, "OK"), (4.0, 4.0, 6.0, "OK"), (6.5, 4.0, 6.0, "MIMO"),
        (3.0, 4.0, 6.0, "MIMO"), (11.0, 10.0, 10.0, "odchylka +10.0 %"),
        (9.5, 10.0, 10.0, "odchylka -5.0 %")])
    def test_range_status(self, value, low, high, expected) -> None:
        assert app.range_status(value, low, high) == expected

    def test_report_table(self, capsys) -> None:
        outside = app.report_table(np.array([1.0, 2.0]), np.array([5.0, 9.0]), [4.0, 1.0],
                                   [6.0, 2.0], "mg/l")
        out = capsys.readouterr().out
        assert outside == 1
        assert "t =    1 h: c =    5.0000 mg/l  (tabulka 4–6)  OK" in out
        assert "(tabulka 1–2)  MIMO" in out

    def test_report_window(self, capsys) -> None:
        # Rozmezí je ze zadání, jednotlivá hodnota (např. ze SPC) je srovnávací hodnota.
        app.report_window("t_max", 0.5, [0.25, 0.5], "h")
        app.report_window("t½", 2.2, [2.0, 2.0], "h")
        app.report_window("t½", 2.2, [], "h")
        assert capsys.readouterr().out.splitlines() == [
            "t_max = 0.5000 h  (zadání 0.25–0.5 h)  OK",
            "t½ = 2.2000 h  (srovnávací hodnota 2 h)  odchylka +10.0 %", "t½ = 2.2000 h"]

    @student_task
    def test_dosing(self, solved) -> None:
        # Meronem 1 g: Vd = 20 l, ke = 205·0,06/20 = 0,615 h^-1, u = 1000/(20·0,5) = 100.
        solved("elimination_constant", "dosing_rate")
        dosing = app.infusion_dosing(experiment("meronem_1g"))
        assert (dosing.volume, dosing.ke, dosing.rate) == pytest.approx((20.0, 0.615, 100.0))
        edges, rates = dosing.schedule(16.0)
        assert edges.tolist() == [0.0, 0.5, 8.0, 8.5, 16.0]
        assert rates.tolist() == [100.0, 0.0, 100.0, 0.0]
        u = dosing.rate_function()
        assert [u(0.0), u(0.49), u(0.5), u(8.2)] == [100.0, 100.0, 0.0, 100.0]


class TestPhaseBasic:
    @student_task
    def test_values(self, tmp_path, solved, panels, capsys) -> None:
        solved("one_compartment_rhs", "bolus_concentration", "infusion_concentration",
               "half_life")
        app.phase_basic(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert "c(1 h) = 0.367879 mg/l" in out and "c(1 h) = 0.632121 mg/l" in out
        assert value_of(out, r"t½ = (\S+) h") == pytest.approx(0.693147, rel=HALF_LIFE_REL)
        assert "AUC po nitrožilní injekci (0 až ∞) = c(0)/ke = 1.0000 mg·h/l" in out
        # 95 % ustálené hodnoty z analytického řešení infúze: 2,995732 h (verify_cv05.py);
        # výpis na 4 desetinná místa.
        assert "ustálená koncentrace u/ke = 1.0000 mg/l" in out
        assert value_of(out, r"95 % ustálené hodnoty v čase (\S+) h") == pytest.approx(
            2.995732, abs=6e-5)
        devs = deviations(out)
        assert len(devs) == 4 and max(devs) < 1e-8
        (bolus, infusion), = panels.values()
        assert [c.kind for c in bolus.curves] == ["numerical", "reference", "analytical"]
        assert infusion.title == "Infúze"

    def test_steady_fraction_needs_analytic(self, tmp_path, stand_ins, panels, monkeypatch,
                                            capsys) -> None:
        # Čas 95 % ustálené hodnoty se počítá jen z doplněného analytického řešení infúze
        # (úkol 2); bez něj se nevypíše (otázka README). Nulový průběh hodnoty nedosáhne.
        app.phase_basic(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert "analytické řešení 95 % ustálené hodnoty do 10 h nedosáhne" in out
        monkeypatch.setattr(app, "infusion_concentration", not_done("Úkol: infúze"))
        app.phase_basic(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: infúze") == 1 and "95 %" not in out
        assert "ustálená koncentrace u/ke = 1.0000 mg/l" in out

    def test_missing_integrator_is_reported_once(self, tmp_path, stand_ins, panels,
                                                 monkeypatch, capsys) -> None:
        # Vlastní integrátor „není doplněný“: hláška jednou, solve_ivp se vykreslí.
        class Missing:
            def solve(self, *args):
                raise NotImplementedError("Úkol: Doplňte krok RK4 (integrators.py).")

        monkeypatch.setattr(app, "load_integrator", lambda method: Missing())
        app.phase_basic(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte krok RK4") == 1
        assert out.count("solve_ivp (RK45, rtol = 0.001, atol = 1e-06, max_step = 0.01 h)") == 2
        assert "Rungeova-Kuttova metoda 4. řádu, h" not in out
        bolus, _ = panels["cv05_bolus_infuze"]
        assert [c.kind for c in bolus.curves] == ["reference", "analytical"]


class TestPhaseInfusion:
    @student_task
    def test_meronem(self, tmp_path, solved, panels, reference, capsys) -> None:
        solved("one_compartment_rhs", "elimination_constant", "half_life", "dosing_rate",
               "auc_intervals")
        app.phase_infusion(experiment("meronem_1g"), tmp_path)
        out = capsys.readouterr().out
        assert "Vd = 0.25 l/kg · 80 kg = 20 l; CL = 205 ml/min, ke = CL/Vd = 0.615 h^-1" in out
        assert "(CL = ke·Vd = 12.3 l/h)" in out
        # t½ = ln 2/0,615 = 1,1270686 h (verify_cv05.py).
        assert value_of(out, r"t½ = (\S+) h") == pytest.approx(1.1270686, rel=HALF_LIFE_REL)
        assert "u = D/(Vd·t_inf) = 100 mg/(l·h)" in out and "u/ke = 162.602 mg/l" in out
        top, bottom = reference["ss_meronem"]
        assert (f"c_max,ss = {top:.4f} mg/l, c_min,ss = {bottom:.4f} mg/l, kumulační "
                "faktor R = 1.00735") in out
        assert "po 1. dávce c_max = 43.0434 mg/l (t = 0.5 h), před 2. dávkou 0.4273" in out
        exact = [float(v) for v in re.findall(r"\(přesně (\d+\.\d+)\)", out)]
        assert exact[:7] == pytest.approx(reference["auc_meronem"], abs=6e-5)
        # Lichoběžníky s krokem 0,01 h: chyba pod 1e-3 mg·h/l v každém intervalu.
        rows = [line for line in out.splitlines() if "(přesně" in line and "–" in line][:7]
        trap = [float(line.split()[2]) for line in rows]
        assert trap == pytest.approx(reference["auc_meronem"], abs=1e-3)
        total = float(re.search(r"celkem 0–56 h: (\d+\.\d+) \(přesně (\d+\.\d+)\)", out)[2])
        assert total == pytest.approx(float(np.sum(reference["auc_meronem"])), abs=6e-5)
        assert "= D/(Vd·ke) = 81.3008" in out
        devs = deviations(out)
        assert len(devs) == 2 and max(devs) < 1e-8
        conc, rate = panels["cv05_opakovana_infuze"]
        assert len(conc.exact) == 2 and rate.curves[0].kind == "step"

    def test_title_decimal_comma(self, tmp_path, stand_ins, panels) -> None:
        # Popisky grafů mají desetinnou čárku (normovaná dávka 0,5 mg).
        app.phase_infusion(experiment(None), tmp_path)
        conc, _ = panels["cv05_opakovana_infuze"]
        assert conc.title == "Koncentrace v plazmě, 0,5 mg á 8 h"

    def test_dosing_not_done(self, tmp_path, stand_ins, panels, monkeypatch, capsys) -> None:
        # Nedoplněný úkol 4: přesné hodnoty se vypíší, simulace a graf se vynechají.
        monkeypatch.setattr(app, "dosing_rate",
                            not_done("Úkol: Doplňte přívod při opakované infúzi."))
        app.phase_infusion(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte přívod") == 1 and "c_max,ss" in out
        assert panels == {}

    def test_auc_not_done(self, tmp_path, stand_ins, panels, monkeypatch, capsys) -> None:
        # Nedoplněný úkol 5: tabulka AUC jen s přesnými hodnotami, graf se nakreslí.
        monkeypatch.setattr(app, "auc_intervals", not_done("Úkol: Doplňte AUC po intervalech."))
        app.phase_infusion(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte AUC") == 1
        assert "celkem 0–24 h: – (přesně 1.4998)" in out
        assert "cv05_opakovana_infuze" in panels


class TestPhaseRenal:
    def test_skipped(self, tmp_path, stand_ins, panels, capsys) -> None:
        app.phase_renal(experiment(None), tmp_path)
        assert "přeskočeno (renal.enabled: false" in capsys.readouterr().out
        assert panels == {}

    @student_task
    def test_meronem(self, tmp_path, solved, panels, reference, capsys) -> None:
        solved("one_compartment_rhs", "elimination_constant", "half_life", "dosing_rate")
        app.phase_renal(experiment("meronem_1g"), tmp_path)
        out = capsys.readouterr().out
        normal = numbers_after(out, "normální funkce")
        assert normal[:3] == pytest.approx([1.127, 43.360, 0.430], abs=1e-3)
        for row, factor in zip(reference["renal_ss"], ("2.4", "5", "10")):
            same = numbers_after(out, f"CL/{factor}  ")
            adjusted = numbers_after(out, f"CL/{factor} s úpravou")
            assert same[-4:-2] == pytest.approx(row[:2], abs=1e-3)
            assert adjusted[-4:-2] == pytest.approx(row[2:], abs=1e-3)
            assert same[-1] == pytest.approx(float(factor), abs=5e-3)
        assert [numbers_after(out, f"CL/{f} s úpravou")[-1] for f in ("2.4", "5", "10")] == (
            [1.60, 1.67, 1.67])
        no_adjust, adjust = panels["cv05_vypadek_ledvin"]
        assert [c.label for c in no_adjust.curves][1] == "CL/2,4, 1000 mg á 8 h"
        assert [c.label for c in adjust.curves][3] == "CL/10, 500 mg á 24 h"


class TestPhaseLoading:
    def test_skipped(self, tmp_path, stand_ins, panels, capsys) -> None:
        app.phase_loading(experiment(None), tmp_path)
        assert "přeskočeno (loading.enabled: false" in capsys.readouterr().out

    @student_task
    @pytest.mark.parametrize("name, row, inside", [("theophylline", 0, "100.0 %"),
                                                   ("theophylline_smoker", 1, "44.3 %")])
    def test_theophylline(self, tmp_path, solved, panels, reference, capsys, name, row,
                          inside) -> None:
        solved("one_compartment_rhs")
        app.phase_loading(experiment(name), tmp_path)
        out = capsys.readouterr().out
        assert "c(0) = S·D/Vd = 11.4267 mg/l" in out
        assert numbers_after(out, "Přesné řešení: c(") == pytest.approx(
            reference["c_theophylline"][row], abs=6e-4)
        assert f"v něm leží {inside} času 0–72 h" in out
        # Maximum leží na hraně snížení infúze ve 12 h (mimo rovnoměrnou mřížku po 0,09 h),
        # minimum na konci simulace (72 h).
        c_rows = reference["c_theophylline"][row]
        assert f"rozsah {c_rows[-1]:.3f}–{c_rows[1]:.3f} mg/l" in out
        devs = deviations(out)
        assert len(devs) == 2 and max(devs) < 1e-6
        (panel,) = panels["cv05_uvodni_davka"]
        assert [c.kind for c in panel.curves].count("limit") == 2


class TestPhaseIntramuscular:
    @student_task
    def test_simulink_values(self, tmp_path, solved, panels, reference, capsys) -> None:
        solved("im_rhs", "bateman_concentration", "peak_time", "half_life")
        app.phase_intramuscular(experiment("penicillin_simulink"), tmp_path)
        out = capsys.readouterr().out
        assert "c_sv(0) = D/V = 35.7143 m.j./ml" in out
        assert [float(v) for v in re.findall(r": c = +(\S+) ", out)] == pytest.approx(
            reference["c_penicillin_simulink"], abs=6e-5)
        t_max, c_max = reference["peak_penicillin_simulink"]
        assert f"t_max = {t_max * 60:.2f} min" in out
        assert f"c_max = {c_max:.4f} m.j./ml" in out
        # t½ = ln 2/0,76 = 0,9120 h (verify_cv05.py).
        assert value_of(out, r"ln 2/ke = (\S+) h") == pytest.approx(0.912036,
                                                                     rel=HALF_LIFE_REL)
        devs = deviations(out)
        assert len(devs) == 2 and max(devs) < 1e-6
        plasma, detail, muscle = panels["cv05_intramuskularni"]
        assert detail.t_from == 3.0 and detail.curves is plasma.curves
        assert detail.log_y and not plasma.log_y and not muscle.log_y

    @student_task
    def test_base_outside_table(self, tmp_path, solved, panels, capsys) -> None:
        # Výchozí odhad k12 = 2, ke = 1 h^-1 tabulce nevyhovuje (úkol 6 ji má splnit).
        solved("im_rhs", "bateman_concentration", "peak_time", "half_life")
        app.phase_intramuscular(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert "mimo rozmezí tabulky: 5 z 5" in out
        assert "t_max = 41.59 min" in out
        assert value_of(out, r"ln 2/ke = (\S+) h  \(zadání 0\.7–0\.85 h\)  MIMO") == (
            pytest.approx(0.693147, rel=HALF_LIFE_REL))

    @student_task
    def test_cefazolin(self, tmp_path, solved, panels, capsys) -> None:
        # Tabulka SPC má jednotlivé hodnoty: místo OK/MIMO relativní odchylka; čas maxima
        # a poločas se porovnají se srovnávací hodnotou SPC (ne se zadáním).
        solved("im_rhs", "bateman_concentration", "peak_time", "half_life")
        app.phase_intramuscular(experiment("cefazolin_im"), tmp_path)
        out = capsys.readouterr().out
        assert out.count("odchylka +") + out.count("odchylka -") >= 6
        assert "mimo rozmezí tabulky" not in out and "(zadání" not in out
        assert "(srovnávací hodnota 1 h)" in out and "(srovnávací hodnota 2 h)" in out

    def test_bateman_not_done(self, tmp_path, stand_ins, panels, monkeypatch,
                              capsys) -> None:
        # Bez Batemanovy rovnice se tabulka porovná se simulací.
        monkeypatch.setattr(app, "bateman_concentration",
                            not_done("Úkol: Doplňte Batemanovu rovnici."))
        app.phase_intramuscular(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert out.count("Úkol: Doplňte Batemanovu rovnici.") == 1
        assert "v časech tabulky (simulace)" in out
        plasma, _, _ = panels["cv05_intramuskularni"]
        assert "analytical" not in [c.kind for c in plasma.curves]


class TestPhaseFit:
    @student_task
    def test_penicillin(self, tmp_path, solved, panels, reference, capsys) -> None:
        solved("fit_parameters", "bateman_concentration", "half_life", "peak_time")
        app.phase_fit(experiment(None), tmp_path)
        out = capsys.readouterr().out
        assert "Data: středy rozmezí tabulky;" in out
        c0, k12, ke = reference["fit_penicillin"]
        found = [value_of(out, rf"Výsledek: .*?{name} = (\S+) ") for name in ("c0", "k12", "ke")]
        assert found == pytest.approx([c0, k12, ke], **FIT)
        volume, flip = 1e6 / (1000 * c0), 1e6 / (1000 * c0 * k12 / ke)
        branch = numbers_after(out, "nalezená větev")       # k12, ke, t½, V, V/kg, CL
        assert branch[3:6] == pytest.approx([volume, volume / 80, ke * volume], **FIT)
        swapped = numbers_after(out, "záměna k12 ↔ ke")
        assert swapped[:2] == pytest.approx([ke, k12], **FIT)
        assert swapped[3] == pytest.approx(flip, **FIT)
        assert value_of(out, r"AUC = D/CL = (\S+) ") == pytest.approx(c0 / ke, **FIT)
        assert value_of(out, r"čas maxima (\S+) min") == pytest.approx(43.31, abs=0.01)
        assert out.count("OK") == 5

    @student_task
    def test_cefazolin(self, tmp_path, solved, panels, reference, capsys) -> None:
        # Hodnoty SPC (ne rozmezí): data jsou hodnoty tabulky, ne středy rozmezí.
        solved("fit_parameters", "bateman_concentration", "half_life", "peak_time")
        app.phase_fit(experiment("cefazolin_im"), tmp_path)
        out = capsys.readouterr().out
        assert "Data: hodnoty tabulky;" in out
        found = [value_of(out, rf"Výsledek: .*?{name} = (\S+) ") for name in ("c0", "k12", "ke")]
        assert found == pytest.approx(list(reference["fit_cefazolin"]), **FIT)


class TestStudentState:
    @pytest.mark.parametrize("name", [None, "meronem_1g", "theophylline", "cefazolin_im"])
    def test_only_task_messages(self, tmp_path, panels, monkeypatch, capsys, name) -> None:
        # Stav studentské verze: všechny úkoly i integrátor vyhodí NotImplementedError.
        # Fáze skončí nanejvýš touto výjimkou (main.py ji vypíše), nikdy jinou.
        def make(func_name):
            def not_done(*args, **kw):
                raise NotImplementedError(f"Úkol: {func_name}")
            return not_done
        for func_name in STUDENT_FUNCTIONS:
            monkeypatch.setattr(app, func_name, make(func_name))

        class Missing:
            def solve(self, *args):
                raise NotImplementedError("Úkol: integrátor")
        monkeypatch.setattr(app, "load_integrator", lambda method: Missing())
        cfg = experiment(name)
        for phase in app.PHASES:
            try:
                phase(cfg, tmp_path)
            except NotImplementedError as exc:
                assert str(exc).startswith("Úkol: ")
        out = capsys.readouterr().out
        assert "Traceback" not in out and "nan" not in out
