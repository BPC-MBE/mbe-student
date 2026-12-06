# Cvičení 1: Ochlazování tělesa

Cvičení se zabývá modelem ochlazování tělesa v prostředí o nižší teplotě (Newtonův zákon
ochlazování). Časový průběh teploty se určí analyticky, symbolicky a numericky (Eulerovou
metodou) a výsledky se porovnají.

## Cíle cvičení

- Seznámit se se základními pojmy modelování a s rozdělením modelů.
- Vyřešit diferenciální rovnici 1. řádu analyticky a řešení ověřit symbolickým výpočtem.
- Popsat model pravou stranou diferenciální rovnice a simulovat ho.
- Napsat krok Eulerovy metody, který se použije i v dalších cvičeních (soubor `integrators.py`).
- Posoudit vliv časového kroku na přesnost numerického řešení.

## Teorie

### Modelování

- **Modelování** je snaha popsat určitou reálnou situaci (zjednodušeným) modelem.
- **Matematický model** popisuje systém pomocí množiny proměnných a množiny rovnic, které
  určují vztahy mezi nimi.
- **Simulace** je soubor aktivit k ověření správnosti navrženého modelu.

```text
Reálný systém ──(modelování)──▶ Model ──(simulace)──▶ Počítačový model
```

Příklad: reálný systém = kondenzátor, model = náhradní schéma kondenzátoru.

Proč modelovat:

- snaha pochopit chování reálného systému, a to včetně jeho vnitřních struktur bez potřeby
  zasahovat do tohoto systému (neinvazivnost),
- predikce chování v čase díky simulacím, a to i ve dlouhodobém horizontu (několik let),
- posouzení citlivosti systému, tedy jak bude systém reagovat na změnu veličin.

Pojmy modelování:

| Pojem | Význam |
|---|---|
| Reálný systém | objekt zájmu (živý i neživý) |
| Model | zjednodušený popis reálného systému, často pomocí matematiky |
| Abstrakce | zjednodušení reality pro popis reálného systému modelem; uvažují se pouze nejdůležitější (z pohledu modelované veličiny) parametry systému, podmínky platnosti modelu |
| Stavové veličiny | popisují stav systému (zpravidla proměnné v čase) |
| Parametry modelu | veličiny popisující vlastnosti systému |
| Interpretace | hledání vzájemných relací mezi modelem a reálným systémem |
| Počítačový model | realizace modelu na počítači (Matlab, Simulink a další; v tomto cvičení Python) = simulace |
| Věrnost simulace | správnost a přesnost realizace modelu (zaokrouhlovací chyby, vzorkování a další) |

Rozdělení modelů:

- matematický × počítačový,
- apriorní × aposteriorní (ze znalostí × z experimentálních měření),
- spojitý × diskrétní,
- deterministický × stochastický,
- lineární × nelineární,
- statické × dynamické.

Podrobněji viz přednáška 1 (Úvod do modelování).

### Ukázkový příklad: ochlazování tělesa

Zadání příkladu: určete časový průběh ochlazování tělesa analyticky, numericky, spojitou
a diskrétní simulací.

Chladnutí tělesa v prostředí o nižší teplotě je popsáno diferenciální rovnicí 1. řádu

$$\frac{d\tau(t)}{dt} = -k \cdot \left(\tau(t) - \tau_p\right).$$

- Stavová veličina: teplota tělesa $\tau$ [°C].
- Veličiny: čas $t$ [h], teplota okolí $\tau_p$ [°C], rychlostní konstanta $k$ [h⁻¹].
- Uvažovaná situace má smysl za předpokladu $\tau_p \le \tau(0)$.
- Hodnoty: $\tau_p = 20$ °C, $\tau(0) = 100$ °C, $k = 0{,}5$ h⁻¹.

Simulace ve cvičení probíhá na intervalu 0 až 10 h (výchozí nastavení v `configs/base.yaml`).

### Analytické řešení

$$\frac{d\tau(t)}{dt} = -k \cdot \left(\tau(t) - \tau_p\right)
\qquad \text{… řeší se diferenciální rovnice 1. řádu}$$

$$\int \frac{d\tau}{\tau - \tau_p} = \int -k \, dt
\qquad \text{… úprava a integrace}$$

$$\ln(\tau - \tau_p) + A = -k \cdot t + B
\qquad \text{… integrační konstanty se sloučí a zavede se substituce } \ln(C) = B - A$$

$$e^{\ln(\tau - \tau_p)} = e^{(-k \cdot t + \ln(C))} = e^{(-k \cdot t)} \cdot e^{\ln(C)}
\qquad \text{… odlogaritmování}$$

$$\tau - \tau_p = C \cdot e^{(-k \cdot t)}, \qquad
\tau = \tau_p + C \cdot e^{(-k \cdot t)}
\qquad \text{… nutno dosadit počáteční podmínku}$$

V čase $t = 0$: $\tau(0) = \tau_p + C \cdot e^{(-k \cdot 0)} \Rightarrow C = \tau(0) - \tau_p$,
a analytické řešení je

$$\tau(t) = \tau_p + \left(\tau(0) - \tau_p\right) \cdot e^{(-k \cdot t)}.$$

### Symbolické řešení

Symbolický výpočet v MATLABu zajišťuje Symbolic Toolbox, v Pythonu knihovna `sympy`:

| MATLAB (Symbolic Toolbox) | Python (`sympy`) | Význam |
|---|---|---|
| `syms` | `sp.symbols`, `sp.Function` | vytvoření symbolické proměnné (konstanty i proměnné) a neznámé funkce |
| `diff` | `.diff` | derivace proměnné |
| `dsolve` | `sp.dsolve` (počáteční podmínka parametrem `ics`) | řešení diferenciální rovnice |
| `matlabFunction` | `sp.lambdify` | převod symbolického výrazu na funkci pro výpočet s čísly |

Ukázkový příklad: $\frac{dx(t)}{dt} = A$, $x(0) = x_0$. Řešení v MATLABu:

```matlab
syms x(t) A x0
dx = diff(x)
dsolve(dx == A, x(0) == x0)
```

Řešení v Pythonu:

```python
import sympy as sp

t, A, x0 = sp.symbols("t A x0")
x = sp.Function("x")
sp.dsolve(sp.Eq(x(t).diff(t), A), x(t), ics={x(0): x0})   # Eq(x(t), A*t + x0)
```

### Eulerova metoda

- Numerická metoda pro řešení diferenciálních rovnic (viz MA3A).
- Hledá se numerické řešení úlohy $y' = f(x, y)$ za předpokladu $y(x_0) = y_0$ (počáteční
  odhad nebo podmínka).
- Hodnota řešení v dalších bodech se vypočítá jako

    $$y_{i+1} = y_i + h \cdot f(x_i, y_i), \qquad i = 0, 1, 2, \dots$$

- V tomto případě je nezávislou proměnnou čas $t$, potom

    $$y_{n+1} = y_n + \Delta t \cdot f(t_n, y_n), \qquad n = 0, 1, 2, \dots$$

- Je nutné znát počáteční odhad $y(t_0)$, v tomto případě $y_0$, tedy $\tau(0)$.

Řešení pro model ochlazování:

$$\tau_{n+1} = \tau_n + \Delta t \cdot \left(-k \cdot (\tau_n - \tau_p)\right),
\qquad n = 0, 1, 2, \dots$$

Řešení pro $\Delta t = 1$ h:

| iterace $n$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| $\tau_n$ [°C] | 100 | 60 | 40 | 30 | 25 | 22,5 | 21,25 | 20,625 | 20,3125 | 20,1563 |

Podrobněji viz přednáška 3 (Matematické a počítačové modely).

### Spojitá simulace

V prostředí MATLAB se spojitá simulace provádí v nástavbě Simulink, nástroji pro simulace
ve spojitém i diskrétním čase. Základním blokem je integrátor
„Integrator“: vstupem je $\frac{dx}{dt}$, výstupem $x(t)$. Další bloky jsou „Constant“
(konstanta), „Gain“ (násobení signálu konstantou), „Sum“ (součet dvou a více signálů),
„Product“ (násobení dvou a více signálů), „Sine Wave“ (zdroj signálu, zde nepoužit) a
„Scope“ (zobrazení výstupu). Model ochlazování v Simulinku:

```text
                 ┌──────────────────── τ(t) ──────────────────────┐
                 ▼                                                │
  Constant ──▶ Sum (+τ, −τp) ──▶ Gain (−k) ──▶ Integrator (τ(0)) ─┴──▶ Scope
  (τp = 20)        τ − τp          dτ/dt              τ(t)
```

V tomto cvičení se Simulink nepoužívá. Roli blokového schématu plní pravá strana modelu
$f(t, \tau)$ rovnice $\frac{d\tau}{dt} = f(t, \tau)$ (funkce `cooling_rhs`) a roli integrátoru
s proměnným krokem funkce `solve_ivp` z knihovny SciPy (metoda RK45, obdoba funkce `ode45`
v MATLABu).

### Diskrétní simulace

Převod diferenciální rovnice do diskrétní podoby:

$$\frac{d\tau(t)}{dt} = -k \cdot \left(\tau(t) - \tau_p\right)
\qquad \text{… diferenciální rovnice}$$

$$d\tau(t) = -k \cdot \left(\tau(t) - \tau_p\right) \cdot dt
\qquad \text{… úprava výrazu}$$

$$\Delta\tau_n = -k \cdot (\tau_n - \tau_p) \cdot \Delta t
\qquad \text{… diskretizace}$$

Pozor: takto je definována **změna** mezi dvěma diskrétními kroky, tedy
$\Delta\tau_n = \tau_{n+1} - \tau_n$. Po dosazení do předchozí rovnice vychází výsledná
diskrétní podoba (diferenční rovnice)

$$\tau_{n+1} = \tau_n - k \cdot (\tau_n - \tau_p) \cdot \Delta t .$$

- Řešení lze provést v MATLABu ve formě skriptu (jeden cyklus `for`); v tomto cvičení cyklus
  obsahuje třída `FixedStepIntegrator` v souboru `integrators.py` a jeden krok počítá funkce
  `euler_step`.
- Výše uvedený vztah odpovídá Eulerově metodě.
- Časový krok $\Delta t$ (v kódu `h`) je rozhodující: určuje přesnost modelu a výpočetní
  náročnost.
- Nevhodnou volbou časového kroku (příliš velký krok) lze dostat výsledek zcela neodpovídající
  realitě.

## Struktura cvičení

| Soubor | Obsah | Úkol |
|---|---|---|
| `main.py` | vstupní skript: načte konfiguraci a spustí fáze cvičení | – |
| `integrators.py` | vlastní integrátory s pevným krokem (Euler, RK2, RK4) a časová mřížka | `euler_step` |
| `cooling/model.py` | pravá strana modelu, analytické a symbolické řešení | `cooling_rhs`, `analytical_solution`, `symbolic_solution` |
| `cooling/solver.py` | simulace vlastním integrátorem a funkcí `solve_ivp` | – |
| `cooling/app.py` | fáze cvičení (výpisy, výpočty) | – |
| `cooling/plotting.py` | grafy, meze os | – |
| `cooling/output.py` | výstupy běhu: adresář `output/<experiment>/` a uložení konfigurace | – |
| `cooling/config.py` | načtení a kontrola konfigurace | – |
| `configs/base.yaml` | výchozí hodnoty podle zadání | – |
| `configs/experiment_*.yaml` | experimenty: přepisují jen vybrané hodnoty | – |
| `tests/` | testy (`python -m pytest`) | – |
| `output/` | grafy a konfigurace posledního běhu každého experimentu (vytváří `main.py`) | – |

Soubor `integrators.py` je ve všech cvičeních stejný. V tomto cvičení se doplňuje funkce
`euler_step`, ve cvičení 2 funkce `rk2_step` a `rk4_step`. V dalších cvičeních se soubor
nahradí vlastním souborem `integrators.py` z předchozího cvičení. Časová mřížka začíná
v čase 0 a postupuje krokem `h`; není-li konec simulace násobkem kroku, je poslední krok
kratší a výsledek je k dispozici přesně v čase konce simulace.

## Úkoly

1. **Základy modelování.** Seznamte se se základy modelování, rozdělením modelů a dalšími
   pojmy (oddíl *Teorie*, přednáška 1).
2. **Analytické a symbolické řešení.** Vyřešte zadaný fyzikální příklad analyticky a některou
   z numerických metod (opakování z MA2A a MA3A); výsledek Eulerovy metody pro $\Delta t = 1$ h
   lze porovnat s tabulkou v oddílu *Eulerova metoda*. Analytické řešení zapište do funkce
   `analytical_solution` v `cooling/model.py`. Ověřte analytické
   řešení symbolickým výpočtem: doplňte funkci `symbolic_solution` v `cooling/model.py`
   (`sympy.dsolve`). Fáze „Symbolické řešení“ v `main.py` vypíše výsledek a jeho největší
   rozdíl od analytického řešení.
3. **Spojitá simulace.** Proveďte simulaci daného modelu: doplňte pravou stranu modelu
   `cooling_rhs` v `cooling/model.py` (oddíl *Spojitá simulace*). Simulaci funkcí `solve_ivp`
   provádí fáze „Srovnání s analytickým řešením“; pravou stranu používá i diskrétní simulace.
4. **Diskrétní simulace.** Doplňte krok Eulerovy metody `euler_step` v `integrators.py`.
   Ověřte výpočet proti tabulce v oddílu *Eulerova metoda*:

    ```powershell
    python main.py configs\experiment_step_1h.yaml
    ```

5. **Srovnání a vliv časového kroku.** Fáze „Srovnání s analytickým řešením“ vykreslí do
   jednoho obrázku diskrétní simulaci, analytické řešení a řešení `solve_ivp` a vypíše
   největší odchylky od analytického řešení. Sledujte vliv časového kroku na přesnost
   výsledků. Spusťte skript s jednotlivými experimenty a výsledky porovnejte:

    | Experiment | Krok | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | 0,1 h | výchozí nastavení |
    | `configs\experiment_step_0_01h.yaml` | 0,01 h | jak se změní odchylka při desetkrát menším kroku |
    | `configs\experiment_step_1h.yaml` | 1 h | tabulka v oddílu *Eulerova metoda* |
    | `configs\experiment_step_3h.yaml` | 3 h | průběh, který překmitává teplotu okolí; poslední krok je zkrácený |
    | `configs\experiment_step_5h.yaml` | 5 h | příliš velký krok: výsledek neodpovídá realitě (konec simulace 30 h) |

6. **Doplňující experiment.** Sledujte vliv rychlostní konstanty $k$ na průběh teploty
   (`configs\experiment_slow.yaml`: $k = 0{,}25$ h⁻¹, `configs\experiment_fast.yaml`:
   $k = 1$ h⁻¹). Další hodnoty lze nastavit vlastním souborem, který obsahuje jen
   přepisované klíče, například `configs\muj_experiment.yaml`:

    ```yaml
    model:
      k: 2.0
    solver:
      h: 0.2
    ```

    Spuštění: `python main.py configs\muj_experiment.yaml`. Název souboru bez přípony je
    zároveň názvem adresáře výstupů v `output/`, smí proto obsahovat jen písmena bez
    diakritiky, číslice a znaky `_`, `-`, `.` a nesmí začínat tečkou; jiný název program
    odmítne hláškou `Chyba konfigurace`.

    Hodnoty, se kterými výpočet nefunguje (např. krok $h \le 0$), program odmítne hláškou
    `Chyba konfigurace`. Hodnoty mimo předpoklad zadání program přijme a vypíše upozornění:
    například pro $\tau(0) < \tau_p$ model popisuje ohřev tělesa, ne ochlazování.

## Spuštění

Prostředí se vytvoří jednou v adresáři cvičení (Windows / PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Spuštění cvičení a testů z adresáře cvičení:

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python main.py configs\experiment_step_1h.yaml
.venv\Scripts\python -m pytest
```

Grafy se zobrazí v okně a uloží se jako PNG do adresáře `output/<experiment>/`: bez
argumentu do `output/base/`, s experimentem `configs\experiment_step_1h.yaml` do
`output/experiment_step_1h/` (název souboru bez přípony). Do téhož adresáře se uloží
i `config.yaml`, tj. konfigurace, se kterou běh proběhl (základ sloučený s experimentem).
Každý běh grafy a konfiguraci přepíše. Ukládání vypíná `plotting.save: false`.

Meze os se určují z vykreslených průběhů. Výjimkou je diskrétní simulace, která diverguje:
má neplatné hodnoty nebo překročí rozsah analytického řešení o více než celou jeho šířku.
Nastává to při příliš velkém kroku (`configs\experiment_step_5h.yaml`). Takový průběh meze
neurčuje, v grafu je oříznutý a v legendě má poznámku „(mimo rozsah)“. Překmitávání teploty
okolí s krokem 3 h (`configs\experiment_step_3h.yaml`) tuto mez nepřekročí a v grafu je
celé.

## Kontrola

- Dokud úkol není doplněn, skript `main.py` vypíše hlášku začínající `Úkol:` a pokračuje
  dalšími fázemi.
- `python -m pytest` označí testy nedoplněných úkolů jako `xfail` (očekávané selhání).
  Doplněný a správný úkol se projeví jako `XPASS`; chybné řešení jako `FAILED`
  s popisem rozdílu.
- Správné výsledky pro výchozí nastavení: symbolické řešení se od analytického neliší,
  Eulerova metoda s krokem 0,1 h dává $\tau(10\ \text{h}) = 20{,}4736$ °C (výpis
  `τ(10 h) = 20.473642 °C`) a největší odchylku od analytického řešení přibližně 0,75 °C.
  Pro krok 1 h odpovídají hodnoty tabulce v oddílu *Eulerova metoda*.
- `solve_ivp` počítá ve výchozím nastavení s tolerancemi funkce `ode45` (`rtol = 1e-3`,
  `atol = 1e-6`, `configs/base.yaml`) a od analytického řešení se liší nejvýše přibližně
  o 0,02 °C. Testy, které porovnávají s přesným řešením, používají přísnější toleranci
  (`rtol = 1e-10`).
- Skript vypisuje čísla s desetinnou tečkou (formát Pythonu), grafy s desetinnou čárkou.

## Zdroje

- Prezentace cvičení 1 předmětu BPC-MBE (Úvod do předmětu, matematické modelování).
- Přednáška 1 (Úvod do modelování) a přednáška 3 (Matematické a počítačové modely) předmětu BPC-MBE.
