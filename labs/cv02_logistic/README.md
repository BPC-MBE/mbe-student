# Cvičení 2: Modely jednodruhových populací

Cvičení se zabývá modely vývoje populace jednoho druhu: Malthusovým (exponenciálním)
a logistickým modelem. Určí se rovnovážné stavy a jejich stabilita, analytické a symbolické
řešení a numerické řešení Eulerovou metodou a Rungeovými-Kuttovými metodami 2. a 4. řádu.
Model se nakonec rozšíří o kapacitu prostředí proměnnou v čase.

## Cíle cvičení

- Popsat vývoj populace Malthusovým a logistickým modelem a vysvětlit význam jejich parametrů.
- Najít rovnovážné stavy modelů a posoudit jejich stabilitu.
- Vyřešit logistickou rovnici analyticky a řešení ověřit symbolickým výpočtem.
- Doplnit kroky Rungeových-Kuttových metod 2. a 4. řádu do vlastního integrátoru
  (soubor `integrators.py`), který se použije i v dalších cvičeních.
- Porovnat přesnost Eulerovy metody a Rungeových-Kuttových metod pro různé časové kroky.
- Rozšířit model o časově proměnnou kapacitu prostředí.

## Teorie

### Opakování

- Matematický model jako nástroj k popsání reálného systému.
- Systémy diferenciálních nebo diferenčních rovnic.
- Analytické řešení, numerické metody (Eulerova metoda, Rungeovy-Kuttovy metody).
- Simulace jako nástroj k analýze modelu.
- Jednoduchý model: ochlazování tělesa (cvičení 1).

### Populační modely

- Snaha popsat vývoj populace určitého druhu na určitém místě v závislosti na prostředí,
  ve kterém žije.
- Cílem je popsat vývoj počtu jedinců (nebo jejich hustoty) v čase.
- Díky simulacím lze modelovat dlouhodobý vývoj, vliv různých vlivů a katastrof.
- Rozlišují se spojité a diskrétní populační modely.

### Historie

**T. R. Malthus** (1766–1834)

- anglický ekonom a demograf,
- *An Essay on the Principle of Population* – 1798,
- názor: *Příčinou bídy jsou lidské pudy. Podmínky obživy rostou lineárně, ale populace
  roste geometricky.*
- exponenciální růst populací.

**P. F. Verhulst** (1804–1849)

- belgický matematik,
- *Notice sur la loi que la population poursuit dans son accroissement* – 1838,
- zavádí kapacitu prostředí, která omezuje růst populace,
- v další práci **logistická rovnice** jako řešení předchozího modelu.

### Malthusův model

- Diferenciální rovnice 1. řádu, žádné omezení, řešením je rostoucí exponenciála:

    $$\frac{dP(t)}{dt} = r \cdot P(t)$$

- Stavovou proměnnou je četnost populace $P$.
- Nezávislou proměnnou je čas $t$.
- Rychlost růstu udává parametr $r$.
- Počáteční podmínka: četnost populace $P(0)$.

#### Analytické řešení

Postup je stejný jako ve cvičení 1: rovnici lze přímo integrovat.

$$\frac{dP(t)}{dt} = r \cdot P(t)$$

$$\int \frac{dP(t)}{P(t)} = \int r \cdot dt$$

$$\ln(P(t)) = r \cdot t + \ln C$$

$$e^{\ln(P(t))} = e^{r \cdot t + \ln C}$$

$$P(t) = C \cdot e^{rt}$$

Po dosazení počáteční podmínky $P(t = 0) = P(0)$:

$$P(t) = P(0) \cdot e^{rt}$$

#### Rovnovážný stav

Rovnice Malthusova modelu:

$$\frac{dP(t)}{dt} = r \cdot P(t)$$

Požadavek pro rovnovážný stav: změna četnosti populace $P$ je nulová.

$$\frac{dP(t)}{dt} = 0 \Rightarrow r \cdot P(t) = 0$$

Potom:

- a) stagnace, $r = 0$ (systém na mezi stability),
- b) žádná populace, $P = 0$ – rovnovážný stav pro každé $r$; stabilní pro $r < 0$, nestabilní pro $r > 0$.

### Logistický model

- Exponenciální růst, ale omezený kapacitou prostředí:

    $$\frac{dP(t)}{dt} = r \cdot P(t) \cdot \left(1 - \frac{P(t)}{K}\right)$$

- Stavovou proměnnou je četnost populace $P$.
- Nezávislou proměnnou je čas $t$.
- Rychlost růstu udává parametr $r$.
- Kapacita prostředí je dána jako parametr $K$, ale může být i $K(t)$.
- Počáteční podmínka: četnost populace $P(0)$.

Hodnoty ve cvičení (`configs/base.yaml`, podle skriptů MATLAB k zadání): $P(0) = 0{,}1$,
$K = 1$ (normalizované hodnoty $P$), $r = 1$ rok⁻¹, simulace na intervalu 0 až 10 let.

#### Analytické řešení

$$\frac{dP(t)}{dt} = r \cdot P(t) \cdot \left(1 - \frac{P(t)}{K}\right)$$

$$\frac{dP(t)}{P(t) \cdot \left(1 - \frac{P(t)}{K}\right)} = r \cdot dt$$

Na levé straně se provede rozklad na parciální zlomky:

$$\frac{1}{P \cdot \left(1 - \frac{P}{K}\right)} = \frac{K}{P \cdot (K - P)}
= \frac{1}{P} - \frac{1}{P - K}$$

Následuje integrace:

$$\int \frac{dP}{P} - \int \frac{dP}{P - K} = \int r \, dt$$

$$\ln P + B_1 - \ln(P - K) - B_2 = rt + A$$

$$\ln \frac{P}{P - K} = rt + A - B_1 + B_2$$

Zavede se substituce $A - B_1 + B_2 = \ln C$ a výraz se odlogaritmuje:

$$e^{\ln\left(\frac{P}{P - K}\right)} = e^{rt + \ln C}$$

$$\frac{P}{P - K} = C \cdot e^{rt}$$

$$P = \frac{-K \cdot C \cdot e^{rt}}{1 - C \cdot e^{rt}}$$

$$P = \frac{-K}{C^{-1} e^{-rt} - 1}$$

Dosazením počáteční podmínky $P(t = 0) = P_0$: $C^{-1} = 1 - \frac{K}{P_0}$, a analytické řešení
je

$$P = \frac{K}{\left(\frac{K}{P_0} - 1\right) e^{-rt} + 1}.$$

#### Rovnovážný stav

Rovnice logistického modelu:

$$\frac{dP(t)}{dt} = r \cdot P(t) \cdot \left(1 - \frac{P(t)}{K}\right)$$

Požadavek pro rovnovážný stav: změna četnosti populace $P$ je nulová.

$$\frac{dP(t)}{dt} = 0 \Rightarrow r \cdot P(t) \cdot \left(1 - \frac{P(t)}{K}\right) = 0$$

Potom:

- a) stagnace, $r = 0$ (systém na mezi stability),
- b) žádná populace, $P = 0$ (stabilní pro $r < 0$),
- c) dosažení kapacity prostředí, $P = K$ (stabilní pro $r > 0$).

### Stabilita systému

- Stabilita systému se posuzuje v reakci na změnu parametrů a týká se chování při dosažení
  rovnovážných stavů.
- Obecně se rozlišují stavy stabilní, nestabilní, na mezi stability, oscilační, …
- U jednoduchých modelů lze využít limitu pro čas jdoucí k $+\infty$.

Postup pro stanovení:

1. derivace rovnice modelu podle stavové proměnné,
2. zjištění znaménka po dosazení stacionárního stavu do derivace z bodu 1,
3. ověření znaménka výsledku tohoto dosazení:

| znaménko | stabilita |
|---|---|
| $+$ | nestabilní |
| $-$ | stabilní |
| $0$ | na mezi stability |
| $\in \mathbb{C}$ | oscilace |

#### Stabilita logistického modelu

Rovnice logistického modelu:

$$\frac{dP(t)}{dt} = r \cdot P(t) \cdot \left(1 - \frac{P(t)}{K}\right)$$

Krok 1: derivace podle stavové proměnné $P(t)$:

$$S = \frac{d\left(\frac{dP(t)}{dt}\right)}{dP} = r - \frac{2rP(t)}{K}$$

Kroky 2 a 3:

- a) stagnace: $r = 0$, potom $S = 0$ (systém na mezi stability),
- b) žádná populace: $P = 0$, potom $S = r$ (stabilní pro $r < 0$),
- c) dosažení kapacity prostředí: $P = K$, potom $S = -r$ (stabilní pro $r > 0$).

V Pythonu lze rovnovážné stavy a hodnotu $S$ určit symbolicky knihovnou `sympy`: rovnici
$f(P) = 0$ řeší `sp.solve`, derivaci počítá `sp.diff` a dosazení metoda `subs`.

### Numerické metody

- Hledá se numerické řešení úlohy $y' = f(x, y)$ za předpokladu $y(x_0) = y_0$ (počáteční
  odhad nebo podmínka).
- Eulerova metoda:

    $$y_{n+1} = y_n + \Delta t \cdot f(t_n, y_n), \qquad n = 0, 1, 2, \dots$$

- Rungeova-Kuttova metoda 2. řádu:

    $$k_1 = \Delta t \cdot f(t_n, y_n)$$

    $$k_2 = \Delta t \cdot f\left(t_n + \frac{\Delta t}{2}, y_n + \frac{k_1}{2}\right)$$

    $$y_{n+1} = y_n + k_2$$

- Rungeova-Kuttova metoda 4. řádu:

    $$k_1 = \Delta t \cdot f(t_n, y_n)$$

    $$k_2 = \Delta t \cdot f\left(t_n + \frac{\Delta t}{2}, y_n + \frac{k_1}{2}\right)$$

    $$k_3 = \Delta t \cdot f\left(t_n + \frac{\Delta t}{2}, y_n + \frac{k_2}{2}\right)$$

    $$k_4 = \Delta t \cdot f(t_n + \Delta t, y_n + k_3)$$

    $$y_{n+1} = y_n + \frac{k_1}{6} + \frac{k_2}{3} + \frac{k_3}{3} + \frac{k_4}{6}$$

Krok $\Delta t$ se v kódu značí `h`. Podrobněji viz přednáška 3 (Matematické a počítačové
modely); populační modely viz přednáška 4 (Modely jednodruhových populací).

### Spojitá simulace

V originálním zadání se modely realizují v nástavbě Simulink (bloky viz cvičení 1). Model
logistické rovnice v Simulinku:

```text
  P(t) ──▶ Gain (r) ─────────────────────────────┐ r·P
                                                 ▼
  P(t) ──▶ Gain (1/K) ──▶ Sum (−P/K + 1) ──▶ Product ── dP/dt ──▶ Integrator (P(0)) ──▶ P(t) ──▶ Scope
                              ▲                    │
  Constant (1) ───────────────┘                    └──▶ Scope (průběh derivace dP/dt)
```

Výstup $P(t)$ bloku Integrator se vrací na vstupy obou bloků Gain (zpětná vazba). Počáteční
podmínka bloku Integrator je vektor $[0{,}1;\ 0{,}3;\ 0{,}6;\ 1{,}6]$, model tak počítá čtyři
průběhy najednou. Model s proměnnou kapacitou má místo bloku Gain (1/K) blok Divide
($P / K(t)$), do kterého vstupuje $K(t)$ z bloku Sine Wave (amplituda 0,5, střední hodnota 1,
úhlová frekvence $2\pi \cdot 0{,}5$ rad za rok); součin $P \cdot (1 - P/K(t))$ násobí blok
Gain s hodnotou $r = 1$.

V tomto cvičení se Simulink nepoužívá. Roli blokového schématu plní pravá strana modelu
$f(t, P)$ (funkce `logistic_rhs`, pro proměnnou kapacitu s hodnotou $K(t)$ z funkce
`capacity`) a roli integrátoru s proměnným krokem funkce `solve_ivp` z knihovny SciPy
(metoda RK45, obdoba funkce `ode45` v MATLABu). Model v Simulinku omezuje největší krok
řešiče na 0,01; tomu odpovídá experiment `configs\experiment_simulink_solver.yaml`.

Proměnná kapacita se v pravé straně vyhodnocuje v čase, ve kterém metoda pravou stranu
potřebuje ($t_n$, $t_n + \Delta t/2$, $t_n + \Delta t$), stejně jako ve spojitém modelu.

## Struktura cvičení

| Soubor | Obsah | Úkol |
|---|---|---|
| `main.py` | vstupní skript: načte konfiguraci a spustí fáze cvičení | – |
| `integrators.py` | vlastní integrátory s pevným krokem (Euler, RK2, RK4) a časová mřížka | `rk2_step`, `rk4_step` (a `euler_step` z cvičení 1) |
| `logistic/model.py` | pravá strana modelu, proměnná kapacita, analytické a symbolické řešení, rovnovážné stavy | `logistic_rhs`, `capacity`, `analytical_solution`, `symbolic_solution`, `equilibria` |
| `logistic/solver.py` | simulace vlastním integrátorem a funkcí `solve_ivp` | – |
| `logistic/app.py` | fáze cvičení (výpisy, výpočty) | – |
| `logistic/plotting.py` | grafy, meze os | – |
| `logistic/output.py` | výstupy běhu: adresář `output/<experiment>/` a uložení konfigurace | – |
| `logistic/config.py` | načtení a kontrola konfigurace | – |
| `configs/base.yaml` | výchozí hodnoty podle zadání | – |
| `configs/experiment_*.yaml` | experimenty: přepisují jen vybrané hodnoty | – |
| `tests/` | testy (`python -m pytest`) | – |
| `output/` | grafy a konfigurace posledního běhu každého experimentu (vytváří `main.py`) | – |

Soubor `integrators.py` je ve všech cvičeních stejný. Nejdřív ho nahraďte svým souborem
`integrators.py` z cvičení 1 (zkopírujte celý soubor; obsahuje doplněnou funkci
`euler_step`). V tomto cvičení se v něm doplňují funkce `rk2_step` a `rk4_step`; v dalších
cvičeních se soubor opět nahradí vlastním souborem z předchozího cvičení. Časová mřížka
začíná v čase 0 a postupuje krokem `h`; není-li konec simulace násobkem kroku, je poslední
krok kratší a výsledek je k dispozici přesně v čase konce simulace.

## Úkoly

Zadání: Předpokládejte vývoj populace ryb, který se bez zásahů člověka řídí logistickou
rovnicí.

1. **Rovnovážné stavy a stabilita (a).** Najděte rovnovážné stavy a ověřte stabilitu
   Malthusova a logistického modelu (oddíly *Rovnovážný stav* a *Stabilita systému*).
   Výsledek ověřte symbolickým výpočtem: doplňte funkci `equilibria` v `logistic/model.py`.
   Fáze „Rovnovážné stavy a stabilita“ vypíše pro oba modely rovnovážné stavy, hodnotu $S$
   a stabilitu pro zadané $r$.
2. **Spojitá simulace (b).** Modely realizujte jako pravou stranu diferenciální rovnice:
   doplňte funkci `logistic_rhs` v `logistic/model.py` (oddíl *Spojitá simulace*). Simulaci
   funkcí `solve_ivp` provádí fáze „Srovnání numerických metod“. Testujte různá nastavení
   parametrů $r$ a $P(0)$ (experimenty v úkolu 6).
3. **Diskrétní simulace Eulerovou metodou (c).** Proveďte diskretizaci logistického modelu
   (odvoďte diferenční rovnici pro $P_{n+1}$ jako ve cvičení 1). Výpočet provádí vlastní
   integrátor: zkopírujte do cvičení svůj soubor `integrators.py` z cvičení 1 s doplněnou
   funkcí `euler_step` a ověřte, že první řádky tabulky ve fázi „Srovnání numerických
   metod“ odpovídají vaší diferenční rovnici.
4. **Rungeovy-Kuttovy metody (d).** Doplňte kroky Rungeovy-Kuttovy metody 2. řádu
   (`rk2_step`) a 4. řádu (`rk4_step`) v `integrators.py` podle vzorců v oddílu
   *Numerické metody*.
5. **Srovnání metod (e).** Doplňte analytické řešení `analytical_solution` a symbolické
   řešení `symbolic_solution` (`sympy.dsolve`) v `logistic/model.py`. Fáze „Symbolické
   řešení“ vypíše výsledek a jeho největší rozdíl od analytického řešení; fáze „Srovnání
   numerických metod“ vykreslí do jednoho obrázku Eulerovu metodu, RK2, RK4, analytické
   řešení a řešení `solve_ivp` a vypíše tabulku hodnot a největší odchylky od analytického
   řešení. Porovnejte výsledky pro různé hodnoty časového kroku $\Delta t$:

    | Experiment | Krok | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | 0,1 roku | výchozí nastavení |
    | `configs\experiment_step_0_2.yaml` | 0,2 roku | jak se změní odchylky metod při dvojnásobném kroku |
    | `configs\experiment_step_0_5.yaml` | 0,5 roku | Eulerova metoda se od analytického řešení zřetelně odchyluje |
    | `configs\experiment_step_1.yaml` | 1 rok | rozdíl přesnosti metod 1., 2. a 4. řádu |
    | `configs\experiment_step_2_5.yaml` | 2,5 roku | příliš velký krok ($r \cdot \Delta t > 2$): výsledek neodpovídá modelu (konec simulace 30 let) |

6. **Vliv parametrů $r$ a $P(0)$ (f).** Pro hodnotu kapacity $K = 1$ (normalizované hodnoty
   $P$) testujte vliv nastavení parametrů $r$ a $P(0)$ i v diskrétní simulaci. Model
   v Simulinku navíc obsahuje varianty kapacity $K = 2$ a $K = 5$; ty jsou v tabulce
   v posledním řádku jako doplňující experiment mimo bod f). Hodnoty všech experimentů
   pocházejí z modelu v Simulinku:

    | Experiment | Hodnota | Co sledovat |
    |---|---|---|
    | `configs\experiment_rate_2.yaml`, `configs\experiment_rate_5.yaml` | $r = 2$, $r = 5$ rok⁻¹ | rychlost dosažení kapacity; přesnost metod při stejném kroku |
    | `configs\experiment_rate_0.yaml` | $r = 0$ | stagnace (systém na mezi stability) |
    | `configs\experiment_rate_minus_1.yaml` | $r = -1$ rok⁻¹ | úbytek populace; stabilní stav $P = 0$ |
    | `configs\experiment_initial_0_3.yaml`, `configs\experiment_initial_0_6.yaml` | $P(0) = 0{,}3$, $P(0) = 0{,}6$ | tvar průběhu pro různý počáteční stav |
    | `configs\experiment_initial_1_6.yaml` | $P(0) = 1{,}6$ | populace nad kapacitou prostředí klesá ke $K$ |
    | `configs\experiment_capacity_2.yaml`, `configs\experiment_capacity_5.yaml` | $K = 2$, $K = 5$ | doplňující experiment (mimo bod f): jiná kapacita prostředí, varianty modelu v Simulinku |

    Další hodnoty lze nastavit vlastním souborem, který obsahuje jen přepisované klíče,
    například `configs\muj_experiment.yaml`:

    ```yaml
    model:
      r: 3.0
      P0: 0.05
    solver:
      h: 0.2
    ```

    Spuštění: `python main.py configs\muj_experiment.yaml`. Název souboru bez přípony je
    zároveň názvem adresáře výstupů v `output/`, smí proto obsahovat jen písmena bez
    diakritiky, číslice a znaky `_`, `-`, `.` a nesmí začínat tečkou; jiný název program
    odmítne hláškou `Chyba konfigurace`. Hodnoty, se kterými výpočet nefunguje (např. krok
    $h \le 0$, $P(0) \le 0$ nebo $K \le 0$), program odmítne hláškou `Chyba konfigurace`.

7. **Proměnná kapacita prostředí (g).** Model rozšiřte o časově proměnnou kapacitu prostředí
   v podobě harmonického průběhu, který je zadán rovnicí
   $K(t) = 0{,}5 \cdot \sin(2\pi \cdot 0{,}5 \cdot t) + 1$: doplňte funkci `capacity`
   v `logistic/model.py`. Fáze „Proměnná kapacita K(t)“ vykreslí průběh populace pro
   jednotlivé metody, řešení `solve_ivp` a průběh kapacity a vypíše odchylky metod od
   přesného řešení (model nemá analytické řešení, přesné řešení počítá `solve_ivp`
   s tolerancí `rtol = 1e-10`). Sledujte:

    | Experiment | Co sledovat |
    |---|---|
    | (bez argumentu, `base.yaml`) | odchylky metod; `solve_ivp` s tolerancemi funkce `ode45` volí dlouhé kroky a průběh se od přesného řešení odchyluje |
    | `configs\experiment_simulink_solver.yaml` | `solve_ivp` s největším krokem 0,01 jako model v Simulinku |
    | `configs\experiment_step_0_5.yaml`, `configs\experiment_step_1.yaml` | vliv kroku: krok srovnatelný s periodou $K(t)$ (2 roky) |

## Spuštění

Prostředí se vytvoří jednou v adresáři cvičení (Windows / PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Spuštění cvičení a testů z adresáře cvičení:

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python main.py configs\experiment_step_0_2.yaml
.venv\Scripts\python -m pytest
```

Grafy se zobrazí v okně a uloží se jako PNG do adresáře `output/<experiment>/`: bez
argumentu do `output/base/`, s experimentem `configs\experiment_step_0_2.yaml` do
`output/experiment_step_0_2/` (název souboru bez přípony). Do téhož adresáře se uloží
i `config.yaml`, tj. konfigurace, se kterou běh proběhl (základ sloučený s experimentem).
Každý běh grafy a konfiguraci přepíše. Ukládání vypíná `plotting.save: false`.

Meze os se určují z vykreslených průběhů. Výjimkou je průběh metody s pevným krokem
(Eulerova metoda, RK2, RK4), který diverguje: má neplatné hodnoty nebo překročí rozsah
přesného řešení (`solve_ivp` s malou tolerancí, v grafu se nevykresluje) o více než celou
jeho šířku. Nastává to při příliš velkém kroku u proměnné kapacity
(`configs\experiment_step_2_5.yaml`). Takový průběh meze neurčuje, v grafu je oříznutý
a v legendě má poznámku „(mimo rozsah)“. Kmitání Eulerovy metody v okolí kapacity
prostředí ve srovnání metod (týž experiment) tuto mez nepřekročí a v grafu je celé.

## Kontrola

- Dokud úkol není doplněn, skript `main.py` vypíše hlášku začínající `Úkol:` a pokračuje
  dalšími fázemi. Fáze srovnání metod vypíší hlášku u každé nedoplněné metody a vykreslí
  metody, které už fungují.
- `python -m pytest` označí testy nedoplněných úkolů jako `xfail` (očekávané selhání).
  Doplněný a správný úkol se projeví jako `XPASS`; chybné řešení jako `FAILED` s popisem
  rozdílu. Testy kroků RK2 a RK4 jsou v `tests/test_integrators.py`; testy, které vyžadují
  integrátor i model, v `tests/test_logistic_gate.py`.
- Symbolické řešení, které obsahuje volnou konstantu `C1` (chybí počáteční podmínka), ohlásí
  fáze „Symbolické řešení“ hláškou `Úkol:` s návodem.
- Správné výsledky pro výchozí nastavení (krok 0,1 roku, konstantní $K = 1$):
  $P(10\ \text{let}) = 0{,}999694$ (Euler), $0{,}999587$ (RK2) a $0{,}999592$ (RK4);
  největší odchylka od analytického řešení přibližně $1{,}3 \cdot 10^{-2}$ (Euler),
  $1{,}7 \cdot 10^{-4}$ (RK2) a $1{,}2 \cdot 10^{-7}$ (RK4). Rovnovážné stavy logistického
  modelu jsou $P = 0$ ($S = r$, pro $r = 1$ nestabilní) a $P = K$ ($S = -r$, stabilní).
- Proměnná kapacita (krok 0,1 roku): největší odchylka od přesného řešení přibližně
  $2{,}9 \cdot 10^{-2}$ (Euler), $1{,}5 \cdot 10^{-3}$ (RK2) a $5{,}7 \cdot 10^{-6}$ (RK4).
- `solve_ivp` počítá ve výchozím nastavení s tolerancemi funkce `ode45` (`rtol = 1e-3`,
  `atol = 1e-6`, `configs/base.yaml`). S konstantní kapacitou se od analytického řešení
  liší nejvýše přibližně o $3 \cdot 10^{-4}$; s proměnnou kapacitou o $5 \cdot 10^{-2}$,
  s největším krokem 0,01 (`experiment_simulink_solver.yaml`) o méně než $10^{-9}$. Testy,
  které porovnávají s přesným řešením, používají přísnější toleranci (`rtol = 1e-10`).
- Skript vypisuje čísla s desetinnou tečkou (formát Pythonu), grafy s desetinnou čárkou.

## Zdroje

- Prezentace cvičení 2 předmětu BPC-MBE (Modely jednodruhových populací).
- Přednáška 3 (Matematické a počítačové modely) a přednáška 4 (Modely jednodruhových
  populací) předmětu BPC-MBE.
- T. R. Malthus: *An Essay on the Principle of Population*, 1798; P. F. Verhulst: *Notice
  sur la loi que la population poursuit dans son accroissement*, 1838 (uvedeno
  v prezentaci, s. 6).
