# Cvičení 6: Epidemiologické modely

Cvičení se zabývá kompartmentovými modely šíření infekčního onemocnění v populaci: modelem
SIR, jeho rozšířením o ztrátu imunity (model SIRS), modelem SIRS se sezónně proměnným
přenosem nákazy a modelem SEIRS s inkubační dobou. Určí se rovnovážné stavy, prahová
hodnota a reprodukční čísla. Rozšiřující (nepovinný) úkol modeluje šíření nákazy mezi
třemi městy celulárním automatem. Modely se simulují vlastním integrátorem z předchozích
cvičení.

## Cíle cvičení

- Seznámit se se základními pojmy epidemiologie a s kompartmentovými epidemiologickými
  modely.
- Zapsat pravou stranu modelu SIR a simulovat ho vlastním integrátorem (`integrators.py`
  z cvičení 1 a 2) a funkcí `solve_ivp`.
- Analyzovat rovnici pro skupinu nakažených: rovnovážné stavy, prahová hodnota, základní
  a efektivní reprodukční číslo.
- Rozšířit model o ztrátu imunity (model SIRS) a o sezónní výskyt epidemie.
- Sestavit model SEIRS s inkubační dobou.
- Posoudit výsledek numerického řešení (stav výpočtu, nezápornost, citlivost na krok
  a toleranci) u modelu, ve kterém počet nakažených klesá řádově pod jednu osobu.
- Rozšiřující úkol: doplnit pravidla celulárního automatu šíření nákazy mezi městy a posoudit
  vliv epidemiologických opatření.

## Teorie

### Epidemiologie

- **Epidemie**: nahromadění výskytu nemoci v místních a časových souvislostech.
- **Pandemie**: epidemie na úrovni celých kontinentů.
- **Epidemiologie** se zabývá šířením nemocí, popisem mechanismů přenosu a prevencí
  šíření nemocí.
- Epidemiologické modely vycházejí z kompartmentových modelů: populace se rozdělí do skupin
  (kompartmentů) podle stavu vzhledem k nemoci a modelují se přechody osob mezi skupinami.

Historii epidemií a matematické epidemiologie a reprodukční čísla konkrétních nemocí
se zdroji uvádí přednáška 8 (Epidemiologické modely).

### Model SIR

Model publikovali Kermack a McKendrick (1927). Předpoklady:

- všechny osoby jsou rozděleny do tří skupin a interakce mezi skupinami popisují šíření
  nemoci,
- po prodělání nemoci je imunita doživotní,
- počet osob je konstantní,
- inkubační doba se neuvažuje.

Skupiny:

- **S** (*susceptible*, náchylní): osoby, které se mohou nakazit,
- **I** (*infective*, nakažení): osoby, které nemocí trpí a mohou nakazit další osoby,
- **R** (*removed*, vyřazení): osoby, které nemoc prodělaly (uzdravení nebo úmrtí)
  a nemohou se znovu nakazit.

![Schéma modelu SIR](img/sir_schema.png)

$$\frac{dS}{dt} = -r \cdot S(t) \cdot I(t)$$

$$\frac{dI}{dt} = r \cdot S(t) \cdot I(t) - a \cdot I(t)$$

$$\frac{dR}{dt} = a \cdot I(t)$$

$$S(t) + I(t) + R(t) = N = \text{konst.}, \qquad S(0) > 0,\ I(0) > 0,\ R(0) \ge 0$$

- $r$: koeficient přenosu nákazy [osoba⁻¹·den⁻¹]; člen $r \cdot S \cdot I$ je počet nově
  nakažených za den [osoba·den⁻¹],
- $a$: rychlost uzdravení nebo úmrtí [den⁻¹]; $1/a$ je střední doba nemoci [den].

Parametry: $r = 0{,}00218$ osoba⁻¹·den⁻¹, $a = 0{,}44$ den⁻¹, $S(0) = 762$, $I(0) = 1$,
$R(0) = 0$ ($N = 763$ osob). V literatuře se přenos často zapisuje jako
$\beta \cdot S \cdot I / N$ s koeficientem $\beta = r \cdot N$ [den⁻¹]; zde
$\beta = 1{,}663$ den⁻¹.

Sečtením rovnic modelu vyjde $dS/dt + dI/dt + dR/dt = 0$: počet osob se nemění. Podělením
rovnic pro $I$ a $S$ vyjde $dI/dS = -1 + a/(r \cdot S)$ a integrací **první integrál**

$$I + S - \frac{a}{r} \ln S = \text{konst.},$$

ze kterého se určí trajektorie ve fázové rovině $S$–$I$, maximum počtu nakažených (při
$S = a/r$) i počet náchylných $S_\infty$, kteří po skončení epidemie zůstanou zdraví.

### Rovnovážné stavy a reprodukční číslo

Rovnice pro skupinu nakažených je v rovnováze, je-li $dI/dt = r \cdot S \cdot I - a \cdot I = 0$,
tj. pro $I = 0$ (bez nakažených) nebo pro $S = a/r$. Hodnota $a/r$ je **prahová
hodnota**: pro $S > a/r$ počet nakažených roste, pro $S < a/r$ klesá.

**Základní reprodukční číslo** $R_0$ je předpokládaný počet osob, které nakazí jedna
nakažená osoba v plně náchylné populaci:

$$R_0 = \frac{r \cdot N}{a}.$$

$R_0$ je vlastnost nemoci a populace; pro $R_0 > 1$ se infekce v plně náchylné populaci
šíří, pro $R_0 < 1$ se nešíří. Zda epidemie nastane, rozhoduje počet náchylných na
začátku. Ze slidu cvičení: počet nakažených na začátku klesá, platí-li

$$\left.\frac{dI}{dt}\right|_{t=0} = r \cdot S(0) \cdot I(0) - a \cdot I(0) < 0
\quad\Longleftrightarrow\quad R_e(0) = \frac{r \cdot S(0)}{a} = R_0 \cdot \frac{S(0)}{N} < 1,$$

kde $R_e(0)$ je **efektivní reprodukční číslo** na začátku epidemie. Liší se od $R_0$, když
část populace není náchylná (očkování, prodělaná nemoc). Epidemie nenastane, je-li podíl
imunních větší než $1 - 1/R_0$ (kolektivní imunita).

### Model SIRS

Model SIRS předpokládá, že imunita po prodělání nemoci trvá jen omezenou dobu: vyřazení
přecházejí zpět do skupiny náchylných rychlostí $b$.

![Schéma modelu SIRS](img/sirs_schema.png)

$$\frac{dS}{dt} = -r \cdot S(t) \cdot I(t) + b \cdot R(t)$$

$$\frac{dI}{dt} = r \cdot S(t) \cdot I(t) - a \cdot I(t)$$

$$\frac{dR}{dt} = a \cdot I(t) - b \cdot R(t)$$

$$S(t) + I(t) + R(t) = \text{konst.}, \qquad S(0) > 0,\ I(0) > 0,\ R(0) \ge 0$$

- $b = 1/B$, kde $B$ je doba trvání imunity [den]; $b = \dfrac{1}{90}$ den⁻¹.

Model má endemický rovnovážný stav $S^* = a/r$, $I^* = b \cdot (N - a/r)/(a + b)$,
$R^* = a \cdot I^* / b$, ke kterému se řešení blíží tlumenými oscilacemi.

### Sezónní výskyt epidemie

Sezónní výskyt se modeluje přenosem $r$ proměnným v čase. V modelu v Simulinku je přenos
tvořen sinusovkou, jejíž záporné hodnoty ořízne blok Saturation:

$$\beta(t) = \max\left(0;\ r_0 - A \cdot \sin\left(\frac{2\pi t}{T} + \varphi\right)\right),$$

kde $r_0 = 0{,}00218$ osoba⁻¹·den⁻¹ je posun (střední hodnota sinusovky),
$A = 0{,}0028$ osoba⁻¹·den⁻¹ amplituda, $T = 365$ dní perioda a $\varphi = \pi/2$ fáze.
Protože $A > r_0$, je přenos po dobu asi 79 dní v roce nulový (saturace). V rovnicích
modelu SIRS se $r$ nahradí $\beta(t)$.

Model počítá s neceločíselnými osobami (anotace modelu v Simulinku): mezi epidemiemi klesne
počet nakažených řádově pod jednu osobu, a přesto se v další sezóně epidemie znovu
rozběhne (úkol 5).

### Model SEIRS

Model SEIRS přidává skupinu **E** (*exposed*): osoby nakažené, které jsou v inkubační době
a ještě nemohou nakazit další osoby. Slouží pro nemoci, u kterých je inkubační doba
nezanedbatelná. Se ztrátou imunity (rychlost $b$) jde o model SEIRS (v prezentaci
cvičení „Model SEIR“).

![Schéma modelu SEIRS](img/seirs_schema.png)

$$\frac{dS}{dt} = b \cdot R(t) - r \cdot S(t) \cdot I(t)$$

$$\frac{dE}{dt} = r \cdot S(t) \cdot I(t) - g \cdot E(t)$$

$$\frac{dI}{dt} = g \cdot E(t) - a \cdot I(t)$$

$$\frac{dR}{dt} = a \cdot I(t) - b \cdot R(t)$$

$$S(t) + E(t) + I(t) + R(t) = \text{konst.}, \qquad S(0) > 0,\ E(0) \ge 0,\ I(0) > 0,\ R(0) \ge 0$$

- $g = 1/G$, kde $G$ je inkubační doba [den].

Parametry modelu v Simulinku ($r = 0{,}00218$ osoba⁻¹·den⁻¹, $G = 6$ dní, $a = 1/21$ den⁻¹,
$B = 180$ dní) jsou ilustrační. Model v přednášce 8 a v Simulinku obsahuje navíc demografii
(přirozenou úmrtnost a skupinu zemřelých D); cvičení ji vypouští a počet osob je konstantní.
Základní reprodukční číslo modelu SEIRS bez demografie je stejné jako u modelu SIR,
$R_0 = r \cdot N / a$: každý nakažený z E přejde do I a nakažený je průměrně $1/a$ dne.

### Jednotky ve výpočtu

Počty osob jsou v osobách, čas ve dnech. Koeficient přenosu $r$ má jednotku
osoba⁻¹·den⁻¹ (součin $S \cdot I$ má jednotku osoba²), ostatní rychlosti den⁻¹. Doby
(imunita, inkubační doba, doba nemoci) se v konfiguraci zadávají ve dnech a program z nich
počítá rychlosti ($b = 1/B$, $g = 1/G$).

### Spojitá simulace v Simulinku

V originálním zadání se modely realizují v nástavbě Simulink. Model SIR má tři integrátory
(počáteční podmínky 762, 1, 0) a tyto bloky a spoje:

```text
  S, I ──▶ Product (S·I) ──▶ Gain (−r) ──┬──────────────▶ S'
                                         └──▶ (−) Sum ──▶ I'
  I ──▶ Gain (a) ──┬─────────────────────────▶ R'
                   └──▶ (−) Sum
```

Model SIRS má navíc `R ──▶ Gain (b = 1/90) ──▶ (+) S'` a `(−) R'`. Sezónní varianta
nahrazuje blok Gain (r) součinem se signálem
`Sine Wave (Amplitude 0.0028, Bias −0.00218, Frequency 2π/365, Phase π/2) ──▶ Saturation (−100 až 0)`
(přenos vstupuje se záporným znaménkem, horní mez saturace 0 odpovídá dolní mezi 0 pro
$\beta(t)$). Řešič všech modelů má proměnný krok (ode45), relativní toleranci $10^{-3}$,
největší krok 0,01 dne a konec simulace 30 dní (SIR), 3650 dní (SIRS) a 365 dní (SEIRS).

V tomto cvičení se Simulink nepoužívá. Roli blokového schématu plní pravá strana modelu,
roli integrátoru vlastní integrátor `integrators.py` (Rungeova-Kuttova metoda 4. řádu
s krokem 0,1 dne) a pro srovnání funkce `solve_ivp` z knihovny SciPy (metoda RK45, obdoba
funkce `ode45`, tolerance `rtol = 1e-3`, `atol = 1e-6` a největší krok 0,1 dne). Největší
krok 0,01 dne jako v Simulinku dá výsledek, který se liší o méně než 0,1 osoby, a výpočet je
desetkrát pomalejší. Bez omezení kroku sezónní model diverguje (úkol 5). Výstup `solve_ivp`
má jako funkce `ode45` čtyři body na každý krok řešiče (hustý výstup, vlastnost Refine 4).

## Struktura cvičení

| Soubor | Obsah | Úkol |
|---|---|---|
| `main.py` | vstupní skript: načte konfiguraci a spustí fáze cvičení | – |
| `integrators.py` | vlastní integrátory s pevným krokem (Euler, RK2, RK4) a časová mřížka | nahradit vlastním souborem z předchozího cvičení |
| `epidemic/model.py` | pravé strany modelů, rovnovážné stavy, reprodukční čísla, sezónní přenos; hotové: první integrál, endemické rovnovážné stavy, vlastní čísla | `sir_rhs`, `infection_equilibria`, `reproduction_numbers`, `sirs_rhs`, `seasonal_transmission`, `seirs_rhs` |
| `epidemic/automaton.py` | celulární automat šíření nákazy mezi městy | rozšiřující: `infect`, `recover` |
| `epidemic/solver.py` | popis modelů, simulace vlastním integrátorem a funkcí `solve_ivp`, práh vymření a zavlečení | – |
| `epidemic/app.py` | fáze cvičení (výpisy, výpočty) | – |
| `epidemic/plotting.py` | grafy | – |
| `epidemic/output.py` | výstupy běhu: adresář `output/<experiment>/` a uložení konfigurace | – |
| `epidemic/config.py` | načtení a kontrola konfigurace | – |
| `configs/base.yaml` | výchozí hodnoty podle zadání a modelů v Simulinku | – |
| `configs/experiment_*.yaml` | experimenty: přepisují jen vybrané hodnoty | – |
| `img/` | obrázky README a skript `make_figures.py`, který je vytvořil | – |
| `tests/` | testy (`python -m pytest`) | – |
| `output/` | grafy a konfigurace posledního běhu každého experimentu (vytváří `main.py`) | – |

Soubor `integrators.py` je ve všech cvičeních stejný. Nejdřív ho nahraďte svým souborem
`integrators.py` z předchozího cvičení (zkopírujte celý soubor; obsahuje doplněné funkce
`euler_step`, `rk2_step` a `rk4_step`). V tomto cvičení se v něm nic nedoplňuje; bez
funkčního souboru skript u simulací vypíše hlášku `Úkol:`.

## Úkoly

Úkoly 1–6 jsou povinné. Úkol 7 je **rozšiřující (nepovinný)**: dokud není doplněný, skript
u něj vypíše hlášku `Úkol:` a povinné fáze proběhnou beze změny; jeho testy `pytest` označí
jako `xfail`.

U úkolů jsou tabulky experimentů (soubory `configs\experiment_*.yaml`). Další hodnoty lze
nastavit vlastním souborem, který obsahuje jen přepisované klíče, například
`configs\muj_experiment.yaml`:

```yaml
sirs:
  immunity_days: 180.0
seasonal:
  amplitude: 0.002
```

Spuštění: `python main.py configs\muj_experiment.yaml`. Název souboru bez přípony je
zároveň názvem adresáře výstupů v `output/`, smí proto obsahovat jen písmena bez
diakritiky, číslice a znaky `_`, `-`, `.` a nesmí začínat tečkou. Jiný název souboru
a hodnoty, se kterými výpočet nefunguje (např. krok $h \le 0$, záporný počet osob, nekladná
rychlost nebo doba, záporná amplituda sezónního přenosu, pravděpodobnost automatu mimo
interval $[0;\ 1]$), program odmítne hláškou `Chyba konfigurace`. Počáteční stav bez
nakažených výpočet nezastaví, program na něj upozorní.

1. **Model SIR (úkol 1 zadání).** Doplňte pravou stranu modelu SIR `sir_rhs`
   v `epidemic/model.py` (oddíl *Model SIR*). Fáze „Model SIR“ model simuluje vlastním
   integrátorem a funkcí `solve_ivp`, vypíše maximum počtu nakažených a stav v čase
   30 dní, porovná maximum s hodnotou z prvního integrálu a vykreslí průběhy $S$, $I$, $R$:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | RK4, krok 0,1 dne | epidemie vrcholí 6. den, nakazí se 744 z 763 osob |
    | `configs\experiment_step_1.yaml` | RK4, krok 1 den | maximum $I$ v bodech mřížky o 6,8 osoby menší (vrchol mezi body mřížky) |
    | `configs\experiment_method_euler.yaml` | Euler, krok 0,1 dne | maximum $I$ o 6,2 osoby větší než podle prvního integrálu |

2. **Rovnovážné stavy (úkol 2 zadání).** Proveďte analýzu rovnice pro infekční skupinu:
   doplňte funkci `infection_equilibria` v `epidemic/model.py`, která rovnici
   $r \cdot S \cdot I - a \cdot I = 0$ řeší knihovnou SymPy (funkce `sympy.solve`) zvlášť
   vzhledem k $I$ a vzhledem k $S$ a vrátí seznam řešení ve tvaru slovníků, např.
   `[{I: 0}, …]`. Fáze „Model SIR: rovnovážné stavy a prahová hodnota“ řešení vypíše,
   dosadí parametry a vykreslí trajektorie ve fázové rovině $S$–$I$ pro několik hodnot
   $S(0)$ (`sir.phase_s0`) s prahovou hodnotou $S = a/r$. Ověřte, že maximum $I$ leží
   u všech trajektorií na prahové hodnotě.
3. **Reprodukční čísla.** Doplňte funkci `reproduction_numbers` v `epidemic/model.py`,
   která vrátí $R_0 = r \cdot N / a$ a $R_e(0) = r \cdot S(0) / a$ (oddíl *Rovnovážné stavy
   a reprodukční číslo*). Fáze „Model SIR: rovnovážné stavy a prahová hodnota“ vypíše obě
   čísla, rozhodne, zda epidemie nastane, a vypíše kritický podíl imunních $1 - 1/R_0$.
   Fáze „Model SEIRS“ použije stejnou funkci. Ověřte podmínku ze slidu cvičení: o vzniku
   epidemie rozhoduje $R_e(0)$, ne $R_0$:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $S(0) = 762$ | $R_0 = 3{,}78$, $R_e(0) = 3{,}78$: epidemie nastane |
    | `configs\experiment_subthreshold.yaml` | $S(0) = 153$, imunních 609 osob | $R_0$ beze změny, $R_e(0) = 0{,}76 < 1$: počet nakažených od začátku klesá |
    | `configs\experiment_herd_immunity_72.yaml` | imunních 72 % z 762 náchylných (71,9 % z $N$), 300 dní | $R_e(0) = 1{,}06$: podíl imunních je menší než $1 - 1/R_0 = 73{,}5$ %, maximum $I$ jen 1,3 osoby |
    | `configs\experiment_herd_immunity_75.yaml` | imunních 75 % z 762 náchylných (74,9 % z $N$), 300 dní | $R_e(0) = 0{,}94 < 1$: epidemie nenastane (kolektivní imunita) |

4. **Model SIRS (úkol 3 zadání).** Rozšiřte model na model SIRS: doplňte pravou stranu
   `sirs_rhs` v `epidemic/model.py` (oddíl *Model SIRS*). Fáze „Model SIRS“ model simuluje
   10 let, vypíše endemický rovnovážný stav a vlastní čísla linearizace v něm a vykreslí
   průběhy s vyznačeným rovnovážným stavem a detail prvního roku. Ověřte, že se řešení
   blíží rovnovážnému stavu tlumenými oscilacemi s periodou $2\pi/|\mathrm{Im}\,\lambda|$:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $B = 90$ dní | rovnováha $I^* = 13{,}8$ osoby, perioda oscilací 54,8 dne |
    | `configs\experiment_long_immunity.yaml` | $B = 365$ dní | $I^* = 3{,}5$ osoby, pomalejší oscilace (perioda 109 dní) |

5. **Sezónní výskyt epidemie (úkol 4 zadání).** Rozšiřte model SIRS o sezónní výskyt
   epidemie: doplňte funkci `seasonal_transmission` v `epidemic/model.py`, která vrátí
   přenos $\beta(t)$ podle oddílu *Sezónní výskyt epidemie* (parametry jsou v sekci
   `seasonal` v `configs/base.yaml`). Funkce musí fungovat pro čas zadaný číslem i polem
   a nikdy nesmí vrátit záporný přenos. Fáze „Model SIRS se sezónním přenosem“ vypíše
   největší a průměrnou hodnotu $\beta(t)$ a počet dní s nulovým přenosem, model simuluje
   10 let, vypíše nejmenší počet nakažených a maxima v jednotlivých letech a vykreslí
   $\beta(t)$, průběhy $S$, $I$, $R$ a počet nakažených v logaritmickém měřítku.

    Mezi epidemiemi klesne počet nakažených až na $6 \cdot 10^{-21}$ osoby a každý rok
    zůstává po dobu asi 178 dní menší než jedna osoba; přesto se v další sezóně epidemie
    znovu rozběhne, protože spojitý deterministický model vymření infekce nepřipouští.
    Tento jev je v literatuře znám jako problém „atto-lišky“ (*atto-fox problem*;
    Mollison 1991, Fowler 2021). V reálné populaci by infekce v hlubokém propadu mezi
    epidemiemi vymizela a vrátila by se jen zavlečením zvenčí (Conlan a Grenfell 2007);
    například u spalniček infekce trvale přetrvává až v populacích nad kritickou velikostí
    přibližně 250 000 až 500 000 obyvatel (Conlan et al. 2010), modelovaná populace má
    763 osob. Tak malé hodnoty jsou zároveň numerickým problémem: je-li absolutní tolerance
    řešiče větší než sledovaná veličina, řešič její chybu nekontroluje, zvolí příliš dlouhý
    krok a počet nakažených vyjde záporný.

    Experimenty `extinction_*` doplňují model o pravidlo, které v Simulinku není: klesne-li
    počet nakažených pod práh (jedna osoba), zbylí nakažení přejdou do skupiny R a nákaza
    vymře. Volitelně se každý rok ve zvolený den zavleče jeden nakažený zvenčí (přesun ze
    skupiny S do I). Den 60 je krátce po dni 55,8, od kterého je $\beta(t) \cdot S / a > 1$
    a zavlečený nakažený může epidemii rozběhnout.

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | `solve_ivp` s největším krokem 0,1 dne | maximum 321 osob 97. den 1. roku, od 2. roku 350 osob 117. den roku; nejmenší $I = 5{,}9 \cdot 10^{-21}$ osoby |
    | `configs\experiment_reference_no_max_step.yaml` | `solve_ivp` bez omezení kroku (jako výchozí `ode45`) | v bodech kroků řešiče je $I < 0$ od 51,9 dne (po kroku délky 10,1 dne), ve výstupu se čtyřmi body na krok už od 38,3 dne; v 94,9 dne výpočet skončí neúspěchem (status −1); vlastní integrátor s krokem 0,1 dne zůstane kladný |
    | `configs\experiment_reference_small_atol.yaml` | bez omezení kroku, `atol = 1e-25` | absolutní tolerance menší než nejmenší $I$: řešení zůstane kladné, ale kroky jsou dlouhé a roční maxima $I$ se od výchozího nastavení liší až o 1,2 osoby |
    | `configs\experiment_extinction_threshold.yaml` | práh 1 osoba od prvního vrcholu (97,4 dne), bez zavlečení | nákaza vymře 299,4 dne a další epidemie nenastane |
    | `configs\experiment_extinction_import.yaml` | práh 1 osoba, každý rok 1 zavlečený nakažený v den 60 | každý rok jedna epidemie (maximum 170 osob v 1. roce, 137 osob od 2. roku), po sezóně nákaza vymře |
    | `configs\experiment_extinction_import_day_90.yaml` | jako předchozí, zavlečení v den 90 | vyšší epidemie (315 a 260 osob), stejný den vymření |

    Z experimentů vyvoďte, že opakování epidemií v tomto modelu je vlastností spojitého
    popisu, nikoli předpovědí, že opakované epidemie v malé populaci vyžadují zavlečení
    zvenčí, a že výsledek řešiče je nutné ověřit (stav výpočtu, nezápornost, citlivost na
    krok a toleranci).

6. **Model SEIRS (úkol 5 zadání).** Doplňte pravou stranu modelu SEIRS `seirs_rhs`
   v `epidemic/model.py` (oddíl *Model SEIRS*). Fáze „Model SEIRS (bez demografie)“
   vypíše reprodukční čísla (úkol 3), model simuluje 365 dní, vypíše endemický rovnovážný
   stav a vykreslí průběhy $S$, $E$, $I$, $R$. Porovnejte průběh s modelem SIRS: vliv
   inkubační doby na nástup epidemie a delší doby nemoci na počet nakažených:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $G = 6$ dní, $1/a = 21$ dní, $B = 180$ dní | $R_0 = 34{,}9$; maximum 445 osob 25. den, rovnováha $I^* = 75{,}2$ osoby |

7. **Rozšiřující úkol (nepovinný): celulární automat šíření nákazy mezi městy.** Prostor je
   mřížka 40 × 80 buněk. V buňce je nejvýše jedna osoba ve stavu S, I nebo R. Města A, B
   a C jsou husté shluky osob, okolí měst je řídce osídlené. Města A–B a B–C spojují
   silnice (úzké pásy buněk obsazené osobami), kterými se nákaza šíří jen mezi sousedními
   buňkami. Města A a C spojuje navíc rychlovlak: nakažený na nádraží v každém kroku
   s pravděpodobností $p_{vlak}$ nakazí náchylnou osobu na druhém nádraží. Nákaza začíná
   v rohu města A. Všechny hodnoty v sekci `automaton` v `configs/base.yaml` jsou
   ilustrační.

    ![Rozmístění měst automatu](img/automaton_layout.png)

    Doplňte pravidla přechodu v `epidemic/automaton.py`:

    - `infect`: náchylná osoba s $k$ nakaženými sousedy (nahoře, dole, vlevo, vpravo;
      počet vrací hotová funkce `infected_neighbours`) se nakazí s pravděpodobností
      $1 - (1 - p)^k$; náhodná čísla se losují jednou za krok pro celou mřížku (postup
      v docstringu funkce),
    - `recover`: nakažená osoba se po `infectious_steps` krocích uzdraví a je imunní;
      imunní osoba po `immunity_steps` krocích imunitu ztratí (0 = trvalá imunita).

    Opatření (hotový kód): uzavření silnic a vlaku po překročení 10 % nakažených
    v některém městě a lék od kroku 60 (kratší doba nemoci a očkování náchylných). Fáze
    „Celulární automat“ simuluje hlavní běh, vykreslí snímky mřížky a počty S, I, R po
    městech a pro 30 běhů s různým seedem porovná scénáře bez opatření, s uzavřením a
    s lékem (počet běhů, ve kterých nákaza zasáhla města B a C, medián kroku zasažení
    města C, průměrný podíl nakažených). Posuďte, které opatření a v jakém okamžiku
    šíření omezí:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | bez opatření, seed 1 | nákaza zasáhne C vlakem (53. krok) dřív než B po silnici (75. krok) |
    | `configs\experiment_automaton_no_train.yaml` | bez rychlovlaku | šíření jen po silnicích, C zasaženo později nebo vůbec |
    | `configs\experiment_automaton_closure.yaml` | uzavření v hlavním běhu | uzavření v 57. kroku: B nezasaženo, C zasaženo vlakem před uzavřením |
    | `configs\experiment_automaton_cure.yaml` | lék od kroku 60 v hlavním běhu | epidemie skončí v 72. kroku, nákazu prodělá 22 % osob |
    | `configs\experiment_automaton_seed_7.yaml` | seed 7 | jiné rozmístění osob a jiný průběh; statistika se změní jen málo |

## Spuštění

Prostředí se vytvoří jednou v adresáři cvičení (Windows / PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Spuštění cvičení a testů z adresáře cvičení:

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python main.py configs\experiment_extinction_import.yaml
.venv\Scripts\python -m pytest
```

Grafy se zobrazí v okně a uloží se jako PNG do adresáře `output/<experiment>/`: bez
argumentu do `output/base/`, s experimentem `configs\experiment_extinction_import.yaml` do
`output/experiment_extinction_import/` (název souboru bez přípony). Do téhož adresáře se
uloží i `config.yaml`, tj. konfigurace, se kterou běh proběhl (základ sloučený
s experimentem). Každý běh grafy a konfiguraci přepíše. Ukládání vypíná
`plotting.save: false`.

Meze os se určují z vykreslených průběhů. Výjimkou je průběh vlastního integrátoru, který
diverguje nebo se výrazně odchýlí od přesného řešení: má neplatné hodnoty, na
logaritmické ose záporné hodnoty, nebo překročí rozsah přesného řešení `solve_ivp`
(s omezeným krokem) o více než jeho šířku (na logaritmické ose v řádech). Nastává to při
nestabilním kroku (např. Eulerova metoda s krokem 5 dní). Takový průběh meze neurčuje,
v grafu je oříznutý a v legendě má poznámku „(mimo rozsah)“.

## Kontrola

- Dokud úkol není doplněn, skript `main.py` vypíše hlášku začínající `Úkol:` a pokračuje
  dalšími fázemi. Bez funkčního `integrators.py` fáze modelů vypíšou hlášku jednou
  a vykreslí řešení `solve_ivp`.
- `python -m pytest` označí testy nedoplněných úkolů jako `xfail` (očekávané selhání).
  Doplněný a správný úkol se projeví jako `XPASS`; chybné řešení jako `FAILED` s popisem
  rozdílu. Testy, které vyžadují integrátor i model, jsou v
  `tests/test_epidemic_gate.py`. Modely jsou v originálu jen v Simulinku; referencí je
  řešení `solve_ivp` s velmi malou tolerancí (`tests/data/reference_cv06.npz`).
- Skript upozorní, je-li v řešení záporný počet nakažených nebo mění-li se celkový počet
  osob (součet derivací v pravé straně modelu má být nulový). Skončí-li `solve_ivp`
  neúspěchem, roste-li řešení nade všechny meze nebo potřebuje-li řešič extrémně mnoho
  kroků (typicky chybné znaménko v pravé straně modelu), výpočet se zastaví
  s upozorněním, graf ukáže řešení do prvního záporného počtu nakažených a fáze
  pokračuje.
- Správné výsledky pro výchozí nastavení:
    - model SIR: $a/r = 201{,}8349$ osoby, $R_0 = 3{,}780318$, $R_e(0) = 3{,}775364$,
      $1 - 1/R_0 = 0{,}735472$; maximum $I = 293{,}0282$ osoby při $S = a/r$ (první
      integrál; RK4 v bodech mřížky 292,98 osoby v čase 6,4 dne), $S_\infty = 19{,}1121$
      osoby; stav v čase 30 dní $S = 19{,}1167$, $I = 0{,}0445$, $R = 743{,}8388$,
    - model SIRS: rovnováha $S^* = 201{,}8349$, $I^* = 13{,}8218$, $R^* = 547{,}3433$
      osoby; vlastní čísla $-0{,}020621 \pm 0{,}114749i$ den⁻¹, perioda oscilací 54,76 dne,
    - sezónní model: $\beta(t)$ největší $0{,}00498$, průměr za rok $0{,}00226856$
      osoba⁻¹·den⁻¹, nulový přenos 78,8 dne v roce; maximum $I$ v 1. roce 321,16 osoby
      (97. den), od 2. roku 349,9 osoby (117. den roku); nejmenší $I = 5{,}87 \cdot 10^{-21}$
      osoby v čase 423,5 dne; RK4 s krokem 0,1 dne se od přesného řešení liší relativně
      nejvýše o $1{,}2 \cdot 10^{-4}$ (počet nakažených) a o 0,023 osoby ($S$, $R$),
    - práh vymření bez zavlečení: vymření v čase 299,4 dne (RK4 s krokem 0,1 dne:
      299,5 dne), $S(3650) = 763$; se zavlečením v den 60: maxima 169,64 a 137,35 osoby,
      v den 90: 314,96 a 260,27 osoby,
    - model SEIRS: $R_0 = 34{,}930140$, $R_e(0) = 34{,}884360$; maximum $I = 444{,}70$ osoby
      v čase 24,8 dne; rovnováha $S^* = 21{,}8436$, $E^* = 21{,}4828$, $I^* = 75{,}1898$,
      $R^* = 644{,}4838$ osoby,
    - automat (seed 1): ve městech A, B, C je 416, 402 a 408 osob, celkem 1408; nákaza
      zasáhne C v 53. kroku a B v 75. kroku a skončí ve 150. kroku, nákazu prodělá 1268 osob
      (90,1 %). Statistika 30 běhů:

        | Scénář | Zasaženo B | Zasaženo C | Medián kroku zasažení C | Nakaženo [%] |
        |---|---|---|---|---|
        | bez opatření | 29 | 27 | 42 | 81,4 |
        | uzavření | 0 | 10 | 34 | 38,2 |
        | lék | 7 | 17 | 35 | 37,0 |

- `solve_ivp` počítá s tolerancemi funkce `ode45` (`rtol = 1e-3`, `atol = 1e-6`)
  a s největším krokem 0,1 dne (`configs/base.yaml`); od přesného řešení se liší nejvýše
  o $4 \cdot 10^{-4}$ osoby (sezónní model). Výstup `solve_ivp` má čtyři body na každý krok
  řešiče (jako `ode45`). Automat dává pro daný seed na všech počítačích
  stejný výsledek.
- Skript vypisuje čísla s desetinnou tečkou (formát Pythonu), grafy s desetinnou čárkou.

## Zdroje

- Prezentace cvičení 6 předmětu BPC-MBE (Epidemiologické modely) a modely v Simulinku
  k zadání.
- Přednáška 8 (Epidemiologické modely) předmětu BPC-MBE.
- W. O. Kermack, A. G. McKendrick: A contribution to the mathematical theory of epidemics.
  *Proceedings of the Royal Society of London. Series A* 115(772), 1927, 700–721.
  [doi:10.1098/rspa.1927.0118](https://doi.org/10.1098/rspa.1927.0118)
- D. Mollison: Dependence of epidemic and population velocities on basic parameters.
  *Mathematical Biosciences* 107(2), 1991, 255–287.
  [doi:10.1016/0025-5564(91)90009-8](https://doi.org/10.1016/0025-5564(91)90009-8)
  (pojem „atto-liška“).
- A. C. Fowler: Atto-Foxes and Other Minutiae. *Bulletin of Mathematical Biology* 83(10),
  2021, 104. [doi:10.1007/s11538-021-00936-x](https://doi.org/10.1007/s11538-021-00936-x)
- A. J. K. Conlan, B. T. Grenfell: Seasonality and the persistence and invasion of measles.
  *Proceedings of the Royal Society B* 274(1614), 2007, 1133–1141.
  [doi:10.1098/rspb.2006.0030](https://doi.org/10.1098/rspb.2006.0030)
  (vymření mezi epidemiemi a návrat infekce zavlečením).
- A. J. K. Conlan, P. Rohani, A. L. Lloyd, M. Keeling, B. T. Grenfell: Resolving the impact
  of waiting time distributions on the persistence of measles. *Journal of the Royal
  Society Interface* 7(45), 2010, 623–640.
  [doi:10.1098/rsif.2009.0284](https://doi.org/10.1098/rsif.2009.0284)
  (kritická velikost populace u spalniček).
- J. S. Weitz, J. Dushoff: Modeling Post-death Transmission of Ebola: Challenges for
  Inference and Opportunities for Control. *Scientific Reports* 5, 2015, 8751.
  [doi:10.1038/srep08751](https://doi.org/10.1038/srep08751)
  (práce o modelování eboly uvedená v prezentaci cvičení, s. 12).
