# Cvičení 4: Modely kardiovaskulárního systému

Cvičení se zabývá modely Windkessel, které popisují tlak krve v aortě na základě analogie
s elektrickými obvody: dvouprvkovým, tříprvkovým a čtyřprvkovým modelem. Z průtoku krve
z levé komory se určí tepový a minutový objem a modeluje se vazodilatace a odpověď
regulačních mechanismů. Rozšiřující (nepovinné) úkoly se zabývají vlivem zpětného toku krve
při uzavírání aortální chlopně na tvar tlaku a celulárním (dvoubuněčným) modelem. Modely se
simulují vlastním integrátorem z předchozích cvičení.

## Cíle cvičení

- Seznámit se s modelováním kardiovaskulárního systému na základě analogií s elektrickými
  obvody.
- Odvodit rovnice dvouprvkového a tříprvkového modelu Windkessel z náhradního obvodu
  a zapsat je jako pravou stranu diferenciální rovnice.
- Simulovat modely vlastním integrátorem (`integrators.py` z cvičení 1 a 2) a porovnat
  výsledek s analytickým řešením a s funkcí `solve_ivp`.
- Stanovit tepový a minutový objem integrací průtoku.
- Modelovat vazodilataci a odpověď regulačních mechanismů.
- Rozšířit model o inertanci (čtyřprvkový model).
- Rozšiřující úkoly: modelovat zpětný tok krve při uzavírání aortální chlopně a jeho vliv
  na tvar tlaku (dikrotický zářez); sestavit celulární (dvoubuněčný) model a porovnat tlak
  v aortě a na periferii.

## Teorie

### Opakování

- Matematický model jako nástroj k popsání reálného systému.
- Vícedruhové populační modely: systémy diferenciálních nebo diferenčních rovnic.
- Eulerova metoda může být neefektivní (nepřesná a výpočetně náročná), proto se používají
  Rungeovy-Kuttovy metody 2. a vyšších řádů (cvičení 2 a 3).

### Kardiovaskulární systém

- Srdce, cévy (tepny, žíly, vlásečnice).
- Krevní oběh: velký systémový a malý plicní (a dále portální a u plodu fetální oběh).
- Funkce: transport kyslíku a živin, metabolitů, CO₂.
- V systému je udržován tlak:
    - malý: plicní oběh (25/5 mmHg),
    - velký: systémový oběh (120/80 mmHg).
- Největší tlak je ve velkých tepnách (aorta).
- Krevní tlak osciluje mezi hodnotami systolického a diastolického krevního tlaku.

### Hemodynamické parametry

- Cévy se připodobňují k trubicím, pro které platí obdoba Ohmova zákona:

    $$Q = \frac{\Delta P}{R},$$

    kde $\Delta P$ je rozdíl tlaků na koncích trubice [mmHg], $R$ je průtočný odpor
    [mmHg·min·l⁻¹] a $Q$ je průtok kapaliny [l·min⁻¹].

- Stěna cév je pružná, zavádí se proto parametr **poddajnost** (angl. *compliance*):

    $$C = \frac{\Delta V}{\Delta P},$$

    kde $\Delta P$ [mmHg] je změna tlaku vyvolávající změnu objemu $\Delta V$ [l] a $C$ je
    poddajnost [l·mmHg⁻¹].

- Interpretace: změna tlaku vyvolá změnu objemu.
- Poddajnost je parametr cévního řečiště, je větší u žil než u tepen a klesá s věkem.
- Poddajnost je změna objemu na jednotku změny tlaku. Její převrácená hodnota
  $E = 1/C$ [mmHg·l⁻¹] je **elastance**. Pružnost cév se v biologii (a v přednášce 6)
  nazývá *elasticita*; poddajnost a elastance popisují tutéž vlastnost cévní stěny jako
  navzájem převrácené veličiny.

### Analogie mezi fyzikálními systémy

| Druh systému | Schematické znázornění rezistance $R$ | Veličiny definující rezistanci $R$ | Vztah definující rezistanci $R$ | Výpočet rezistance $R$ |
|---|---|---|---|---|
| a) elektrický | ![Rezistor s napětími U1, U2 a proudem I](img/analogy_electric.png) | $U$ … napětí, $I$ … proud | $U_1 - U_2 = \left(\rho \frac{x}{S}\right) I$ | $\rho \frac{x}{S}$ |
| b) fluidický | ![Trubice s tlaky na koncích a průtokem q](img/analogy_fluidic.png) | $p$ … tlak, $q$ … průtok | $p_1 - p_2 = \left(\frac{8\mu}{r^2} \frac{x}{S}\right) q$ | $\frac{8\mu}{r^2} \frac{x}{S}$ |
| c) tepelný | ![Stěna s teplotami T1, T2 a tepelným tokem q](img/analogy_thermal.png) | $T$ … teplota, $q$ … tepelný tok | $T_1 - T_2 = \left(\frac{1}{\lambda} \frac{x}{S}\right) q$ | $\frac{1}{\lambda} \frac{x}{S}$ |
| d) mechanický | ![Tlumič se silami F1, F2 a rychlostí v](img/analogy_mechanical.png) | $F$ … síla, $v$ … rychlost | $F_1 - F_2 = \left(\frac{1}{\mu} \frac{x}{S}\right) v$ | $\frac{1}{\mu} \frac{x}{S}$ |
| e) difúzní | ![Membrána s koncentracemi c1, c2 a difúzním tokem J](img/analogy_diffusion.png) | $c$ … koncentrace, $J$ … difúzní tok | $c_1 - c_2 = \left(\frac{1}{D} \frac{x}{S}\right) J$ | $\frac{1}{D} \frac{x}{S}$ |

Piktogramy jsou nakreslené skriptem `img/make_figures.py` podle tabulky v prezentaci
cvičení; popisky jsou převzaté beze změny.

### Analogie s elektrickými obvody

| Fluidická veličina | Elektrická veličina |
|---|---|
| tlak $P$ [mmHg] | napětí $U$ [V] |
| průtok $Q$ [l·min⁻¹] | proud $I$ [A] |
| průtočný odpor $R$ [mmHg·min·l⁻¹] | elektrický odpor $R$ [Ω] |
| poddajnost $C$ [l·mmHg⁻¹] | elektrická kapacita $C$ [F] |

Základní vztahy pro práci s elektrickými obvody:

- Ohmův zákon:

    $$R = \frac{U}{I}$$

- proud kondenzátorem:

    $$I = C \cdot \frac{dU}{dt}$$

- 1\. Kirchhoffův zákon:

    $$\sum_{k=1}^{n} I_k = 0$$

- 2\. Kirchhoffův zákon:

    $$\sum_{k=1}^{n} R_k I_k = \sum_{j=1}^{m} U_{ej}$$

### Modely Windkessel

- Konec 19. století: německý lékař a fyziolog O. Frank.
- Z němčiny: „der Wind“ – vzduch, „der Kessel“ – komora.
- Původní model: čerpadlo, komora, dvě trubice:
    - komora a vzduch v ní modelují roztažnost velkých cév (aorty),
    - odpor v trubicích modeluje periferní cévní odpor,
    - čerpadlo je model levé srdeční komory.
- Přidáváním dalších prvků se model více blíží realitě.
- Model se řeší na základě analogie s elektrickými obvody.

### Dvouprvkový model Windkessel

![Náhradní obvod dvouprvkového modelu: zdroj průtoku Q(t), kondenzátor C a odpor R paralelně](img/wk2_schema.png)

Analýzou modelu se získá diferenciální rovnice 1. řádu, kterou lze simulovat:

$$\frac{dP}{dt} = -\frac{1}{RC} \cdot P + \frac{Q}{C}.$$

Parametry modelu:

- $R = 15$ mmHg·min·l⁻¹,
- $C = 0{,}001$ l·mmHg⁻¹,
- $Q$ je kladná půlvlna sinusovky s tepovou frekvencí $TF = 72$ min⁻¹ a amplitudou
  $Q_m = 20$ l·min⁻¹:

    $$Q(t) = \begin{cases} Q_m \sin(2\pi \cdot TF \cdot t), & \sin(2\pi \cdot TF \cdot t) > 0 \text{ (systola)}, \\ 0 & \text{jinak (diastola)}. \end{cases}$$

V diastole ($Q = 0$) tlak klesá exponenciálně s časovou konstantou $\tau = R \cdot C$.
Analytické řešení (pro zajímavost) je odvozené v práci, na kterou odkazuje prezentace
cvičení: M. Catanho, M. Sinha, V. Vijayan, *Model of Aortic Blood Flow Using the Windkessel
Effect* ([PDF](https://isn.ucsd.edu/courses/beng221/problems/2012/BENG221_Project%20-%20Catanho%20Sinha%20Vijayan.pdf)).
Program ho počítá pro srovnání s numerickým řešením (hotová funkce `linear_response`).

### Tříprvkový model Windkessel

![Náhradní obvod tříprvkového modelu: zdroj průtoku Q(t), odpor R1 v sérii, kondenzátor C a odpor R paralelně](img/wk3_schema.png)

Analýzou modelu se opět získá diferenciální rovnice 1. řádu, kterou lze simulovat, a rovnice
pro tlak v aortě:

$$\frac{dP_2}{dt} = -\frac{1}{RC} \cdot P_2 + \frac{Q}{C},$$

$$P = P_2 + R_1 \cdot Q.$$

Parametry modelu:

- $R = 17$ mmHg·min·l⁻¹,
- $C = 0{,}001$ l·mmHg⁻¹,
- $R_1 = 0{,}75$ mmHg·min·l⁻¹,
- $Q$ je kladná půlvlna sinusovky s $TF = 72$ min⁻¹ a amplitudou $Q_m = 18$ l·min⁻¹.

### Čtyřprvkový model Windkessel

Čtyřprvkový model přidává **inertanci** $L$, která reprezentuje setrvačnost toku krve
(v elektrické analogii indukčnost). Inertance je zapojená paralelně s odporem $R_1$
(přednáška 6, Modely kardiovaskulárního systému; Stergiopulos et al. 1999):

![Náhradní obvod čtyřprvkového modelu: odpor R1 paralelně s inertancí L, za nimi kondenzátor C a odpor R paralelně](img/wk4_schema.png)

Odpor $R_1$ a inertance $L$ mají stejný tlakový spád
$P_1 = R_1 \cdot (Q - Q_L) = L \cdot dQ_L/dt$, kde $Q_L$ je průtok inertancí. Model má dvě
stavové proměnné, $P_2$ a $Q_L$:

$$\frac{dP_2}{dt} = -\frac{1}{RC} \cdot P_2 + \frac{Q}{C},$$

$$\frac{dQ_L}{dt} = \frac{R_1}{L} \cdot (Q - Q_L),$$

$$P = P_2 + R_1 \cdot (Q - Q_L).$$

Parametry modelu: $R = 17$ mmHg·min·l⁻¹, $C = 0{,}001$ l·mmHg⁻¹, $R_1 = 0{,}75$
mmHg·min·l⁻¹, $Q_m = 19$ l·min⁻¹, $TF = 72$ min⁻¹ (model v Simulinku k zadání) a inertance
$L = 0{,}005$ mmHg·s²·ml⁻¹ (parametr modelu pro zdravého dospělého ve věku 20 let,
Maksuti et al. 2016), v jednotkách cvičení
$L = 0{,}005 \cdot 1000/3600 \approx 1{,}389 \cdot 10^{-3}$ mmHg·min²·l⁻¹, tj.
$R_1/L = 540$ min⁻¹ $= 9$ s⁻¹.

### Celulární (dvoubuněčný) model

Modely Windkessel popisují tepenné řečiště jediným kondenzátorem. Celulární model ho dělí
na úseky (buňky): každá buňka má vlastní poddajnost a tlak a sousední buňky spojuje odpor
a inertance. Rozšiřující úkol 8 používá dvě buňky: buňku 1 (aorta se srdcem, poddajnost
$C_1$, tlak $P_1$, do ní teče průtok $Q(t)$ z levé komory) a buňku 2 (periferie,
poddajnost $C_2$, tlak $P_2$, odtok periferním odporem $R_p$). Buňky spojuje odpor
$R_{12}$ v sérii s inertancí $L$, průtok spojkou je $Q_{12}$:

![Náhradní obvod dvoubuněčného modelu: zdroj průtoku Q(t) a kondenzátor C1 (buňka 1), spojka R12 a L s průtokem Q12, kondenzátor C2 a odpor Rp (buňka 2)](img/cell2_schema.png)

$$C_1 \frac{dP_1}{dt} = Q - Q_{12},$$

$$L \frac{dQ_{12}}{dt} = P_1 - P_2 - R_{12} \cdot Q_{12},$$

$$C_2 \frac{dP_2}{dt} = Q_{12} - \frac{P_2}{R_p}.$$

Řetězec lze libovolně rozšiřovat o další buňky. Pro $N$ buněk má buňka $k$ poddajnost
$C_k$ a tlak $P_k$, spojka buněk $k$ a $k + 1$ odpor $R_{k,k+1}$, inertanci $L_{k,k+1}$
a průtok $Q_{k,k+1}$:

$$C_k \frac{dP_k}{dt} = Q_{k-1,k} - Q_{k,k+1}, \qquad L_{k,k+1} \frac{dQ_{k,k+1}}{dt} = P_k - P_{k+1} - R_{k,k+1} \cdot Q_{k,k+1},$$

kde $Q_{0,1} = Q(t)$ je průtok z levé komory a z poslední buňky odtéká krev periferním
odporem, $Q_{N,N+1} = P_N/R_p$. Úkol se zabývá dvěma buňkami.

Parametry se odvozují ze čtyřprvkového modelu: $C_1 + C_2 = C$, $R_{12} = R_1$,
$R_p = R - R_1$, stejná inertance $L$ a stejný průtok $Q(t)$. Poměr $C_1 : C_2 = 0{,}6 : 0{,}4$
je **ilustrativní** (není převzatý z literatury): větší část poddajnosti připadá na aortu
a velké tepny (buňka 1). Součet odporů $R_{12} + R_p = R$ je stejný jako odpor
čtyřprvkového modelu pro ustálený průtok (inertance $L$ v něm odpor $R_1$ zkratuje),
střední tlak v aortě $R \cdot MO$ je proto v obou modelech stejný. Jinak dvoubuněčný model
čtyřprvkový model neobsahuje: inertance $L$ je v něm zapojena v sérii s odporem $R_{12}$,
ve čtyřprvkovém modelu paralelně k odporu $R_1$, a čtyřprvkový model proto není jeho
limitním případem. Limitními případy jsou jednodušší modely. Pro $L = 0$ a $C_1 \to 0$
vzniká tříprvkový model (odpor $R_{12}$ v sérii se zdrojem průtoku, poddajnost $C_2$
a odpor $R_p$ paralelně). Pro $L = 0$ a $C_2 \to 0$ vzniká dvouprvkový model (poddajnost
$C_1$ a odpor $R_{12} + R_p$).

### Regulace krevního tlaku

- Celá řada mechanismů.
- Základní regulace:
    - zvýšená fyzická zátěž se projeví *vazodilatací*: klesne periferní cévní odpor,
    - regulační mechanismy způsobí redistribuci minutového objemu, tzn. vzroste tepová
      frekvence při přibližném zachování tepového objemu.
- Platí:

    $$TO = \int_{T_1}^{T_2} Q(t)\, dt, \qquad MO = TO \cdot TF = \int_{0}^{60} Q(t)\, dt,$$

    kde $TO$ je tepový objem, $MO$ je minutový objem, $TF$ je tepová frekvence, $T_1$
    a $T_2$ jsou začátky dvou po sobě jdoucích systol a $Q(t)$ je průběh toku krve z levé
    komory (v integrálu minutového objemu je čas v sekundách).

- V modelu trvá systola vždy polovinu periody. S rostoucí tepovou frekvencí se proto
  zkracuje i systola a při stejné amplitudě průtoku $Q_m$ tepový objem klesá. Ve
  skutečnosti se při zvýšení tepové frekvence zkracuje převážně diastola, doba vypuzování
  krve se mění méně a tepový objem zůstává přibližně stejný. Má-li model po zvýšení
  tepové frekvence zachovat tepový objem, je proto nutné zvýšit amplitudu průtoku.

### Jednotky ve výpočtu

Parametry se v konfiguraci zadávají v jednotkách zadání (minuty). Simulace probíhá
v sekundách, stejně jako model v Simulinku: program před simulací převede
$R \cdot 60$ [mmHg·s·l⁻¹], $Q_m/60$ [l·s⁻¹], $TF/60$ [s⁻¹] a $L \cdot 3600$ [mmHg·s²·l⁻¹]
(funkce `model_params`). Funkce modelu, které se doplňují, proto dostávají parametry
v jednotkách s, mmHg, l; poddajnost $C$ se nemění. Tlak je v mmHg, průtok v grafech
v l·min⁻¹, objem v ml.

### Spojitá simulace v Simulinku

V originálním zadání se modely realizují v nástavbě Simulink. Model k zadání obsahuje
dvouprvkový model (body 2 a 3 zadání), dvouprvkový model se změněnými parametry (bod 4),
tříprvkový model (bod 5) a čtyřprvkový model vedle sebe. Dvouprvkový model má tyto bloky
a spoje (zesílení jsou v jednotkách s, mmHg, l):

```text
  Sine Wave (20/60, 2·π·72/60) ──▶ Saturation (0 až 100) ──┬──▶ Gain (1/C) ──▶ (+) Sum ──▶ Integrator (0) ──┬──▶ P
                                                           │                   (+) Sum ◀── Gain (−1/(R·C)) ◀─┘
                                                           └──▶ Integrator1 (0) ──▶ objem V(t)
```

Blok Saturation ořízne zápornou půlvlnu sinusovky. Tříprvkový model má navíc
`Q ──▶ Gain (R1) ──▶ (+) Sum5 ◀── P2`, výstup bloku Sum5 je tlak $P$. Čtyřprvkový model má
navíc druhý integrátor pro průtok inertancí:

```text
  Q ──▶ Gain (R1/L) ──▶ (+) Sum7 ──▶ Integrator6 (0) ──┬──▶ QL
                        (−) Sum7 ◀── Gain (R1/L) ◀──────┘
  Q, QL ──▶ Sum1 (Q − QL) ──▶ Gain (R1) ──▶ (+) Sum2 ◀── P2;  Sum2 = P
```

Řešič modelu má proměnný krok (ode45), relativní toleranci $10^{-3}$, největší krok 0,01 s
a konec simulace 10 s. V tomto cvičení se Simulink nepoužívá. Roli blokového schématu plní
pravá strana modelu, roli integrátoru vlastní integrátor `integrators.py`
(Rungeova-Kuttova metoda 4. řádu s krokem 0,001 s) a pro srovnání funkce `solve_ivp`
z knihovny SciPy (metoda RK45, obdoba funkce `ode45`, s největším krokem 0,01 s jako model
v Simulinku). Omezení největšího kroku je nutné: průtok $Q(t)$ se na začátku a na konci
systoly mění náhle (průběh má zlom), řešič s proměnným krokem by bez omezení volil
v diastole dlouhé kroky a začátek systoly by přeskočil
(experiment `configs\experiment_reference_no_max_step.yaml`).

Integrátory v modelu v Simulinku mají počáteční podmínku 0. Přechodový děj na začátku
simulace souvisí s nabíjením kondenzátoru (viz náhradní schéma) a s fyziologií srdečního
cyklu nemá nic společného; odstranila by ho nenulová počáteční podmínka (poznámka v modelu
v Simulinku, experiment `configs\experiment_initial_pressure.yaml`).

## Struktura cvičení

| Soubor | Obsah | Úkol |
|---|---|---|
| `main.py` | vstupní skript: načte konfiguraci a spustí fáze cvičení | – |
| `integrators.py` | vlastní integrátory s pevným krokem (Euler, RK2, RK4) a časová mřížka | nahradit vlastním souborem z cvičení 3 |
| `windkessel/model.py` | průtok $Q(t)$ (i se zpětným tokem), pravé strany modelů, tlak v aortě, objem a tepový objem | `flow_rate`, `wk2_rhs`, `wk3_pressure`, `wk4_rhs`, `wk4_pressure`, `cumulative_volume`, `stroke_volume_analytic`, `regulated_amplitude`; rozšiřující: `flow_rate_backflow`, `cell2_rhs` |
| `windkessel/solver.py` | převod jednotek, popis modelů, simulace vlastním integrátorem a funkcí `solve_ivp` | – |
| `windkessel/app.py` | fáze cvičení (výpisy, výpočty) | – |
| `windkessel/plotting.py` | grafy | – |
| `windkessel/output.py` | výstupy běhu: adresář `output/<experiment>/` a uložení konfigurace | – |
| `windkessel/config.py` | načtení a kontrola konfigurace | – |
| `configs/base.yaml` | výchozí hodnoty podle zadání | – |
| `configs/experiment_*.yaml` | experimenty: přepisují jen vybrané hodnoty | – |
| `img/` | obrázky README a skript `make_figures.py`, který je vytvořil | – |
| `tests/` | testy (`python -m pytest`) | – |
| `output/` | grafy a konfigurace posledního běhu každého experimentu (vytváří `main.py`) | – |

Soubor `integrators.py` je ve všech cvičeních stejný. Nejdřív ho nahraďte svým souborem
`integrators.py` z cvičení 3 (zkopírujte celý soubor; obsahuje doplněné funkce
`euler_step`, `rk2_step` a `rk4_step`). V tomto cvičení se v něm nic nedoplňuje; bez
funkčního souboru skript u simulací vypíše hlášku `Úkol:`.

## Úkoly

Úkoly 1–6 jsou povinné. Úkoly 7 a 8 jsou **rozšiřující (nepovinné)**: dokud nejsou
doplněné, skript u nich vypíše hlášku `Úkol:` a povinné fáze proběhnou beze změny; jejich
testy `pytest` označí jako `xfail`.

U úkolů jsou tabulky experimentů (soubory `configs\experiment_*.yaml`). Další hodnoty lze
nastavit vlastním souborem, který obsahuje jen přepisované klíče, například
`configs\muj_experiment.yaml`:

```yaml
vasodilation:
  R: 10.0
  heart_rate: 120.0
wk4:
  L: 0.003
```

Spuštění: `python main.py configs\muj_experiment.yaml`. Název souboru bez přípony je
zároveň názvem adresáře výstupů v `output/`, smí proto obsahovat jen písmena bez
diakritiky, číslice a znaky `_`, `-`, `.` a nesmí začínat tečkou. Jiný název souboru
a hodnoty, se kterými výpočet nefunguje (např. krok $h \le 0$, nekladný odpor, poddajnost
nebo tepová frekvence, záporná amplituda zpětného toku, zpětný tok delší než diastola nebo
podíl poddajnosti `cellular.c1_fraction` mimo interval $(0;\ 1)$), program odmítne
hláškou `Chyba konfigurace`. Nulovou amplitudu průtoku, záporný počáteční tlak nebo
„vazodilataci“ se zvýšeným odporem výpočet nezastaví, program na ně upozorní.

Zadání úkolu 1: Seznamte se s modelováním kardiovaskulárního systému na základě analogií
s elektrickými obvody.

1. **Průtok krve.** Doplňte funkci `flow_rate` ve `windkessel/model.py`: průtok $Q(t)$ je
   kladná půlvlna sinusovky s amplitudou $Q_m$ a tepovou frekvencí $TF$ (oddíl
   *Dvouprvkový model Windkessel*). Funkce musí fungovat pro čas zadaný číslem i polem.

2. **Dvouprvkový model (úkol 1 a, b).** Odvoďte rovnici dvouprvkového modelu z náhradního
   obvodu (1. Kirchhoffův zákon pro uzel, proud kondenzátorem a Ohmův zákon) a doplňte
   její pravou stranu `wk2_rhs` ve `windkessel/model.py`. Fáze „Dvouprvkový model
   Windkessel“ model simuluje vlastním integrátorem a funkcí `solve_ivp` (parametry viz
   výše), vypíše systolický, diastolický a střední tlak v poslední periodě, odchylku od
   analytického řešení a pokles tlaku v diastole a vykreslí průtok a tlak:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | RK4, krok 0,001 s | tlak se během několika period ustálí mezi diastolickou a systolickou hodnotou |
    | `configs\experiment_step_0_01.yaml` | RK4, krok 0,01 s | odchylka od analytického řešení vzroste, v grafu je nepatrná |
    | `configs\experiment_method_euler.yaml` | Euler, krok 0,001 s | odchylka od analytického řešení o několik řádů větší než u RK4 |
    | `configs\experiment_reference_no_max_step.yaml` | `solve_ivp` bez omezení kroku (ukázka, proč je omezení nutné) | řešič přeskakuje začátky systol, tlak se odchýlí až o $11$ mmHg (dvouprvkový model) |
    | `configs\experiment_initial_pressure.yaml` | nenulové počáteční podmínky | bez přechodového děje na začátku simulace |

3. **Tepový a minutový objem (úkol 1 c).** Stanovte tepový a minutový srdeční objem
   integrací průtoku. Doplňte funkci `cumulative_volume` (objem $V(t) = \int Q\, dt$
   lichoběžníkovou metodou; v Simulinku blok Integrator za průtokem) a funkci
   `stroke_volume_analytic`: integrál průtoku přes jednu periodu vypočtěte analyticky
   a vyjádřete pomocí $Q_m$ a $TF$. Fáze „Tepový a minutový objem“ vypíše tepový objem
   $TO = V(1/TF)$ a minutový objem $MO$ (integrál průtoku přes 60 s) všech tří modelů
   a porovná je s analytickou hodnotou; poslední řádek tabulky patří k úkolu 4.
4. **Vazodilatace a regulace (úkol 1 d).** Modelujte vazodilataci (snížením hodnoty
   odporu $R$) a sledujte, jak se změní tlak a minutový objem. Namodelujte odpověď
   regulačních mechanismů: zvýšení tepové frekvence z $TF$ na $TF'$ a zároveň úpravu
   amplitudy průtoku z $Q_m$ na $Q_m'$ tak, aby $TO$ zůstal stejný (oddíl *Regulace
   krevního tlaku*). Ze vzorce pro tepový objem (úkol 3, `stroke_volume_analytic`)
   odvoďte $Q_m'$ jako funkci $Q_m$, $TF$ a $TF'$ a doplňte funkci `regulated_amplitude`
   ve `windkessel/model.py`. Fáze „Tepový a minutový objem“ ověří výsledek numerickou
   integrací průtoku s amplitudou $Q_m'$ a frekvencí $TF'$ (řádek `WK2'` tabulky). Fáze
   „Vazodilatace a regulace“ simuluje dvouprvkový model v původním stavu, při vazodilataci
   ($R = 12$ mmHg·min·l⁻¹) a po regulaci ($TF' = 100$ min⁻¹, amplituda $Q_m'$ z funkce
   `regulated_amplitude`), vypíše $TO$, $MO$ a tlaky a vykreslí průběhy tlaku. Tepový
   objem počítá fáze numerickou integrací průtoku přes jednu periodu (funkce `quad`),
   nezávisle na funkci `stroke_volume_analytic`.

    Model v Simulinku má po regulaci amplitudu $25$ l·min⁻¹ zvolenou empiricky. Ladí-li
    se amplituda podle středního tlaku, vyjde $25$ l·min⁻¹: při sníženém odporu
    $R = 12$ mmHg·min·l⁻¹ se obnoví střední tlak před vazodilatací,
    $\bar{P} = R \cdot MO = 95{,}49$ mmHg. Nezachová se tepový objem ($TO$ klesne na
    $79{,}58$ ml) ani minutový objem (vzroste z $6{,}37$ na $7{,}96$ l·min⁻¹).

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $R = 12$ mmHg·min·l⁻¹, $TF' = 100$ min⁻¹, $Q_m'$ pro stejný $TO$ | vazodilatace sníží tlak; po regulaci zůstane $TO$ stejný, minutový objem vzroste a tlak vzroste nad původní hodnoty |

5. **Tříprvkový model (úkol 1 e).** Odvoďte rovnice tříprvkového modelu a doplňte funkci
   `wk3_pressure` (tlak v aortě $P$ z tlaku $P_2$ a průtoku $Q$) ve `windkessel/model.py`;
   stavová rovnice pro $P_2$ je stejná jako u dvouprvkového modelu (`wk2_rhs`). Fáze
   „Tříprvkový model Windkessel“ model simuluje a vykreslí průtok a tlaky $P$ a $P_2$.
6. **Čtyřprvkový model.** Doplňte pravou stranu čtyřprvkového modelu `wk4_rhs` a tlak
   v aortě `wk4_pressure` ve `windkessel/model.py`. Fáze „Čtyřprvkový model Windkessel“
   model simuluje a vykreslí průtok a tlaky a srovná tvar tlaku v jedné periodě u všech
   tří modelů. Sledujte tvar tlaku na konci systoly. Okna Scope modelu v Simulinku jsou
   nazvaná „3WKS – při detailním pohledu náznak dikrotického zářezu“ a „4WKS – dikrotický
   zářez je již jasně viditelný“. S parametry cvičení se konec systoly u tříprvkového
   a čtyřprvkového modelu projeví zlomem průběhu (ramenem), který dikrotický zářez
   připomíná. Průtok $Q$ klesá na konci systoly se směrnicí $-Q_m \omega$
   ($\omega = 2\pi \cdot TF$) a v diastole je nulový, a proto derivace tlaku
   $P = P_2 + R_1 \cdot Q$, resp. $P = P_2 + R_1 \cdot (Q - Q_L)$, v okamžiku konce
   systoly skokově vzroste o $R_1 Q_m \omega$: u tříprvkového modelu z $-216$ na $-114$
   mmHg·s⁻¹, u čtyřprvkového z $-164$ na $-56$ mmHg·s⁻¹ (skok přibližně $100$ mmHg·s⁻¹).
   Pokles tlaku se náhle zpomalí, tlak však dál klesá a lokální minimum (zářez v užším
   smyslu) nemá. Zářez s lokálním minimem vzniká krátkým zpětným tokem krve z aorty do
   levé komory při uzavírání aortální chlopně. Průtok v modelu je nezáporný (v modelu
   v Simulinku záporné hodnoty sinusovky ořízne blok Saturation), zpětný tok proto model
   neobsahuje; doplňuje ho rozšiřující úkol 7. Tlak dvouprvkového modelu má na konci
   systoly spojitou derivaci a zlom nemá:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $L = 0{,}005$ mmHg·s²·ml⁻¹ (literatura) | tvar tlaku na konci systoly |

7. **Rozšiřující úkol (nepovinný): zpětný tok a dikrotický zářez.** Při uzavírání
   aortální chlopně proteče krátce krev zpět z aorty do levé komory. Doplňte funkci
   `flow_rate_backflow` ve `windkessel/model.py`: v systole je průtok stejný jako u funkce
   `flow_rate`, po konci systoly následuje záporná půlvlna sinusovky s amplitudou $Q_b$
   a trváním $d$:

    $$Q(t) = -Q_b \sin\left(\pi \cdot \frac{\tau - T/2}{d}\right), \quad \frac{T}{2} \le \tau < \frac{T}{2} + d,$$

    kde $T = 1/TF$ je perioda a $\tau = t \bmod T$ čas od začátku periody; jinak je
    v diastole $Q = 0$. Integrací průtoku stanovte regurgitovaný objem $V_b$ (objem krve,
    který proteče zpět do komory) a čistý tepový objem $TO - V_b$. Fáze „Zpětný tok při
    uzavírání aortální chlopně“ simuluje tříprvkový a čtyřprvkový model bez zpětného toku
    a se zpětným tokem, vypíše tepový objem, regurgitovaný objem a čistý tepový objem
    (numerická integrace průtoku funkcí `quad`), v poslední celé periodě najde po konci
    systoly lokální minimum tlaku a následné maximum (vzestup tlaku za zářezem) a vykreslí
    průtok a tlak v okolí konce systoly. Výchozí hodnoty $Q_b = 5$ l·min⁻¹ a $d = 40$ ms
    (sekce `backflow` v `configs/base.yaml`) jsou **ilustrativní**: jsou zvolené tak, aby byl
    zářez v grafu zřetelný, a nejde o naměřené hodnoty. Porovnejte průběh tlaku se zlomem
    z úkolu 6 a ověřte, že lokální minimum vznikne jen se zpětným tokem:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $Q_b = 5$ l·min⁻¹, $d = 40$ ms | zářez u tříprvkového i čtyřprvkového modelu; čistý tepový objem je o regurgitovaný objem menší |
    | `configs\experiment_no_backflow.yaml` | $Q_b = 0$ (bez zpětného toku) | jen zlom průběhu jako v úkolu 6, lokální minimum nevznikne |
    | `configs\experiment_backflow_strong.yaml` | $Q_b = 10$ l·min⁻¹ | hlubší zářez, dvojnásobný regurgitovaný objem |

8. **Rozšiřující úkol (nepovinný): celulární (dvoubuněčný) model.** Odvoďte rovnice
   dvoubuněčného modelu z náhradního obvodu (oddíl *Celulární (dvoubuněčný) model*;
   první Kirchhoffův zákon pro uzly $P_1$ a $P_2$, tlakový spád na spojce) a doplňte pravou
   stranu `cell2_rhs` ve `windkessel/model.py`. Fáze „Dvoubuněčný (celulární) model“
   model simuluje s parametry odvozenými ze čtyřprvkového modelu, vypíše v poslední celé
   periodě systolický, diastolický, pulsový (rozdíl systolického a diastolického) a střední
   tlak v aortě ($P_1$) a na periferii ($P_2$) a zpoždění maxima $P_2$ za maximem $P_1$
   a vykreslí průtoky a tlaky v posledních dvou periodách. Vysvětlete rozdíl středních tlaků
   pomocí odporů modelu a porovnejte tlak v aortě s čtyřprvkovým modelem:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $C_1 : C_2 = 0{,}6 : 0{,}4$ | tlak na periferii se zpožďuje za tlakem v aortě; střední tlak na periferii je o $R_{12} \cdot MO$ nižší |
    | `configs\experiment_cell_compliance.yaml` | $C_1 : C_2 = 0{,}3 : 0{,}7$ | větší zpoždění maxima tlaku na periferii, střední tlaky beze změny |

## Spuštění

Prostředí se vytvoří jednou v adresáři cvičení (Windows / PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Spuštění cvičení a testů z adresáře cvičení:

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python main.py configs\experiment_backflow_strong.yaml
.venv\Scripts\python -m pytest
```

Grafy se zobrazí v okně a uloží se jako PNG do adresáře `output/<experiment>/`: bez
argumentu do `output/base/`, s experimentem `configs\experiment_backflow_strong.yaml` do
`output/experiment_backflow_strong/` (název souboru bez přípony). Do téhož adresáře se uloží
i `config.yaml`, tj. konfigurace, se kterou běh proběhl (základ sloučený s experimentem).
Každý běh grafy a konfiguraci přepíše. Ukládání vypíná `plotting.save: false`.

Meze os se určují z vykreslených průběhů. Výjimkou je průběh vlastního integrátoru, který
diverguje: má neplatné hodnoty nebo překročí rozsah přesného řešení `solve_ivp` (s omezeným
krokem) o více než celou jeho šířku. Takový průběh meze neurčuje, v grafu je oříznutý
a v legendě má poznámku „(mimo rozsah)“. Nastává to při nestabilním kroku (např. Eulerova
metoda s krokem $h = 0{,}015$ s u dvoubuněčného modelu). Odchylka stabilní, avšak nepřesné
metody (např. průtok spojkou $Q_{12}$ dvoubuněčného modelu při Eulerově metodě s krokem
$h = 0{,}005$ s) se zobrazí celá.

## Kontrola

- Dokud úkol není doplněn, skript `main.py` vypíše hlášku začínající `Úkol:` a pokračuje
  dalšími fázemi. Bez funkčního `integrators.py` fáze modelů vypíšou hlášku jednou
  a vykreslí řešení `solve_ivp`.
- `python -m pytest` označí testy nedoplněných úkolů jako `xfail` (očekávané selhání).
  Doplněný a správný úkol se projeví jako `XPASS`; chybné řešení jako `FAILED` s popisem
  rozdílu. Testy, které vyžadují integrátor i model, jsou v
  `tests/test_windkessel_gate.py`. Referencí je analytické řešení modelů
  (`tests/data/reference_cv04.npz`).
- Funkce `cumulative_volume`, která nevrátí objem v každém čase (např. jen celkový
  integrál), ohlásí fáze hláškou `Úkol:` s návodem. Roste-li řešení `solve_ivp` nade
  všechny meze (typicky chybné znaménko v pravé straně modelu), výpočet se zastaví
  s upozorněním a fáze pokračuje.
- Střední tlak je integrál tlaku přes poslední periodu $[t_{end} - T;\ t_{end}]$ dělený
  periodou $T$ a na kroku výstupu téměř nezávisí. Systolický a diastolický tlak jsou
  největší a nejmenší hodnota v časech výstupu; s krokem 0,01 s se proto mohou lišit
  o setiny mmHg.
- Správné výsledky pro výchozí nastavení (tlaky v poslední periodě do 10 s):
    - dvouprvkový model: systolický tlak $120{,}29$ mmHg, diastolický $72{,}19$ mmHg,
      střední $95{,}49$ mmHg; časová konstanta $\tau = R \cdot C = 0{,}9$ s; RK4 s krokem
      0,001 s se od analytického řešení liší nejvýše o $2 \cdot 10^{-8}$ mmHg,
    - tepový objem $TO = 88{,}42$ ml a minutový objem $MO = 6{,}366$ l·min⁻¹
      (dvouprvkový model); $79{,}58$ ml a $5{,}730$ l·min⁻¹ (tříprvkový model);
      $84{,}00$ ml a $6{,}048$ l·min⁻¹ (čtyřprvkový model),
    - vazodilatace ($R = 12$): systolický $101{,}21$ mmHg, diastolický $53{,}44$ mmHg,
      střední $76{,}39$ mmHg; regulace ($TF' = 100$ min⁻¹, $Q_m' = 27{,}78$ l·min⁻¹,
      $TO = 88{,}42$ ml, $MO = 8{,}842$ l·min⁻¹): systolický $130{,}89$ mmHg,
      diastolický $82{,}67$ mmHg, střední $106{,}10$ mmHg,
    - tříprvkový model: systolický $126{,}83$ mmHg, diastolický $77{,}54$ mmHg,
    - čtyřprvkový model: systolický $122{,}81$ mmHg, diastolický $81{,}68$ mmHg,
    - zpětný tok (rozšiřující úkol 7, $Q_b = 5$ l·min⁻¹, $d = 40$ ms): regurgitovaný
      objem $V_b = 2{,}12$ ml, čistý tepový objem $77{,}46$ ml (tříprvkový model)
      a $81{,}88$ ml (čtyřprvkový model). V poslední celé periodě má tlak tříprvkového
      modelu minimum $107{,}14$ mmHg $28{,}1$ ms po konci systoly a maximum $108{,}45$ mmHg
      na konci zpětného toku ($40$ ms), vzestup $1{,}31$ mmHg; tlak čtyřprvkového modelu
      minimum $108{,}39$ mmHg za $25{,}1$ ms a maximum $110{,}40$ mmHg, vzestup $2{,}01$ mmHg
      (přesné řešení).
      RK4 s krokem 0,001 s vypíše vzestup $1{,}25$ a $1{,}96$ mmHg: maximum leží přesně
      na konci zpětného toku, kde má průtok zlom, a tento čas na mřížce výstupu neleží,
    - dvoubuněčný model (rozšiřující úkol 8): tlak v aortě $P_1$ systolický $126{,}26$ mmHg,
      diastolický $79{,}49$ mmHg, pulsový tlak $46{,}77$ mmHg, střední $102{,}81$ mmHg; tlak
      na periferii $P_2$ systolický $123{,}67$ mmHg, diastolický $74{,}83$ mmHg, pulsový tlak
      $48{,}83$ mmHg, střední $98{,}27$ mmHg; maximum $P_2$ nastane $33$ ms po maximu $P_1$
      (RK4 s krokem 0,001 s, výstup po 1 ms; přesné řešení $33{,}6$ ms). Rozdíl středních
      tlaků je $R_{12} \cdot MO = 4{,}54$ mmHg.
- `solve_ivp` počítá s tolerancemi funkce `ode45` (`rtol = 1e-3`, `atol = 1e-6`)
  a s největším krokem 0,01 s jako model v Simulinku (`configs/base.yaml`); od analytického
  řešení se liší nejvýše o $0{,}006$ mmHg. Omezení kroku je nutné kvůli zlomům průtoku
  na začátku a na konci systoly; bez něj (`experiment_reference_no_max_step.yaml`) se liší
  až o $11$ mmHg (dvouprvkový model), $9{,}5$ mmHg (tříprvkový) a $0{,}59$ mmHg
  (čtyřprvkový).
- Skript vypisuje čísla s desetinnou tečkou (formát Pythonu), grafy s desetinnou čárkou.

## Zdroje

- Prezentace cvičení 4 předmětu BPC-MBE (Modely kardiovaskulárního systému).
- Přednáška 3 (Matematické a počítačové modely) a přednáška 6 (Modely kardiovaskulárního
  systému) předmětu BPC-MBE.
- M. Catanho, M. Sinha, V. Vijayan: Model of Aortic Blood Flow Using the Windkessel Effect.
  Semestrální projekt předmětu BENG 221, University of California, San Diego, 2012
  ([PDF](https://isn.ucsd.edu/courses/beng221/problems/2012/BENG221_Project%20-%20Catanho%20Sinha%20Vijayan.pdf)); analytické řešení dvouprvkového modelu, odkaz z prezentace cvičení, s. 10.
- N. Stergiopulos, B. E. Westerhof, N. Westerhof: Total arterial inertance as the fourth
  element of the windkessel model. *American Journal of Physiology – Heart and
  Circulatory Physiology* 276(1), 1999, H81–H88. [doi:10.1152/ajpheart.1999.276.1.H81](https://doi.org/10.1152/ajpheart.1999.276.1.H81)
  (zapojení čtyřprvkového modelu s inertancí paralelně k odporu).
- E. Maksuti, N. Westerhof, B. E. Westerhof, M. Broomé, N. Stergiopulos: Contribution of
  the Arterial System and the Heart to Blood Pressure during Normal Aging – A Simulation
  Study. *PLOS ONE* 11(6), 2016, e0157493.
  [doi:10.1371/journal.pone.0157493](https://doi.org/10.1371/journal.pone.0157493)
  (hodnota inertance $L = 0{,}005$ mmHg·s²·ml⁻¹).
