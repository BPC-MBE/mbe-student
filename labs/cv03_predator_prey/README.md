# Cvičení 3: Modely vícedruhových populací

Cvičení se zabývá modely, ve kterých na sebe působí populace více druhů: modelem
dravec–kořist podle Lotky a Volterry, jeho rozšířením na trojdruhový model tráva–ovce–vlk
a populačním celulárním automatem, který modeluje jednotlivé jedince v prostoru. Určí se
rovnovážné stavy a jejich stabilita a modely se simulují vlastním integrátorem
z předchozích cvičení.

## Cíle cvičení

- Popsat interakci dravce a kořisti soustavou diferenciálních rovnic a vysvětlit význam
  parametrů modelu.
- Najít rovnovážné stavy modelu dravec–kořist a posoudit jejich stabilitu pomocí vlastních
  čísel Jacobiho matice.
- Simulovat model Eulerovou metodou a Rungeovými-Kuttovými metodami (vlastní integrátor
  `integrators.py` z cvičení 1 a 2) a posoudit vliv časového kroku.
- Zobrazit stavové veličiny ve fázovém diagramu a v Cobweb diagramu.
- Rozšířit model o potravu kořisti (trojdruhový model) a sledovat konvergenci do ustáleného
  stavu.
- Modelovat dravce a kořist celulárním automatem.

## Teorie

### Opakování

- Matematický model jako nástroj k popsání reálného systému.
- Systémy diferenciálních nebo diferenčních rovnic.
- Simulace jako nástroj k analýze modelu.
- Populační modely: snaha popsat časový vývoj populace určitého druhu.
- Modely: Malthusův (exponenciální růst), logistický (omezení dané kapacitou prostředí),
  viz cvičení 2.

### Proč vícedruhové populace?

- Díky jednodruhovým populačním modelům lze modelovat dynamiku populace v závislosti na
  okolním prostředí.
- Díky vícedruhovým populačním modelům lze modelovat dynamiku populací v závislosti na
  interakcích s ostatními populacemi.
- Druhy interakcí:
    - konkurence,
    - dravec–kořist,
    - mutualismus,
    - parazitismus.
- Komplexnější modely vedou na systémy diferenciálních rovnic.

### Historie

Základní model dravec–kořist vyvinuli nezávisle na sobě:

**Alfred J. Lotka** (1880–1949)

- americký matematik, statistik a chemik,
- od roku 1910 zdokonaluje logistický model,
- své poznatky vydává souhrnně jako knihu *Elements of Physical Biology* – 1925
  ([odkaz](https://archive.org/details/elementsofphysic017171mbp)).

**Vito Volterra** (1860–1940)

- italský matematik a lékař,
- statistická analýza výlovu ryb v Jaderském moři,
- *Variazioni e fluttuazioni del numero d'individui in specie animali conviventi* – 1926
  (týž rok i v Nature).

### Model dravec–kořist

- Rovnice podle Lotky a Volterry.
- Jeden druh je predátorem druhého druhu (ovce a vlk, antilopa a lev, ryby a žralok).
- Model vychází z Malthusova modelu: kořist se množí podle tohoto modelu (exponenciální
  nárůst), stejně tak vymírá dravec (exponenciální pokles).
- Vzájemná interakce zahrnuje lov kořisti dravcem (úbytek kořisti) a množení dravce (jako
  produkt této interakce):

    $$\frac{dP(t)}{dt} = r \cdot P(t) - a \cdot P(t) \cdot Q(t)$$

    $$\frac{dQ(t)}{dt} = a \cdot b \cdot P(t) \cdot Q(t) - s \cdot Q(t)$$

- Stavovými proměnnými jsou četnosti populace kořisti $P$ a dravce $Q$.
- Nezávislou proměnnou je čas $t$.
- Parametry modelu, všechny se uvažují kladné:
    - rychlost růstu kořisti udává parametr $r$,
    - pravděpodobnost ulovení $a$,
    - účinnost přeměny úlovku na nové dravce $b$,
    - koeficient úbytku dravce $s$.
- Je nutné nastavit počáteční podmínky $P(0)$ a $Q(0)$; uvažuje se $a > 0$, $b > 0$,
  $r > 0$ a $s > 0$.

Hodnoty ve cvičení (`configs/base.yaml`, zadání úkolu 1): $r = 0{,}4$, $a = 0{,}03$,
$b = 0{,}1$, $s = 0{,}1$, $P(0) = 100$, $Q(0) = 10$, simulace na intervalu 0 až 200 let.

### Rovnovážný stav

Obě rovnice se položí rovny nule:

$$\frac{dP(t)}{dt} = 0 \quad \wedge \quad \frac{dQ(t)}{dt} = 0$$

$$\left.\begin{aligned} r \cdot P(t) - a \cdot P(t) \cdot Q(t) &= 0 \\
a \cdot b \cdot P(t) \cdot Q(t) - s \cdot Q(t) &= 0 \end{aligned}\right\}
\Rightarrow \quad \begin{aligned} P \cdot (r - a \cdot Q) &= 0 \\
Q \cdot (a \cdot b \cdot P - s) &= 0 \end{aligned}$$

Potom:

- a) $P = 0$ a $Q = 0$: $P$ je stabilní pro $r < 0$ a $Q$ stabilní pro $s > 0$, tzn. $P$ je
  v tomto případě nestabilní, $Q$ může být stabilní,
- b) $P = s/(a \cdot b)$ a $Q = r/a$: komplexní vlastní čísla, oscilace (ve fázovém prostoru
  rotace).

Všechny rovnovážné stavy se ověří symbolickým výpočtem v knihovně `sympy`: soustavu rovnic
$f(P, Q) = 0$ řeší `sp.solve`.

#### Poznámka o stabilitě modelu dravec–kořist

U vícedruhových modelů se stabilita modelu ověřuje pomocí určení **vlastních čísel
Jacobiho matice**, která je v obecné formě definována jako

$$J = \begin{pmatrix} \frac{\partial f_1}{\partial x_1} & \frac{\partial f_1}{\partial x_2} \\
\frac{\partial f_2}{\partial x_1} & \frac{\partial f_2}{\partial x_2} \end{pmatrix}.$$

Členy Jacobiho matice modelu dravec–kořist:

$$\frac{\partial}{\partial P}\left[\frac{dP(t)}{dt}\right] = r - aQ, \qquad
\frac{\partial}{\partial Q}\left[\frac{dP(t)}{dt}\right] = -aP,$$

$$\frac{\partial}{\partial P}\left[\frac{dQ(t)}{dt}\right] = abQ, \qquad
\frac{\partial}{\partial Q}\left[\frac{dQ(t)}{dt}\right] = abP - s.$$

Po dosazení stacionárních stavů:

- a) $P = 0$ a $Q = 0$: Jacobiho matice má vlastní čísla $\lambda_1 = r$ a $\lambda_2 = -s$,
  tzn. stav je stabilní pro $r < 0$ a $s > 0$,
- b) $P = s/(a \cdot b)$ a $Q = r/a$: Jacobiho matice má komplexní vlastní čísla
  $\lambda_{1,2} = \pm i\sqrt{rs}$, odpovídá oscilacím v časovém prostoru (rotace ve fázovém
  prostoru).

Podle přednášky 5 (Modely dvoudruhových populací) je rovnovážný stav stabilní, mají-li
všechna vlastní čísla zápornou reálnou část, nestabilní, má-li některé vlastní číslo
kladnou reálnou část, a neutrální, jsou-li vlastní čísla ryze imaginární.

Rovnovážné stavy pro hodnoty ve cvičení ($r = 0{,}4$, $a = 0{,}03$, $b = 0{,}1$, $s = 0{,}1$):

| Rovnovážný stav | $P$ | $Q$ | Vlastní čísla $J$ | Stabilita |
|---|---|---|---|---|
| a) | $0$ | $0$ | $0{,}4$; $-0{,}1$ | nestabilní |
| b) | $s/(a \cdot b) = 33{,}33$ | $r/a = 13{,}33$ | $\pm 0{,}2i$ | neutrální (oscilace) |

Rovnovážné stavy, vlastní čísla a stabilitu vypisuje fáze „Rovnovážné stavy a stabilita
modelu dravec–kořist“ (`main.py`) pro hodnoty z konfigurace.

### Zobrazení stavových veličin

- **Fázový diagram** zobrazuje vzájemnou závislost zpravidla dvou (případně tří) stavových
  veličin. Pro model dravec–kořist je na ose $x$ populace kořisti $P$, na ose $y$ populace
  dravce $Q$.
- **Cobweb diagram** zobrazuje vztah mezi po sobě jdoucími hodnotami jedné stavové
  proměnné. Pro populaci dravce je na ose $x$ hodnota $Q_n$, na ose $y$ hodnota $Q_{n+1}$.

### Diskrétní simulace

Eulerova metoda a Rungeova-Kuttova metoda 2. řádu (cvičení 2) se na soustavu rovnic
použijí po složkách: v každém kroku se nejdřív spočtou přírůstky obou proměnných a teprve
potom se obě proměnné změní. Eulerova metoda pro model dravec–kořist:

$$P_{n+1} = P_n + \Delta t \cdot \left(r P_n - a P_n Q_n\right)$$

$$Q_{n+1} = Q_n + \Delta t \cdot \left(a b P_n Q_n - s Q_n\right)$$

Rungeova-Kuttova metoda 2. řádu počítá dvojice $k_{1P}, k_{1Q}$ a $k_{2P}, k_{2Q}$ stejně
jako ve cvičení 2; $k_2$ se počítá v bodě $\left(P_n + \frac{k_{1P}}{2},
Q_n + \frac{k_{1Q}}{2}\right)$. Vlastní integrátor `integrators.py` pracuje se stavem jako
s vektorem $y = [P, Q]$, a proto stačí zapsat pravou stranu modelu jako funkci, která vrátí
vektor derivací $[dP/dt, dQ/dt]$. Krok $\Delta t$ se v kódu značí `h`.

### Rozšíření na trojdruhový model

- Model: tráva – ovce – vlk.
- Zavede se ještě potrava pro kořist $T$ (tráva), jejíž přírůstek může být:
    - a) absolutní $R$,
    - b) respektovat kapacitu prostředí $K$ (logistický model s absolutním přírůstkem).

Tráva, varianta a):

$$\frac{dT(t)}{dt} = R - d \cdot T(t) \cdot P(t)$$

Tráva, varianta b):

$$\frac{dT(t)}{dt} = c \cdot \left(1 - \frac{T(t)}{K}\right) - d \cdot T(t) \cdot P(t)$$

Kořist (ovce):

$$\frac{dP(t)}{dt} = d \cdot e \cdot T(t) \cdot P(t) - a \cdot P(t) \cdot Q(t)$$

Dravec (vlk):

$$\frac{dQ(t)}{dt} = a \cdot b \cdot P(t) \cdot Q(t) - s \cdot Q(t)$$

Hodnoty ve cvičení (`configs/base.yaml`, zadání úkolu 2): $a = 0{,}005$, $b = 0{,}2$,
$d = 5 \cdot 10^{-4}$, $e = 0{,}3$, $s = 0{,}1$, ve variantě a) $R = 30$, ve variantě b)
$c = 100$ a $K = 1500$; počáteční podmínky $T(0) = 1000$, $P(0) = 100$ a $Q(0) = 10$;
simulace na intervalu 0 až 500 let.

#### Rovnovážné stavy trojdruhového modelu

Rovnovážné stavy se určí stejně jako u modelu dravec–kořist: všechny tři derivace se
položí rovny nule a stabilita se posoudí podle vlastních čísel Jacobiho matice
$3 \times 3$ (funkce `equilibria` a `jacobian`). Z rovnice pro dravce plyne $P = s/(a \cdot b)$
nebo $Q = 0$, z rovnice pro kořist $Q = d \cdot e \cdot T / a$ nebo $P = 0$.

| Varianta | Rovnovážný stav | $T$ | $P$ | $Q$ | Vlastní čísla $J$ | Stabilita |
|---|---|---|---|---|---|---|
| a) | koexistence | $\frac{R a b}{d s} = 600$ | $\frac{s}{a b} = 100$ | $\frac{R b e}{s} = 18$ | $-0{,}0077 \pm 0{,}1136i$; $-0{,}0347$ | stabilní |
| b) | bez ovcí a vlků | $K = 1500$ | $0$ | $0$ | $-0{,}0667$; $0{,}225$; $-0{,}1$ | nestabilní |
| b) | koexistence | $\frac{K a b c}{K d s + a b c} = 857{,}14$ | $\frac{s}{a b} = 100$ | $\frac{K b c d e}{K d s + a b c} = 25{,}71$ | $-0{,}0138 \pm 0{,}1290i$; $-0{,}0891$ | stabilní |

Ve variantě a) existuje jediný rovnovážný stav (bez ovcí by tráva rostla neomezeně).
Stabilní rovnovážný stav s komplexními vlastními čísly znamená tlumené kmity, kterými se
model blíží k ustálenému stavu (úkol 2 a). Rovnovážné stavy pro hodnoty z konfigurace
vypisuje fáze „Trojdruhový model“ (`main.py`).

#### Spojitá simulace trojdruhového modelu

V originálním zadání se trojdruhový model realizuje v nástavbě Simulink. Model obsahuje obě
varianty vedle sebe; varianta a) má tyto bloky a spoje:

```text
  Constant (R) ─────────────────────────────────▶ (+) Sum ──▶ Integrator T (T(0)) ──▶ T
  T, P ──▶ Product (T·P) ──▶ Gain (d) ──┬───────▶ (−) Sum
                                        └──▶ Gain (e) ──▶ (+) Sum1 ──▶ Integrator P (P(0)) ──▶ P
  P, Q ──▶ Product1 (P·Q) ──▶ Gain (a) ──┬──────────────▶ (−) Sum1
                                         └──▶ Gain (b) ──▶ (+) Sum2 ──▶ Integrator Q (Q(0)) ──▶ Q
  Q ──▶ Gain (s) ───────────────────────────────────────▶ (−) Sum2

  T, P, Q ──▶ Scope, XY Graph
```

Výstupy bloků Integrator $T$, $P$ a $Q$ se vracejí na vstupy bloků Product a Gain
(zpětná vazba). Ve variantě b) nahrazuje blok Constant $(R)$ zapojení

```text
  Constant (1) ──▶ (+) Sum6 ──▶ Gain (c) ──▶ (+) Sum3   (Sum3 má roli bloku Sum varianty a)
  T ──▶ Gain (1/K) ──▶ (−) Sum6
```

tedy přírůstek $c \cdot (1 - T/K)$. Model v Simulinku má počáteční podmínky $T(0) = 800$
(varianta a) a $T(0) = 200$ (varianta b), zadání $T(0) = 1000$; hodnoty ze Simulinku jsou
v experimentu `configs\experiment_simulink_initial.yaml`. Řešič modelu má proměnný krok,
relativní toleranci $10^{-3}$ a největší krok 0,01 roku.

V tomto cvičení se Simulink nepoužívá. Roli blokového schématu plní pravá strana modelu
(funkce `three_species_rhs`), roli integrátoru vlastní integrátor `integrators.py`
(Rungeova-Kuttova metoda 4. řádu s krokem 0,01 roku) a pro srovnání funkce `solve_ivp`
z knihovny SciPy (metoda RK45, obdoba funkce `ode45` v MATLABu).

### Celulární automaty

- Nástroj pro fyzikální modelování určitých problémů nejenom s ohledem na časovou distribuci
  stavové veličiny, ale také na distribuci prostorovou.
- Nepracuje se s celou populací, ale s jednotlivými prvky.
- V modelování se dají použít na modely dravec–kořist, epidemiologické modely a další.
- Nejjednodušším příkladem je Hra života
  ([odkaz](https://cs.wikipedia.org/wiki/Hra_%C5%BEivota)).
- Pro model dravec–kořist se použije následující schéma:
    - je-li v okolí vlka (uvažuje se 4-okolí) ovce, dojde k zahubení ovce a vlk se může
      s pravděpodobností $p_1$ rozmnožit (nahradí ovci),
    - nenacházejí-li se v okolí vlka ovce, vlk umírá s pravděpodobností $p_2$,
    - je-li v okolí ovce prázdné políčko, může se na něj ovce rozmnožit s pravděpodobností
      $p_3$.

Automat ve cvičení (podle skriptu MATLAB k zadání): prostor $40 \times 40$ políček
obklopený okrajem, na začátku 240 ovcí rozmístěných náhodně a 49 vlků ve čtverci
$7 \times 7$ uprostřed, $p_1 = 0{,}5$, $p_2 = 0{,}4$, $p_3 = 0{,}2$, 600 iterací. V každé
iteraci se nejdřív postupně zpracují všichni vlci a potom všechny ovce, a to v pořadí po
sloupcích (jako funkce `find` v MATLABu). Změna se projeví ihned (ulovenou ovci další vlk
nevidí) a zvíře narozené v iteraci táhne až v další iteraci. Automat je náhodný; počáteční
stav generátoru náhodných čísel (`automaton.seed`) je v konfiguraci, takže výsledek se dá
zopakovat.

## Struktura cvičení

| Soubor | Obsah | Úkol |
|---|---|---|
| `main.py` | vstupní skript: načte konfiguraci a spustí fáze cvičení | – |
| `integrators.py` | vlastní integrátory s pevným krokem (Euler, RK2, RK4) a časová mřížka | nahradit vlastním souborem z cvičení 2 |
| `predator_prey/model.py` | pravé strany modelů, rovnovážné stavy, Jacobiho matice, stabilita | `lotka_volterra_rhs`, `equilibria`, `jacobian`, `three_species_rhs` |
| `predator_prey/automaton.py` | populační celulární automat | `wolves_step`, `sheep_step` |
| `predator_prey/solver.py` | simulace vlastním integrátorem a funkcí `solve_ivp` | – |
| `predator_prey/app.py` | fáze cvičení (výpisy, výpočty) | – |
| `predator_prey/plotting.py` | grafy, meze os | – |
| `predator_prey/output.py` | výstupy běhu: adresář `output/<experiment>/` a uložení konfigurace | – |
| `predator_prey/config.py` | načtení a kontrola konfigurace | – |
| `configs/base.yaml` | výchozí hodnoty podle zadání | – |
| `configs/experiment_*.yaml` | experimenty: přepisují jen vybrané hodnoty | – |
| `tests/` | testy (`python -m pytest`) | – |
| `output/` | grafy a konfigurace posledního běhu každého experimentu (vytváří `main.py`) | – |

Soubor `integrators.py` je ve všech cvičeních stejný. Nejdřív ho nahraďte svým souborem
`integrators.py` z cvičení 2 (zkopírujte celý soubor; obsahuje doplněné funkce
`euler_step`, `rk2_step` a `rk4_step`). V tomto cvičení se v něm nic nedoplňuje; bez
funkčního souboru skript u simulací vypíše hlášku `Úkol:`.

## Úkoly

Zadání úkolu 1: Proveďte diskrétní simulaci modelu dravec–kořist pomocí Eulerovy metody
a Rungeovy-Kuttovy metody 2. řádu (viz cvičení 2). Parametry modelu volte následovně:
$r = 0{,}4$, $a = 0{,}03$, $b = 0{,}1$, $s = 0{,}1$, $P(0) = 100$, $Q(0) = 10$.

1. **Rovnovážné stavy a stabilita.** Najděte rovnovážné stavy modelu dravec–kořist a určete
   jejich stabilitu (oddíly *Rovnovážný stav* a *Poznámka o stabilitě*). Výsledek ověřte
   symbolickým výpočtem: doplňte funkce `equilibria` (rovnovážné stavy, `sp.solve`)
   a `jacobian` (Jacobiho matice) v `predator_prey/model.py`. Fáze „Rovnovážné stavy
   a stabilita modelu dravec–kořist“ vypíše rovnovážné stavy, vlastní čísla Jacobiho
   matice v nich a stabilitu pro zadané parametry.
2. **Diskrétní simulace (úkol 1).** Doplňte pravou stranu modelu `lotka_volterra_rhs`
   v `predator_prey/model.py`. Fáze „Model dravec–kořist: srovnání numerických metod“
   simuluje model Eulerovou metodou, RK2 a RK4 vlastním integrátorem a funkcí `solve_ivp`,
   vypíše tabulku prvních hodnot, hodnoty v čase 200 let, největší odchylky od přesného
   řešení a největší rozdíly mezi metodami a vykreslí časové průběhy.
3. **Vliv časového kroku (úkol 1 a).** Pro jaké hodnoty časového kroku $\Delta t$ si budou
   průběhy získané pomocí jednotlivých metod odpovídat?

    | Experiment | Krok | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | 0,1 roku | výchozí nastavení; Eulerova metoda se od přesného řešení vzdaluje (spirála ve fázovém diagramu) |
    | `configs\experiment_step_0_01.yaml` | 0,01 roku | RK2 a RK4 splývají, Eulerova metoda se odchyluje méně |
    | `configs\experiment_step_0_5.yaml` | 0,5 roku | Eulerova metoda dává zápornou kořist |
    | `configs\experiment_step_1.yaml` | 1 rok | Eulerova metoda je nestabilní, RK2 se odchyluje, RK4 stále odpovídá přesnému řešení |
    | `configs\experiment_simulink_solver.yaml` | – | `solve_ivp` s největším krokem 0,01 roku (jako model v Simulinku); bez omezení kroku se fázová trajektorie řešení `solve_ivp` neuzavře |

4. **Vliv parametrů a počátečních podmínek (úkol 1 b).** Diskutujte vliv změny hodnot
   parametrů $r$ a $s$ a nastavení počátečních podmínek na chování modelu. Fáze „Vliv
   veličiny“ simuluje model (RK2, krok 0,01 roku) pro 10 hodnot jedné veličiny, vykreslí
   fázové diagramy do jednoho obrázku a vypíše rozsah hodnot $P$ a $Q$ a rovnovážný stav:

    | Experiment | Veličina | Hodnoty |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $r$ | 0,05 až 0,5 |
    | `configs\experiment_sweep_s.yaml` | $s$ | 0,05 až 0,5 |
    | `configs\experiment_sweep_P0.yaml` | $P(0)$ | 50 až 500 |
    | `configs\experiment_sweep_Q0.yaml` | $Q(0)$ | 10 až 100 |
    | `configs\experiment_sweep_a.yaml`, `configs\experiment_sweep_b.yaml` | $a$, $b$ | 0,01 až 0,2; 0,05 až 0,5 |

5. **Fázový a Cobweb diagram (úkol 1 c).** Zobrazte fázový diagram a Cobweb diagram pro obě
   metody. Fáze „Model dravec–kořist: srovnání numerických metod“ vykreslí fázový diagram
   všech metod s rovnovážným stavem a Cobweb diagramy kořisti a dravce.
6. **Trojdruhový model (úkol 2).** Proveďte simulaci trojdruhového modelu ve zvolené
   variantě: doplňte funkci `three_species_rhs` v `predator_prey/model.py` (obě varianty).
   Parametry modelů: $a = 0{,}005$, $b = 0{,}2$, $d = 5 \cdot 10^{-4}$, $e = 0{,}3$,
   $s = 0{,}1$, $[c = 100, K = 1500]$ nebo $[R = 30]$, počáteční podmínky $T(0) = 1000$,
   $P(0) = 100$ a $Q(0) = 10$. Simulované varianty se volí v konfiguraci
   (`three_species.variants`). Fáze „Trojdruhový model“ simuluje každou variantu, vypíše
   stav v čase 500 let, rovnovážné stavy a jejich stabilitu a vykreslí časové průběhy
   a všechny kombinace fázových diagramů (úkol 2 b).

    a) Diskutujte vliv změny hodnot parametrů $c$, $R$, $d$ a $e$ na konvergenci modelu do
    ustáleného stavu:

    | Experiment | Hodnota | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | zadání | tlumené kmity do rovnovážného stavu |
    | `configs\experiment_grass_R_60.yaml` | $R = 60$ | varianta a): poloha rovnovážného stavu a rychlost konvergence |
    | `configs\experiment_grazing_d_0_001.yaml` | $d = 10^{-3}$ | obě varianty |
    | `configs\experiment_efficiency_e_0_6.yaml` | $e = 0{,}6$ | obě varianty |
    | `configs\experiment_grass_c_200.yaml` | $c = 200$ | varianta b) |
    | `configs\experiment_simulink_initial.yaml` | $T(0) = 800$, $T(0) = 200$ | počáteční podmínky z modelu v Simulinku |

7. **Populační automat.** Doplňte tah vlků `wolves_step` a tah ovcí `sheep_step`
   v `predator_prey/automaton.py` podle schématu v oddílu *Celulární automaty*. Pro
   procházení zvířat použijte hotové funkce `cells_in_order` a `neighbours`. Fáze
   „Populační automat“ vypíše počty ovcí a vlků v průběhu simulace a vykreslí počáteční
   a koncový stav prostoru a časový průběh počtu ovcí a vlků:

    | Experiment | Hodnota | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | $p_1 = 0{,}5$, $p_2 = 0{,}4$, $p_3 = 0{,}2$ | vlci ve většině běhů vymřou a ovce zaplní prostor |
    | `configs\experiment_automaton_seed_7.yaml` | `seed: 7` | jiný průběh náhodného automatu se stejnými parametry; vybraný běh, ve kterém vlci přežijí (ze seedů 1–10 jen 7 a 9) |
    | `configs\experiment_automaton_p2_0_2.yaml` | $p_2 = 0{,}2$ | vlci zpravidla přežijí, počty ovcí a vlků kmitají, posunuté jako v modelu dravec–kořist |
    | `configs\experiment_automaton_p1_0_9.yaml` | $p_1 = 0{,}9$ | vlci pochytají ovce a potom vymřou |

    Další hodnoty lze nastavit vlastním souborem, který obsahuje jen přepisované klíče,
    například `configs\muj_experiment.yaml`:

    ```yaml
    automaton:
      p2: 0.3
      seed: 5
    sweep:
      parameter: s
      start: 0.05
      stop: 0.3
    ```

    Spuštění: `python main.py configs\muj_experiment.yaml`. Název souboru bez přípony je
    zároveň názvem adresáře výstupů v `output/`, smí proto obsahovat jen písmena bez
    diakritiky, číslice a znaky `_`, `-`, `.` a nesmí začínat tečkou; jiný název program
    odmítne hláškou `Chyba konfigurace`. Hodnoty, se kterými výpočet nefunguje (např. krok
    $h \le 0$, záporná počáteční populace nebo pravděpodobnost mimo interval 0 až 1),
    program odmítne hláškou `Chyba konfigurace`. Nekladné parametry modelů výpočet
    nezastaví, program na ně upozorní.

## Spuštění

Prostředí se vytvoří jednou v adresáři cvičení (Windows / PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Spuštění cvičení a testů z adresáře cvičení:

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python main.py configs\experiment_step_0_5.yaml
.venv\Scripts\python -m pytest
```

Grafy se zobrazí v okně a uloží se jako PNG do adresáře `output/<experiment>/`: bez
argumentu do `output/base/`, s experimentem `configs\experiment_step_0_5.yaml` do
`output/experiment_step_0_5/` (název souboru bez přípony). Do téhož adresáře se uloží
i `config.yaml`, tj. konfigurace, se kterou běh proběhl (základ sloučený s experimentem).
Každý běh grafy a konfiguraci přepíše. Ukládání vypíná `plotting.save: false`.

Meze os se určují z vykreslených průběhů. Výjimkou je průběh metody s pevným krokem
(Eulerova metoda, RK2, RK4), který diverguje: má neplatné hodnoty nebo překročí rozsah
přesného řešení (`solve_ivp` s malou tolerancí, v grafu se nevykresluje) o více než celou
jeho šířku. Ve fázovém a Cobweb diagramu se to posuzuje v obou osách. Nastává to u Eulerovy
metody s krokem 0,5 roku a 1 rok (`configs\experiment_step_0_5.yaml`,
`configs\experiment_step_1.yaml`). Takový průběh meze neurčuje, v grafu je oříznutý
a v legendě má poznámku „(mimo rozsah)“. Ostatní průběhy, ve fázovém diagramu celé smyčky,
leží v grafu celé; spirála Eulerovy metody s výchozím krokem 0,1 roku tuto mez nepřekročí.

## Kontrola

- Dokud úkol není doplněn, skript `main.py` vypíše hlášku začínající `Úkol:` a pokračuje
  dalšími fázemi. Fáze srovnání metod vypíše hlášku u každé metody, kterou integrátor
  ještě neumí, a vykreslí metody, které už fungují.
- `python -m pytest` označí testy nedoplněných úkolů jako `xfail` (očekávané selhání).
  Doplněný a správný úkol se projeví jako `XPASS`; chybné řešení jako `FAILED` s popisem
  rozdílu. Testy, které vyžadují integrátor i model, jsou v
  `tests/test_predator_prey_gate.py`; testy automatu v `tests/test_automaton.py`.
- Funkce `equilibria`, která vrací seznam n-tic místo seznamu slovníků (`sp.solve` bez
  `dict=True`), a funkce automatu, které mřížku nevrátí, ohlásí fáze hláškou `Úkol:`
  s návodem. Roste-li řešení `solve_ivp` nade všechny meze (typicky chybné znaménko
  v pravé straně modelu), výpočet se zastaví s upozorněním a fáze pokračuje.
- Správné výsledky pro výchozí nastavení:
    - rovnovážné stavy modelu dravec–kořist $P = 0$, $Q = 0$ (vlastní čísla $0{,}4$
      a $-0{,}1$, nestabilní) a $P = 33{,}33$, $Q = 13{,}33$ (vlastní čísla $\pm 0{,}2i$,
      neutrální),
    - krok 0,1 roku, hodnoty v čase 200 let: $P = 1{,}3253$, $Q = 13{,}2231$ (Euler),
      $P = 14{,}5597$, $Q = 6{,}6200$ (RK2) a $P = 14{,}5262$, $Q = 6{,}6232$ (RK4);
      největší odchylka od přesného řešení přibližně $144$ (Euler), $0{,}19$ (RK2)
      a $8{,}3 \cdot 10^{-6}$ (RK4),
    - trojdruhový model v čase 500 let: varianta a) $T = 602{,}78$, $P = 101{,}08$,
      $Q = 17{,}74$ (rovnovážný stav $600$, $100$, $18$, stabilní), varianta b)
      $T = 856{,}98$, $P = 100{,}10$, $Q = 25{,}71$ (rovnovážný stav $857{,}14$, $100$,
      $25{,}71$, stabilní; stav $T = K$, $P = Q = 0$ je nestabilní); RK4 s krokem 0,01 roku
      se od přesného řešení liší nejvýše o $6 \cdot 10^{-11}$,
    - automat (`seed: 1`): vlci vymřou a ovce zaplní celý prostor po 27. iteraci
      (`seed: 7`: po 600 iteracích 777 ovcí a 87 vlků). Výsledek automatu je náhodný;
      s $p_2 = 0{,}4$ vlci do 600. iterace vymřou přibližně ve 2/3 běhů, s $p_2 = 0{,}2$
      přibližně v 10 % běhů.
- `solve_ivp` počítá ve výchozím nastavení s tolerancemi funkce `ode45` (`rtol = 1e-3`,
  `atol = 1e-6`, `configs/base.yaml`). U modelu dravec–kořist se během 200 let odchýlí od
  přesného řešení až o 40 jedinců (fázový posun; `ode45` se stejnými tolerancemi v Octave
  až o 29 jedinců);
  s největším krokem 0,01 (`experiment_simulink_solver.yaml`) o méně než $10^{-6}$. Výpisy
  odchylek počítají přesné řešení s tolerancí `rtol = 2.3e-14`, `atol = 1e-13`.
- Skript vypisuje čísla s desetinnou tečkou (formát Pythonu), grafy s desetinnou čárkou.

## Zdroje

- Prezentace cvičení 3 předmětu BPC-MBE (Modely vícedruhových populací).
- Přednáška 3 (Matematické a počítačové modely) a přednáška 5 (Modely dvoudruhových
  populací) předmětu BPC-MBE.
- A. J. Lotka: *Elements of Physical Biology*, 1925
  ([archive.org](https://archive.org/details/elementsofphysic017171mbp)); V. Volterra:
  *Variazioni e fluttuazioni del numero d'individui in specie animali conviventi*, 1926
  (uvedeno v prezentaci, s. 6).
- Hra života ([Wikipedie](https://cs.wikipedia.org/wiki/Hra_%C5%BEivota); uvedeno
  v prezentaci, s. 14).
