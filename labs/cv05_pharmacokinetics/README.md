# Cvičení 5: Farmakokinetické modely

Cvičení se zabývá kompartmentovými modely, které popisují časový průběh koncentrace léčiva
v krevní plazmě: jednokompartmentovým modelem nitrožilního podání (injekce, infúze
a opakovaná infúze) a dvoukompartmentovým modelem nitrosvalového podání (sval → plazma).
Parametry modelů se určují z farmakokinetických údajů léčiv v souhrnu údajů o přípravku
(SPC) na stránkách Státního ústavu pro kontrolu léčiv (SÚKL). Modely se simulují vlastním
integrátorem z předchozích cvičení.

## Cíle cvičení

- Seznámit se s farmakokinetickými parametry (distribuční objem, clearance, biologický
  poločas eliminace, plocha pod křivkou) a s kompartmentovými modely.
- Zapsat jednokompartmentový model jako pravou stranu diferenciální rovnice, simulovat
  nitrožilní injekci (bolus) a infúzi vlastním integrátorem a porovnat výsledek
  s analytickým řešením a s funkcí `solve_ivp`.
- Sestavit model opakované infúze léčiva Meronem z údajů SPC, stanovit plochu pod křivkou
  po dávkovacích intervalech a modelovat výpadek funkce ledvin.
- Realizovat dvoukompartmentový model nitrosvalového podání Penicilinu G a nalézt
  rychlostní konstanty, které odpovídají tabulce koncentrací.
- Rozšiřující úkol: odhadnout parametry Batemanovy rovnice z naměřených koncentrací.

## Teorie

Výklad navazuje na přednášku 7 (Farmakokinetické modely) předmětu BPC-MBE.

### Opakování

- Matematický model jako nástroj k popsání reálného systému.
- Systémy diferenciálních nebo diferenčních rovnic; simulace jako nástroj k analýze modelu.
- Populační modely popisují časový vývoj populace: jednodruhové (Malthusův, logistický)
  a vícedruhové (dravec a kořist).

### Farmakokinetika

Farmakokinetika se zabývá studiem procesů resorpce, distribuce, metabolismu a exkrece
léčiv v organismu a vztahem těchto procesů k farmakologickým účinkům léčiv („co organismus
dělá s léčivem“). Pomocí farmakokinetických parametrů popisuje časový průběh koncentrace
léčiva (nebo léčivé látky) v jednotlivých částech těla (žaludek, plazma aj.).
Farmakokinetika a farmakodynamika („jakým způsobem léčivo působí na organismus“) jsou
části farmakologie.

![Zjednodušené schéma farmakokinetiky: cesty podání, absorpce a distribuce přes krevní plazmu a cesty eliminace](img/pk_schema.png)

Schéma: cesty podání léčiva (perorální nebo rektální, transdermální, nitrožilní i.v.,
nitrosvalové i.m., inhalační), absorpce a distribuce přes krevní plazmu a eliminace
(játra, ledviny, plíce). Zjednodušené schéma vytvořené skriptem `img/make_figures.py`
podle schématu prezentace cvičení.

### Farmakokinetické parametry

- **Primární:** distribuční objem $V_d$ a clearance $CL$.
- **Sekundární (odvozené):** biologický poločas eliminace $t_{1/2}$, plocha pod křivkou
  $AUC$, relativní biologická dostupnost $F$ a další.

### Distribuční objem

$$V_d = \frac{M}{c_p}$$

Distribuční objem je hypotetický objem, ve kterém by byla koncentrace léčiva stejná jako
v krevní plazmě. Popisuje vztah mezi množstvím léčiva v organismu $M$ [mg] a jeho
koncentrací v krevní plazmě $c_p$ [mg·l⁻¹]; jednotkou $V_d$ je l nebo l·kg⁻¹.

Distribuční objem je typická veličina jednotlivých léčiv a uvádí se v informacích
o léčivu:

- **Malý** distribuční objem: léčivo je hlavně v krvi (plazmě); na začátku podávání je
  nutná titrace, tj. postupné zvyšování dávek. Příkladem je heparin (0,05 l·kg⁻¹).
- **Velký** distribuční objem: léčivo je v krvi (plazmě), ale proniká také mimo cévní
  řečiště; na začátku podávání je nutná nárazová (úvodní) dávka $M_D = V_d \cdot c_p$.
  Příkladem je barvivo chinakrin, metotrexát nebo erytromycinová antibiotika
  (> 0,6 l·kg⁻¹).

### Celková clearance

$$CL = \frac{v_e}{c_p} = k_e \cdot V_d$$

Clearance popisuje rychlost eliminace léčiva z organismu: udává objem plazmy, který se
od léčiva očistí za jednotku času. Zahrnuje metabolismus látky i exkreci léčiva
z organismu (zpravidla játry a ledvinami). Je typická pro jednotlivá léčiva a závisí také
na vlastnostech organismu (věk, funkce ledvin a jater, další onemocnění). $v_e$ je
rychlost eliminace léčiva z organismu [mg·min⁻¹] nebo [mg·min⁻¹·kg⁻¹]; jednotkou $CL$ je
ml·min⁻¹ nebo ml·min⁻¹·kg⁻¹. V SPC se clearance obvykle uvádí v ml·min⁻¹, rychlostní
konstanta eliminace $k_e$ v h⁻¹; před výpočtem $k_e = CL/V_d$ je proto nutné převést
clearance na l·h⁻¹ ($1$ ml·min⁻¹ $= 60/1000$ l·h⁻¹).

### Další farmakokinetické parametry

- **Biologický poločas eliminace** je čas, za který koncentrace léčiva klesne na
  polovinu. Při kinetice prvního řádu (exponenciální pokles koncentrace) platí

    $$t_{1/2} = \frac{\ln 2}{k_e} = \frac{\ln 2 \cdot V_d}{CL}, \qquad \ln 2 \doteq 0{,}693.$$

- **Biologická dostupnost** $F$ udává, jaká část podaného léčiva se dostane do krevního
  oběhu (plazmy); uvádí se v procentech.
- **Plocha pod křivkou** $AUC$ je integrál koncentrace léčivé látky v čase; slouží
  k určení biologické dostupnosti. Po jedné nitrožilní dávce $D$ platí
  $AUC_{0-\infty} = D/CL$. Při opakovaném podávání se $AUC$ počítá po dávkovacích
  intervalech $[k\tau;\ (k+1)\tau]$ (přednáška 7); v ustáleném stavu se $AUC$ jednoho
  intervalu rovná $AUC_{0-\infty}$ jedné dávky.

### Kompartmentové modely

Kompartment je idealizovaný blok, který modeluje určitý systém (např. krevní oběh, části
trávicího systému). Kompartment má vstup a výstup ve formě rychlostních konstant. Stavová
(sledovaná) veličina je v celém kompartmentu rozložena homogenně (zjednodušení). Stavovou
veličinou farmakokinetických modelů je hmotnost léčiva, resp. jeho koncentrace. Model se
popisuje diferenciálními rovnicemi.

### Jednokompartmentový model

Jednokompartmentový model popisuje nitrožilní podání: nitrožilní injekci (bolus) nebo
infúzi. Řídí se kinetikou 1. řádu (monoexponenciální charakter křivek).

- **Infúze:** do organismu se za jednotku času dodává konstantní množství léčiva;
  koncentrace exponenciálně konverguje ke konstantní hodnotě.
- **Nitrožilní injekce (bolus):** jednorázová aplikace léčiva do organismu v krátkém
  čase; eliminace léčiva je exponenciální.
- **Opakovaná injekce nebo infúze:** pravidelné dávkování léčiva; vstupem do systému je
  časový průběh přívodu.

![Jednokompartmentový model: přívod k0, kompartment s množstvím M, eliminace ke·M](img/one_compartment.png)

$$\frac{dM(t)}{dt} = k_0 - k_e \cdot M(t)$$

- nitrožilní injekce (bolus): $k_0 = 0$, $M(0) = M_0$,
- infúze: $k_0 = \text{konst.}$, $M(0) = 0$,
- opakovaná infúze: $k_0 = f(t)$, $M(0) = 0$.

Vydělením distribučním objemem $V_d$ vznikne rovnice pro koncentraci:

$$\frac{dc(t)}{dt} = \frac{k_0}{V_d} - k_e \cdot c(t)$$

Z jednotek je zřejmé, že rychlost přívodu $k_0$ určuje přírůstek stavové proměnné za čas
(mg·h⁻¹, popř. jiná jednotka hmotnosti) a $k_e$ má jednotku h⁻¹. V programu se přívod
značí $u = k_0/V_d$ [mg·l⁻¹·h⁻¹].

### Opakovaná infúze

Při opakované infúzi se dávka $D$ podává infúzí po dobu $t_{inf}$ každých $\tau$ hodin
(dávkovací interval). Přívod je obdélníkový pulz (v Simulinku blok Pulse Generator):

$$u(t) = \begin{cases} \dfrac{D}{V_d \cdot t_{inf}}, & (t \bmod \tau) < t_{inf}, \\[1ex] 0, & \text{jinak}. \end{cases}$$

Během infúze se koncentrace řídí rovnicí infúze, mezi infúzemi rovnicí bolusu
(s počáteční hodnotou z konce infúze). Není-li léčivo do další dávky eliminováno,
koncentrace se zvyšuje (kumuluje), až dosáhne ustáleného stavu, v němž kmitá mezi
hodnotami

$$c_{max,ss} = \frac{u}{k_e} \cdot \frac{1 - e^{-k_e t_{inf}}}{1 - e^{-k_e \tau}}, \qquad
c_{min,ss} = c_{max,ss} \cdot e^{-k_e (\tau - t_{inf})}.$$

Kumulační faktor $R = 1/(1 - e^{-k_e \tau})$ udává, kolikrát je maximum v ustáleném
stavu vyšší než maximum po první dávce.

Přívod $u(t)$ je po částech konstantní a v okamžicích začátku a konce infúze se mění
skokem. Integrátor s pevným krokem, jehož krok skok přívodu přechází, ztrácí řád
přesnosti (mezivýpočty jednoho kroku používají různé hodnoty přívodu). Program proto integruje
po úsecích mezi hranami dávkování: v každém úseku je přívod konstantní a pravá strana
hladká (nastavení `solver.split` a `reference.split`).

### Dvoukompartmentový model nitrosvalového podání

Dvoukompartmentový model slouží k modelování složitějších jevů, např. perorálního nebo
nitrosvalového (intramuskulárního) podání. Model tvoří soustava dvou diferenciálních
rovnic a výsledný průběh je dán součtem dvou exponenciál. Nitrosvalová injekce se
modeluje nenulovou počáteční podmínkou svalového kompartmentu. Model má dvě rychlostní
konstanty: přestup látky ze svalu do plazmy $k_{12}$ a eliminaci z plazmy (ledvinami)
$k_e$. Výpočet konstant není jednoduchý: výsledná křivka závisí nejen na jejich
hodnotách, ale také na jejich poměru.

![Model sval → plazma: přestup k12·Msv ze svalu do plazmy, eliminace ke·Mpl](img/im_model.png)

$$\frac{dM_{sv}(t)}{dt} = -k_{12} \cdot M_{sv}(t)$$

$$\frac{dM_{pl}(t)}{dt} = k_{12} \cdot M_{sv}(t) - k_e \cdot M_{pl}(t)$$

Počáteční podmínka je $M_{sv}(0) = M$ (dávka do svalu), $M_{pl}(0) = 0$. Vydělením obou
rovnic distribučním objemem $V_d$ vzniknou rovnice pro koncentrace
$c_{sv} = M_{sv}/V_d$ a $c_{pl} = M_{pl}/V_d$ se stejnými konstantami. Obě rychlostní
konstanty mají jednotku h⁻¹. Model v Simulinku i program počítají s koncentracemi;
$c_{sv}$ je množství léčiva ve svalu vztažené k distribučnímu objemu.

### Analytická řešení

- Jednokompartmentový model, nitrožilní injekce (bolus):

    $$c_b(t) = c_0 \cdot e^{-k_e t} = \frac{M_0}{V_d} \cdot e^{-k_e t}$$

- infúze:

    $$c_i(t) = \frac{k_0}{k_e \cdot V_d} \left(1 - e^{-k_e t}\right)$$

- opakovaná infúze se řídí předchozími rovnicemi: během aplikace léčiva jako infúze, bez
  aplikace léčiva jako bolus (oddíl *Opakovaná infúze*).
- Řešením dvoukompartmentového modelu je tzv. Batemanova rovnice
  ([odkaz](https://en.wikipedia.org/wiki/Bateman_equation)):

    $$c_{pl}(t) = \frac{k_{12}}{k_e - k_{12}} \cdot \frac{M_{sv}(0)}{V_d} \left(e^{-k_{12} t} - e^{-k_e t}\right)$$

    Pro $k_{12} = k_e = k$ má rovnice ve zlomku nulu ve jmenovateli; limitní tvar je
    $c_{pl}(t) = c_0 \cdot k t \cdot e^{-k t}$, kde $c_0 = M_{sv}(0)/V_d$. Koncentrace
    v plazmě dosáhne maxima v čase $t_{max} = \ln(k_{12}/k_e)/(k_{12} - k_e)$
    (pro $k_{12} = k_e = k$ je $t_{max} = 1/k$).

    Batemanova rovnice je symetrická: záměna $k_{12} \leftrightarrow k_e$ spolu se
    změnou distribučního objemu na $V_d \cdot k_e/k_{12}$ dá tutéž křivku (tzv.
    flip-flop). Z koncentrací v plazmě proto nelze rozhodnout, která konstanta patří
    absorpci a která eliminaci; jednoznačně určená je jen clearance
    $CL = k_e \cdot V_d = D/AUC$.

### Penicilin G

Údaje k zadání 6 (prezentace cvičení, s. 17):

- nitrosvalové podání,
- distribuční objem 0,3–0,4 l·kg⁻¹ (model v Simulinku: 0,35 l·kg⁻¹, hmotnost 80 kg),
- maximální koncentrace v plazmě nastává v čase 15–30 minut po aplikaci,
- biologický poločas eliminace 0,70–0,85 h (upraveno, viz níže; v originálu
  0,45–0,65 h),
- dávka $1 \cdot 10^6$ m.j. (milion mezinárodních jednotek; odpovídá přibližně 0,6 g
  benzylpenicilinu, resp. jeho soli, viz níže),
- konstanty $k_{12}$ a $k_e$ se volí experimentálně tak, aby průběh koncentrace v plazmě
  odpovídal uvedeným časům a koncentracím v tabulce.

| Dávka | 0,5 h | 1 h | 4 h | 6 h | 8 h |
|---|---|---|---|---|---|
| $1 \cdot 10^6$ m.j. | 20–28 | 18–24 | 1,5–3 | 0,2–0,6 | 0,05–0,07 |

Koncentrace v plazmě jsou v m.j.·ml⁻¹.

Úpravy zadání (rozhodnutí vyučujícího D80):

- **Koncentrace v 8 h** je upravena z 0,08–0,11 na 0,05–0,07 m.j.·ml⁻¹ a **poločas
  eliminace** z 0,45–0,65 h na 0,70–0,85 h. S původními hodnotami nemá zadání řešení:
  při distribučním objemu 28 l splní tabulku jen konstanty s poločasem eliminace
  $\ln 2/k_e \ge 0{,}85$ h, tedy mimo původní rozmezí. SPC přípravku Penicilin G draselná
  sůl BBP (bod 5.2) uvádí „Biologický poločas v plazmě je přibližně 0,4 - 0,65 h“, ale
  koncentrace po nitrožilní injekci 3000 mg ze stejného bodu (400, 273, 45 a 3,0 μg/ml
  za 5 min, 10 min, 1 h a 4 h) odpovídají terminálnímu poločasu přibližně 0,77 h.
- **Převod jednotek:** podle prezentace odpovídá $10^6$ m.j. 1 g Penicilinu. SPC uvádějí
  „Jedna injekční lahvička obsahuje 1 MIU draselné soli benzylpenicilinu, ekvivalentní
  0,561 g benzylpenicilinu ve formě 627 mg draselné soli benzylpenicilinu“ (Penicilin G
  draselná sůl BBP, bod 2) a „1 milion IU (1 MIU) benzylpenicilinu odpovídá 598,9 mg
  sodné soli benzylpenicilinu“ (Benzylpenicillin sodium Kabi, bod 4.2). Model počítá
  přímo v m.j., převod na gramy výsledek neovlivní.

### Léčiva v experimentech

Experimenty cvičení používají údaje ze SPC léčiv registrovaných v ČR. Odkazy vedou na
detail přípravku v databázi SÚKL a na plný text SPC (PDF), kde lze dohledat i další
údaje (léčivá látka, indikace, dávkování, nežádoucí účinky). SPC se reviduje; údaje
v cvičení odpovídají stavu k uvedenému datu revize.

| Přípravek (léčivá látka) | Držitel rozhodnutí o registraci | Reg. č. | Revize SPC | Detail | SPC | Použité údaje |
|---|---|---|---|---|---|---|
| Meronem 1 g (meropenem) | Pfizer, spol. s r.o. | 15/770/95-B/C | 5. 11. 2026 | [SÚKL 0225457](https://prehledy.sukl.cz/prehled_leciv.html#/leciva/0225457) | [PDF](https://prehledy.sukl.cz/dlp/v1/dokumenty/0225457/spc) | 4.2, 5.2 |
| Penicilin G draselná sůl BBP 1 MIU (benzylpenicilin) | BB Pharma a.s. | 15/156/69-A/C | 18. 8. 2023 | [SÚKL 0245196](https://prehledy.sukl.cz/prehled_leciv.html#/leciva/0245196) | [PDF](https://prehledy.sukl.cz/dlp/v1/dokumenty/0245196/spc) | 2, 5.2 |
| Benzylpenicillin sodium Kabi 1 MIU (benzylpenicilin) | Fresenius Kabi s.r.o. | 15/350/22-C | 16. 9. 2025 | [SÚKL 0269709](https://prehledy.sukl.cz/prehled_leciv.html#/leciva/0269709) | [PDF](https://prehledy.sukl.cz/dlp/v1/dokumenty/0269709/spc) | 4.2 |
| Vulmizolin 1,0 g (cefazolin) | BB Pharma a.s. | 15/034/85-S/C | 9. 6. 2026 | [SÚKL 0201969](https://prehledy.sukl.cz/prehled_leciv.html#/leciva/0201969) | [PDF](https://prehledy.sukl.cz/dlp/v1/dokumenty/0201969/spc) | 5.2 |
| Syntophyllin 24 mg/ml (aminofylin) | BB Pharma a.s. | 14/770/92-S/C | 17. 9. 2021 | [SÚKL 0000610](https://prehledy.sukl.cz/prehled_leciv.html#/leciva/0000610) | [PDF](https://prehledy.sukl.cz/dlp/v1/dokumenty/0000610/spc) | 2, 4.2, 5.2 |
| Euphyllin CR N 200 mg (teofylin) | pharmaand GmbH | 14/079/99-C | 13. 8. 2025 | [SÚKL 0253478](https://prehledy.sukl.cz/prehled_leciv.html#/leciva/0253478) | [PDF](https://prehledy.sukl.cz/dlp/v1/dokumenty/0253478/spc) | 5.2 |

**Meronem (meropenem), SPC bod 5.2:** „Průměrný plazmatický poločas u zdravých jedinců
je přibližně 1 hodina, průměrný distribuční objem je přibližně 0,25 l/kg (11-27 l)
a průměrná clearance je 287 ml/min při dávce 250 mg a klesá na 205 ml/min při dávce 2 g.
Po podání dávek 500, 1000 a 2000 mg jako infuze po dobu 30 minut jsou průměrné hodnoty
Cmax asi 23, 49 a 115 μg/ml, odpovídající hodnoty AUC jsou 39,3; 62,3 a 153 μg.h/ml.“
A dále: „U pacientů se středně těžkou poruchou se AUC zvyšuje 2,4x (CrCl 33-74 ml/min),
5x u těžké poruchy funkce (CrCL 4-23 ml/min) a 10x u hemodialyzovaných pacientů
(CrCL < 2 ml/min) ve srovnání se zdravými jedinci (CrCL > 80 ml/min).“

**Meronem, SPC bod 4.2:** dávka podaná každých 8 hodin je 500 mg nebo 1 g podle typu
infekce, u bronchopulmonální infekce u cystické fibrózy a akutní bakteriální meningitidy
2 g; „Meronem se obvykle podává jako intravenózní infuze po dobu asi 15 až 30 minut“.
Úprava dávkování při poruše funkce ledvin (tabulka bodu 4.2, dávka na základě jednotkové
dávky 500 mg nebo 1 g nebo 2 g):

| Clearance kreatininu (ml/min) | Dávka | Frekvence |
|---|---|---|
| 26–50 | jedna jednotková dávka | každých 12 hodin |
| 10–25 | polovina jednotkové dávky | každých 12 hodin |
| < 10 | polovina jednotkové dávky | každých 24 hodin |

**Vulmizolin (cefazolin), SPC bod 5.2:** „Maximální sérové koncentrace jsou dosaženy asi
za hodinu po intramuskulárním podání.“ Koncentrace v séru (μg/ml) po nitrosvalovém podání
1 g: 60,1 (0,5 h), 63,8 (1 h), 54,3 (2 h), 29,3 (4 h), 13,2 (6 h) a 7,1 (8 h); „biologický
poločas je zhruba 1,5 hodiny po i.v. podání, 2 hodiny po i.m. podání“; „Distribuční objem
je 10-12 l.“

**Syntophyllin (aminofylin), SPC:** „1 ampule (10 ml) obsahuje aminophyllinum 240 mg
(tj. theophyllinum 205,7 mg …)“ (bod 2; podíl teofylinu $S = 205{,}7/240 = 0{,}857$);
„Úvodní dávka je 6 mg/ kg tělesné hmotnosti přípravku Syntophyllin, pomalou intravenózní
injekcí“ a tabulka „Udržovací dávka aminofylinu mg/kg tělesné hmotnosti“: dospělí
nekuřáci 0,7 (1–12 h) a 0,5 (> 12 h), dospělí kuřáci 1 a 0,8 (bod 4.2); „Distribuční
objem theofylinu je průměrně 0,45 l/kg.“ a terapeutické koncentrace „hladiny theofylinu
10-20 mg/l“ (bod 5.2). Záhlaví tabulky udržovacích dávek neuvádí jednotku času; cvičení
hodnoty vykládá jako rychlost infúze v mg·kg⁻¹·h⁻¹ (stejně jako „1 až 1,5 mg/kg/h“
u novorozenců v témže bodu).

**Euphyllin CR N (teofylin), SPC bod 5.2:** „Poločas rozpadu theophyllinu značně kolísá:
7 - 9 hod u dospělých astmatiků nekuřáků bez přítomnosti současného onemocnění, 4 - 5 hod
u kuřáků“. Cvičení používá střední hodnoty 8 h a 4,5 h.

### Spojitá simulace v Simulinku

V originálním zadání se modely realizují v nástavbě Simulink. Model jednokompartmentového
podání obsahuje tři části (zesílení jsou v jednotkách h, mg, l):

```text
  Infuse:            Constant (1) ──▶ (+) Sum ──▶ Integrator (0) ──┬──▶ c(t)
                                      (−) Sum ◀── Gain (1) ◀───────┘
  Bolus:             Constant1 (0) ──▶ (+) Sum1 ──▶ Integrator1 (1) ──┬──▶ c(t)
                                       (−) Sum1 ◀── Gain1 (1) ◀───────┘
  Opakovaná infuse:  Pulse Generator ──▶ (+) Sum2 ──▶ Integrator2 (0) ──┬──▶ c(t) ──▶ Integrator3 ──▶ Display
                                         (−) Sum2 ◀── Gain2 (0,615) ◀───┘
```

Blok Pulse Generator má amplitudu $2000/20 = 100$ mg·l⁻¹·h⁻¹, periodu 8 h a šířku
pulzu $(0{,}5/8) \cdot 100$ % periody, tj. 0,5 h. Poznámka v modelu uvádí
$V_d = 0{,}25$ l·kg⁻¹ (80 kg, 20 l), $CL = 205$ ml·min⁻¹ $= 12{,}3$ l·h⁻¹,
$k_e = CL/V_d = 0{,}615$ h⁻¹ a infúzi 0,5 h á 8 h. Integrator3 integruje koncentraci;
blok Display s popisem „Integrace po jednu periodu (t=8 hod)“ zobrazí na konci simulace
(56 h) plochu pod křivkou za celou simulaci 0–56 h. Řešič má proměnný krok
(VariableStepAuto), relativní toleranci $10^{-3}$, největší krok 0,01 h a konec
simulace 56 h.

Model nitrosvalového podání obsahuje dva integrátory (koncentrace ve svalu s počáteční
podmínkou $10^6/(0{,}35 \cdot 80 \cdot 1000) = 35{,}71$ m.j.·ml⁻¹ a koncentrace
v plazmě s počáteční podmínkou 0) a zesílení $-k_{12} = -3{,}776$ a $-k_e = -0{,}76$ h⁻¹.
Podle poznámky v modelu jsou parametry „stanoveny empiricky“ (komentáře u bloků Gain
uvádějí rozsahy, ve kterých se hodnoty zkoušely). Řešič je
ode45 s relativní tolerancí $10^{-3}$, největším krokem 0,01 h a koncem simulace 8 h.

V tomto cvičení se Simulink nepoužívá. Roli blokového schématu plní pravá strana modelu,
roli integrátoru vlastní integrátor `integrators.py` (Rungeova-Kuttova metoda 4. řádu
s krokem 0,01 h) a pro srovnání funkce `solve_ivp` z knihovny SciPy (metoda RK45, obdoba
funkce `ode45`, s největším krokem 0,01 h jako model v Simulinku). Omezení největšího
kroku je nutné: mezi dávkami koncentrace klesá pomalu a řešič s proměnným krokem by bez
omezení volil dlouhé kroky a krátké infúze přeskočil
(experiment `configs\experiment_reference_no_max_step.yaml`).

## Struktura cvičení

| Soubor | Obsah | Úkol |
|---|---|---|
| `main.py` | vstupní skript: načte konfiguraci a spustí fáze cvičení | – |
| `integrators.py` | vlastní integrátory s pevným krokem (Euler, RK2, RK4) a časová mřížka | nahradit vlastním souborem z cvičení 4 |
| `pharmacokinetics/model.py` | pravé strany modelů, analytická řešení, převod clearance, poločas, přívod opakované infúze, AUC, Batemanova rovnice | `one_compartment_rhs`, `bolus_concentration`, `infusion_concentration`, `elimination_constant`, `half_life`, `dosing_rate`, `auc_intervals`, `im_rhs`, `bateman_concentration`, `peak_time`; rozšiřující: `fit_parameters` |
| `pharmacokinetics/solver.py` | simulace vlastním integrátorem a funkcí `solve_ivp` po úsecích mezi hranami dávkování, přesné řešení po úsecích | – |
| `pharmacokinetics/app.py` | fáze cvičení (výpisy, výpočty) | – |
| `pharmacokinetics/plotting.py` | grafy | – |
| `pharmacokinetics/output.py` | výstupy běhu: adresář `output/<experiment>/` a uložení konfigurace | – |
| `pharmacokinetics/config.py` | načtení a kontrola konfigurace | – |
| `configs/base.yaml` | výchozí hodnoty (normované hodnoty modelu v Simulinku, Penicilin G) | – |
| `configs/experiment_*.yaml` | experimenty: konkrétní léčiva a nastavení výpočtu; přepisují jen vybrané hodnoty | – |
| `img/` | obrázky README a skript `make_figures.py`, který je vytvořil | – |
| `tests/` | testy (`python -m pytest`) | – |
| `output/` | grafy a konfigurace posledního běhu každého experimentu (vytváří `main.py`) | – |

Soubor `integrators.py` je ve všech cvičeních stejný. Nejdřív ho nahraďte svým souborem
`integrators.py` z cvičení 4 (zkopírujte celý soubor; obsahuje doplněné funkce
`euler_step`, `rk2_step` a `rk4_step`). V tomto cvičení se v něm nic nedoplňuje; bez
funkčního souboru skript u simulací vypíše hlášku `Úkol:`.

Základní konfigurace `configs/base.yaml` má normované hodnoty modelu v Simulinku
($k_e = 1$ h⁻¹, $c(0) = 1$ mg·l⁻¹, $k_0/V_d = 1$ mg·l⁻¹·h⁻¹), které ukazují základní
průběhy. Konkrétní léčiva jsou experimenty (soubory `configs\experiment_<léčivo>.yaml`).

## Úkoly

Úkoly 1–7 jsou povinné. Úkol 8 je **rozšiřující (nepovinný)**: dokud není doplněný, skript
u něj vypíše hlášku `Úkol:` a povinné fáze proběhnou beze změny; jeho testy `pytest`
označí jako `xfail`.

U úkolů jsou tabulky experimentů (soubory `configs\experiment_*.yaml`). Experimenty lze
kombinovat (např. `python main.py configs\experiment_meronem_1g.yaml configs\experiment_no_split.yaml`;
pozdější soubor přepíše dřívější). Další hodnoty lze nastavit vlastním souborem, který
obsahuje jen přepisované klíče, například `configs\muj_experiment.yaml`:

```yaml
intramuscular:
  k12: 3.0
  ke: 0.9
```

Spuštění: `python main.py configs\muj_experiment.yaml`. Název souboru bez přípony je
zároveň názvem adresáře výstupů v `output/`, smí proto obsahovat jen písmena bez
diakritiky, číslice a znaky `_`, `-`, `.` a nesmí začínat tečkou. Jiný název souboru
a hodnoty, se kterými výpočet nefunguje (např. krok $h \le 0$, nekladná dávka, rychlostní
konstanta nebo distribuční objem, doba infúze delší než dávkovací interval, zadaná
clearance i rychlostní konstanta eliminace zároveň), program odmítne hláškou
`Chyba konfigurace`. Na hodnoty, se kterými výpočet funguje, ale které se pravděpodobně
liší od záměru (např. $k_{12} = k_e$, krok, který nedělí hrany dávkování při integraci
bez dělení na úseky), program upozorní.

Zadání 1: Seznamte se s farmakokinetickými modely.

1. **Jednokompartmentový model (zadání 1, 2).** Doplňte pravou stranu
   jednokompartmentového modelu `one_compartment_rhs` v `pharmacokinetics/model.py`
   (oddíl *Jednokompartmentový model*; přívod $u = k_0/V_d$ dostává funkce parametrem).
   Fáze „Jednokompartmentový model: nitrožilní injekce (bolus) a infúze“ simuluje obě
   varianty vlastním integrátorem a funkcí `solve_ivp`, vypíše největší odchylku od
   přesného řešení a vykreslí průběhy koncentrace:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | normované hodnoty, RK4, krok 0,01 h | bolus: exponenciální pokles; infúze: exponenciální přiblížení k ustálené hodnotě $u/k_e$ |
    | `configs\experiment_method_euler.yaml` | Euler, krok 0,01 h | odchylka od přesného řešení o několik řádů větší než u RK4 |

2. **Analytická řešení (zadání 2).** Doplňte analytické řešení po nitrožilní injekci
   `bolus_concentration` a při konstantní infúzi `infusion_concentration`
   v `pharmacokinetics/model.py` (oddíl *Analytická řešení*). Fáze vykreslí analytické
   řešení do grafu simulace a vypíše $c(1\ \text{h})$. Z analytického řešení odvoďte,
   za jakou dobu dosáhne infúze 95 % ustálené hodnoty; fáze tento čas vypíše z doplněné
   funkce `infusion_concentration` pro porovnání.

    Kombinací nitrožilní injekce a infúze lze dosáhnout terapeutické koncentrace téměř
    okamžitě: úvodní (nárazová) dávka nastaví koncentraci, udržovací infúze ji udrží
    (oddíl *Distribuční objem*). Fáze „Úvodní dávka a udržovací infúze“ to ukazuje na
    teofylinu podávaném nitrožilně jako aminofylin (Syntophyllin; oddíl *Léčiva
    v experimentech*): úvodní dávka 6 mg·kg⁻¹ v čase 0, udržovací infúze 0,7 mg·kg⁻¹·h⁻¹
    do 12 h a 0,5 mg·kg⁻¹·h⁻¹ dále (nekuřák). Koncentrace po úvodní dávce je
    $c(0) = S \cdot D/V_d$, přívod $u = S \cdot r/V_d$, kde $S = 0{,}857$ je podíl teofylinu
    v aminofylinu a $r$ rychlost infúze. Fáze vypíše koncentrace v časech 1, 12, 24, 48
    a 72 h a podíl času v terapeutickém rozmezí 10–20 mg·l⁻¹. Porovnejte nekuřáka
    a kuřáka a vysvětlete, proč kuřák potřebuje vyšší udržovací dávku:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | `configs\experiment_theophylline.yaml` | dospělý nekuřák, $t_{1/2} = 8$ h | koncentrace leží po celou dobu v terapeutickém rozmezí |
    | `configs\experiment_theophylline_smoker.yaml` | dospělý kuřák, $t_{1/2} = 4{,}5$ h, infúze 1 a 0,8 mg·kg⁻¹·h⁻¹ | po snížení infúze ve 12 h koncentrace klesá a v čase 31,9 h klesne pod dolní mez rozmezí (ustálená hodnota $u/k_e = 9{,}89$ mg·l⁻¹) |

3. **Parametry léčiva Meronem (zadání 3).** V databázi léčiv SÚKL (oddíl *Léčiva
   v experimentech*) najděte farmakokinetické parametry léčiva Meronem v SPC (bod 5.2).
   Doplňte funkci `elimination_constant`, která převede clearance z ml·min⁻¹ na l·h⁻¹
   a vrátí $k_e = CL/V_d$ [h⁻¹], a funkci `half_life` ($t_{1/2} = \ln 2/k_e$)
   v `pharmacokinetics/model.py`. Fáze „Opakovaná infúze“ vypíše $V_d$, $k_e$ a $t_{1/2}$.
   Porovnejte poločas modelu s hodnotou v SPC.

    Model v Simulinku má clearance 205 ml·min⁻¹. Podle SPC (bod 5.2) jde o průměrnou
    clearance při dávce 2 g; při dávce 250 mg je 287 ml·min⁻¹. Model proto pro dávku 1 g
    clearance podhodnocuje: poločas modelu je 1,13 h (SPC: přibližně 1 hodina) a $AUC$
    jedné dávky $81{,}3$ mg·h·l⁻¹ (SPC: 62,3 μg·h·ml⁻¹ po 1000 mg).

4. **Opakovaná infúze (zadání 4).** Podle SPC sestavte model chování léčiva Meronem
   v organismu: dávka 1 g infúzí po dobu 30 min každých 8 h (SPC bod 4.2). Doplňte funkci
   `dosing_rate` v `pharmacokinetics/model.py`: rychlost přívodu $u(t)$ při opakované
   infúzi (oddíl *Opakovaná infúze*; obdoba bloku Pulse Generator). Fáze „Opakovaná
   infúze“ simuluje model vlastním integrátorem a funkcí `solve_ivp` (obojí po úsecích mezi
   hranami dávkování), vypíše maximum po první dávce, koncentraci před druhou dávkou,
   ustálený stav a kumulační faktor a vykreslí koncentraci a přívod. Simulací ověřte
   správnost modelu: porovnejte maximum koncentrace s hodnotou $C_{max}$ v SPC a ověřte
   tvrzení SPC „Při podávání opakovaných dávek po 8 hodinách nedochází u jedinců
   s normální funkcí ledvin ke kumulaci meropenemu.“:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | normované hodnoty: přívod 1 mg·l⁻¹·h⁻¹ po dobu 0,5 h á 8 h | léčivo se do další dávky téměř úplně eliminuje |
    | `configs\experiment_meronem_1g.yaml` | Meronem 1 g á 8 h (parametry modelu v Simulinku) | $c_{max} = 43{,}0$ mg·l⁻¹ (SPC: 49 μg/ml); kumulační faktor $R \doteq 1{,}007$ |
    | `configs\experiment_meronem_2g.yaml` | Meronem 2 g á 8 h (SPC bod 4.2: meningitida, cystická fibróza) | dvojnásobné koncentrace (model je lineární); $c_{max} = 86{,}1$ mg·l⁻¹ (SPC: 115 μg/ml) |
    | `configs\experiment_short_interval.yaml` | normované hodnoty, dávkovací interval 1 h | kumulace: $R = 1{,}58$, koncentrace v ustáleném stavu kmitá mezi 0,38 a 0,62 mg·l⁻¹ |
    | `configs\experiment_no_split.yaml` | integrace bez dělení na úseky | vlastní integrátor i `solve_ivp` přes skok přívodu ztrácejí přesnost (s léčivem Meronem odchylka $0{,}17$ mg·l⁻¹ místo $4 \cdot 10^{-10}$ mg·l⁻¹) |
    | `configs\experiment_reference_no_max_step.yaml` | `solve_ivp` bez omezení kroku a bez dělení (ukázka, proč je omezení nutné) | s léčivem Meronem řešič přeskočí infúze, odchylka až $41{,}5$ mg·l⁻¹ |

    Poslední dva experimenty spusťte i v kombinaci s experimentem
    `configs\experiment_meronem_1g.yaml` (uveden jako první).

5. **Plocha pod křivkou a výpadek funkce ledvin (zadání 4, 5).** Doplňte funkci
   `auc_intervals` v `pharmacokinetics/model.py`: plochu pod křivkou lichoběžníkovou
   metodou zvlášť pro každý celý dávkovací interval. Fáze „Opakovaná infúze“ vypíše $AUC$
   po intervalech, celkem a přesné hodnoty z bilance látky (integrál přívodu minus změna
   koncentrace, dělený $k_e$). Porovnejte $AUC$ intervalu v ustáleném stavu s $AUC$ jedné
   dávky $D/(V_d \cdot k_e)$ a s hodnotou, kterou zobrazí blok Display modelu v Simulinku.

    Modelujte výpadek funkce ledvin (snížení renální clearance). Podle SPC (bod 5.2) se
    $AUC$ u středně těžké poruchy zvýší 2,4×, u těžké poruchy 5× a u hemodialyzovaných
    pacientů 10×. Při stejné dávce a stejném distribučním objemu to odpovídá clearance
    $CL/2{,}4$, $CL/5$ a $CL/10$ (předpoklad modelu: $V_d$ se nemění). Fáze „Výpadek
    funkce ledvin“ (zapíná ji experiment s léčivem Meronem) vypíše pro každý stupeň
    poločas, ustálené koncentrace a $AUC$ za 24 h bez úpravy dávkování a s úpravou podle
    tabulky SPC (bod 4.2) a vykreslí oba případy. Pásma clearance kreatininu v bodech 4.2
    a 5.2 se nekryjí, přiřazení stupňů k řádkům tabulky je přibližné (stupeň 2,4× k řádku
    26–50 ml/min, 5× k řádku 10–25 ml/min, 10× k řádku < 10 ml/min). Posuďte, zda
    úprava dávkování vrátí $AUC$ a koncentrace k hodnotám při normální funkci ledvin:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | `configs\experiment_meronem_1g.yaml` | Meronem 1 g á 8 h; clearance $CL/2{,}4$, $CL/5$, $CL/10$ | bez úpravy dávkování $AUC$ za 24 h vzroste 2,4×, 5× a 10×, minimální koncentrace výrazně; s úpravou zůstane $AUC$ 1,6× až 1,7× vyšší |
    | `configs\experiment_meronem_2g.yaml` | Meronem 2 g á 8 h | stejné poměry, dvojnásobné koncentrace |

6. **Model sval → plazma (zadání 6).** Realizujte dvoukompartmentový model nitrosvalového
   podání Penicilinu G (oddíl *Penicilin G*). Doplňte pravou stranu modelu `im_rhs`
   v `pharmacokinetics/model.py` (oddíl *Dvoukompartmentový model nitrosvalového podání*;
   stav jsou koncentrace ve svalu a v plazmě). Fáze „Nitrosvalová injekce, model sval →
   plazma“ simuluje model vlastním integrátorem a funkcí `solve_ivp`, porovná koncentraci
   v plazmě v časech tabulky s rozmezím zadání (OK / MIMO), vypíše čas a hodnotu maxima,
   poločas eliminace a $AUC$ a vykreslí koncentraci v plazmě (i detail od 3 h
   v logaritmické ose) a ve svalu.
   Výchozí hodnoty $k_{12} = 2$ h⁻¹ a $k_e = 1$ h⁻¹ v `configs/base.yaml` jsou jen
   výchozí odhad. Vlastním souborem konfigurace (viz výše) zkusmo nalezněte konstanty
   $k_{12}$ a $k_e$, se kterými průběh splní tabulku, čas maxima i poločas eliminace.
   Sledujte, jak která konstanta ovlivní čas maxima, výšku maxima a pokles koncentrace:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | výchozí odhad $k_{12} = 2$, $k_e = 1$ h⁻¹ | žádná hodnota tabulky není v rozmezí |
    | `configs\experiment_penicillin_simulink.yaml` | hodnoty modelu v Simulinku $k_{12} = 3{,}776$, $k_e = 0{,}76$ h⁻¹ | tabulka do 6 h vyhovuje; hodnota v 8 h, čas maxima (31,9 min) a poločas eliminace ($0{,}91$ h) ne |

7. **Batemanova rovnice a čas maxima.** Doplňte funkce `bateman_concentration`
   (koncentrace v plazmě podle Batemanovy rovnice včetně limitního tvaru pro
   $k_{12} = k_e$) a `peak_time` (čas maxima koncentrace) v `pharmacokinetics/model.py`
   (oddíl *Analytická řešení*). Fáze nitrosvalové injekce porovná simulaci s Batemanovou
   rovnicí a hodnoty v časech tabulky počítá z ní. Porovnejte model s naměřenými
   koncentracemi cefazolinu po nitrosvalové injekci 1 g (Vulmizolin, SPC bod 5.2; tabulka
   SPC má jednotlivé hodnoty, fáze proto vypíše relativní odchylku). Parametry experimentu
   jsou odhad Batemanovy rovnice z hodnot tabulky SPC po dávce 1 g (úkol 8):

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | `configs\experiment_cefazolin_im.yaml` | cefazolin 1 g i.m.: $V/F = 10{,}715$ l, $k_{12} = 2{,}3668$, $k_e = 0{,}34331$ h⁻¹ | maximum za 57,2 min (SPC: asi za hodinu), poločas eliminace 2,02 h (SPC: zhruba 2 hodiny), distribuční objem (SPC: 10–12 l) |

    Objem $V/F$ je zdánlivý: z koncentrací v plazmě lze určit jen poměr distribučního
    objemu a biologické dostupnosti $F$.

8. **Rozšiřující úkol (nepovinný): odhad parametrů.** Doplňte funkci `fit_parameters`
   v `pharmacokinetics/model.py`: odhad parametrů $c_0$, $k_{12}$ a $k_e$ Batemanovy
   rovnice metodou nejmenších čtverců (funkce `scipy.optimize.least_squares`) s kritériem
   $\sum_i (\ln c_{model}(t_i) - \ln c_i)^2$. Logaritmické kritérium dává stejnou váhu
   relativním odchylkám, a proto i malým koncentracím na konci průběhu. Fáze „Odhad
   parametrů Batemanovy rovnice“ odhadne parametry ze středů rozmezí tabulky, vypíše obě
   větve řešení (nalezenou a zaměněnou $k_{12} \leftrightarrow k_e$, oddíl *Analytická
   řešení*) s distribučním objemem a clearance a porovná odhadnutý model s tabulkou.
   Vysvětlete, proč obě větve dávají stejnou křivku, která z nich je fyziologicky
   věrohodná (distribuční objem Penicilinu G 0,3–0,4 l·kg⁻¹) a proč čas maxima odhadnutého
   modelu nesplní zadání 15–30 min:

    | Experiment | Nastavení | Co sledovat |
    |---|---|---|
    | (bez argumentu, `base.yaml`) | Penicilin G, středy rozmezí tabulky | odhadnutý model splní všech pět hodnot tabulky i poločas eliminace; větve 0,27 a 0,12 l·kg⁻¹ |
    | `configs\experiment_cefazolin_im.yaml` | cefazolin, hodnoty SPC po dávce 1 g | odhad vrátí parametry experimentu (úkol 7); větev s pomalou eliminací odpovídá distribučnímu objemu ze SPC (10,7 l) |

    Funkce `fit_parameters` musí vrátit parametry v pořadí $c_0$, $k_{12}$, $k_e$;
    s kladnými parametry počítá optimalizace nejsnáze v logaritmech parametrů.

## Spuštění

Prostředí se vytvoří jednou v adresáři cvičení (Windows / PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Spuštění cvičení a testů z adresáře cvičení:

```powershell
.venv\Scripts\python main.py
.venv\Scripts\python main.py configs\experiment_meronem_1g.yaml
.venv\Scripts\python -m pytest
```

Grafy se zobrazí v okně a uloží se jako PNG do adresáře `output/<experiment>/`: bez
argumentu do `output/base/`, s experimentem `configs\experiment_meronem_1g.yaml` do
`output/experiment_meronem_1g/` (název souboru bez přípony; při více souborech názvy
spojené znakem `+`). Do téhož adresáře se uloží i `config.yaml`, tj. konfigurace, se
kterou běh proběhl (základ sloučený s experimenty). Každý běh grafy a konfiguraci přepíše.
Ukládání vypíná `plotting.save: false`.

Meze os se určují z vykreslených průběhů. Výjimkou je průběh vlastního integrátoru, který
diverguje: má neplatné hodnoty nebo překročí rozsah přesného řešení (analytického řešení
nebo `solve_ivp` s omezeným krokem) o více než jeho šířku. Nastává to při nestabilním
kroku (např. Eulerova metoda s krokem $h = 2{,}5$ h, kdy $|1 - k_e h| > 1$). Takový průběh
meze neurčuje, v grafu je oříznutý a v legendě má poznámku „(mimo rozsah)“.

## Kontrola

- Dokud úkol není doplněn, skript `main.py` vypíše hlášku začínající `Úkol:` a pokračuje
  dalšími fázemi. Bez funkčního `integrators.py` fáze simulací vypíšou hlášku jednou
  a vykreslí řešení `solve_ivp` (fáze výpadku ledvin přesné řešení).
- `python -m pytest` označí testy nedoplněných úkolů jako `xfail` (očekávané selhání).
  Doplněný a správný úkol se projeví jako `XPASS`; chybné řešení jako `FAILED` s popisem
  rozdílu. Testy, které vyžadují integrátor i model, jsou
  v `tests/test_pharmacokinetics_gate.py`. Referencí je analytické řešení modelů
  (`tests/data/reference_cv05.npz`).
- Roste-li řešení `solve_ivp` nade všechny meze (typicky chybné znaménko v pravé straně
  modelu), výpočet se zastaví s upozorněním a fáze pokračuje.
- Správné výsledky pro výchozí nastavení (`base.yaml`, RK4 s krokem 0,01 h):
    - bolus: $c(1\ \text{h}) = 0{,}367879$ mg·l⁻¹, poločas eliminace $0{,}6931$ h,
      $AUC_{0-\infty} = 1$ mg·h·l⁻¹; infúze: $c(1\ \text{h}) = 0{,}632121$ mg·l⁻¹,
      95 % ustálené hodnoty v čase $2{,}9957$ h; RK4 se od přesného řešení
      liší nejvýše o $3 \cdot 10^{-11}$ mg·l⁻¹,
    - opakovaná infúze (normované hodnoty): $AUC$ po intervalech $0{,}4998$; $0{,}5000$;
      $0{,}5000$ mg·h·l⁻¹, celkem $1{,}4998$ mg·h·l⁻¹,
    - Penicilin G s výchozím odhadem $k_{12} = 2$, $k_e = 1$ h⁻¹: maximum za 41,59 min,
      žádná hodnota tabulky není v rozmezí,
    - odhad parametrů (úkol 8): $c_0 = 45{,}94$ m.j.·ml⁻¹, $k_{12} = 2{,}023$ h⁻¹,
      $k_e = 0{,}8985$ h⁻¹ ($t_{1/2} = 0{,}7715$ h, $V = 21{,}77$ l $= 0{,}272$ l·kg⁻¹,
      $CL = 19{,}56$ l·h⁻¹); zaměněná větev $k_{12} = 0{,}8985$, $k_e = 2{,}023$ h⁻¹,
      $V = 9{,}67$ l $= 0{,}121$ l·kg⁻¹; čas maxima 43,31 min.
- Meronem 1 g á 8 h (`experiment_meronem_1g.yaml`): $V_d = 20$ l, $k_e = 0{,}615$ h⁻¹,
  $t_{1/2} = 1{,}1271$ h; po první dávce $c_{max} = 43{,}0434$ mg·l⁻¹, před druhou dávkou
  $0{,}4273$ mg·l⁻¹; ustálený stav $c_{max,ss} = 43{,}3599$ mg·l⁻¹,
  $c_{min,ss} = 0{,}4304$ mg·l⁻¹, $R = 1{,}00735$; $AUC$ po intervalech $80{,}6060$;
  $81{,}2957$ a dále $81{,}3008$ mg·h·l⁻¹, celkem 0–56 h $568{,}4058$ mg·h·l⁻¹ (hodnota
  bloku Display modelu v Simulinku). Výpadek funkce ledvin (ustálený stav, mg·l⁻¹):

    | Clearance | Bez úpravy $c_{max,ss}$ / $c_{min,ss}$ | S úpravou dávkování | $c_{max,ss}$ / $c_{min,ss}$ | $AUC$/24 h vůči normě |
    |---|---|---|---|---|
    | $CL$ (205 ml·min⁻¹) | 43,36 / 0,43 | – | – | 1 |
    | $CL/2{,}4$ | 53,86 / 7,88 | 1 g á 12 h | 49,20 / 2,58 | 2,4 → 1,60 |
    | $CL/5$ | 77,44 / 30,79 | 0,5 g á 12 h | 31,43 / 7,64 | 5 → 1,67 |
    | $CL/10$ | 126,71 / 79,89 | 0,5 g á 24 h | 31,91 / 7,52 | 10 → 1,67 |

- Teofylin (nekuřák): $c(0) = 11{,}427$ mg·l⁻¹; $c$ v 1, 12, 24, 48 a 72 h je $11{,}755$;
  $13{,}986$; $12{,}049$; $11{,}123$ a $11{,}007$ mg·l⁻¹, po celou dobu v terapeutickém
  rozmezí. Kuřák: $11{,}560$; $12{,}216$; $10{,}257$; $9{,}900$ a $9{,}891$ mg·l⁻¹,
  v rozmezí 44 % času 0–72 h.
- Penicilin G s hodnotami modelu v Simulinku ($k_{12} = 3{,}776$, $k_e = 0{,}76$ h⁻¹):
  $c$ v časech tabulky $23{,}81$; $19{,}89$; $2{,}139$; $0{,}468$ a $0{,}102$ m.j.·ml⁻¹,
  maximum $23{,}845$ m.j.·ml⁻¹ za $31{,}89$ min, poločas eliminace $0{,}912$ h. Při
  distribučním objemu 28 l lze tabulku, čas maxima i poločas eliminace splnit současně;
  hodnoty modelu v Simulinku je nesplní.
- Cefazolin (`experiment_cefazolin_im.yaml`): maximum $67{,}26$ μg·ml⁻¹ za 57,25 min,
  poločas eliminace $2{,}019$ h, odchylky od tabulky SPC od $-5{,}7$ do $+5{,}4$ %.
  Odhad z dávky 1 g (úkol 8): $k_{12} = 2{,}367$, $k_e = 0{,}3433$ h⁻¹, $V = 10{,}71$ l.
- `solve_ivp` počítá s tolerancemi funkce `ode45` (`rtol = 1e-3`, `atol = 1e-6`)
  a s největším krokem 0,01 h jako model v Simulinku (`configs/base.yaml`); od přesného
  řešení se liší nejvýše o $5 \cdot 10^{-13}$ mg·l⁻¹ (Meronem). Bez dělení na úseky se RK4 s krokem 0,01 h
  liší o $0{,}17$ mg·l⁻¹ a `solve_ivp` o $0{,}39$ mg·l⁻¹; bez omezení kroku přeskočí
  `solve_ivp` infúze (odchylka $41{,}5$ mg·l⁻¹).
- $AUC$ lichoběžníkovou metodou se při kroku 0,01 h od přesné hodnoty liší nejvýše
  o $10^{-4}$ mg·h·l⁻¹ (Meronem); přesná hodnota se počítá z bilance látky.
- Skript vypisuje čísla s desetinnou tečkou (formát Pythonu), grafy s desetinnou čárkou.

## Zdroje

- Prezentace cvičení 5 předmětu BPC-MBE (Farmakokinetické modely).
- Přednáška 7 (Farmakokinetické modely) předmětu BPC-MBE.
- Batemanova rovnice: [Bateman equation](https://en.wikipedia.org/wiki/Bateman_equation),
  Wikipedie (odkaz z prezentace cvičení, s. 18).
- Databáze léčiv SÚKL ([prehledy.sukl.cz](https://prehledy.sukl.cz/prehled_leciv.html));
  souhrny údajů o přípravku viz oddíl *Léčiva v experimentech* (stav k datu revize SPC
  uvedenému v tabulce).
