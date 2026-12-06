# BPC-MBE – šablony cvičení

Repozitář obsahuje šablony cvičení předmětu BPC-MBE (Modely v biologii a epidemiologii). Zadání cvičení, přednášky a příklady k procvičení jsou na webu předmětu: <https://bpc-mbe.github.io/mbe-student/>.

## Cvičení

- [`labs/cv01_cooling/`](labs/cv01_cooling/README.md): Cvičení 1: Ochlazování tělesa
- [`labs/cv02_logistic/`](labs/cv02_logistic/README.md): Cvičení 2: Modely jednodruhových populací
- [`labs/cv03_predator_prey/`](labs/cv03_predator_prey/README.md): Cvičení 3: Modely vícedruhových populací
- [`labs/cv04_windkessel/`](labs/cv04_windkessel/README.md): Cvičení 4: Modely kardiovaskulárního systému
- [`labs/cv05_pharmacokinetics/`](labs/cv05_pharmacokinetics/README.md): Cvičení 5: Farmakokinetické modely
- [`labs/cv06_epidemic/`](labs/cv06_epidemic/README.md): Cvičení 6: Epidemiologické modely

## Použití

Šablonu jednoho cvičení lze stáhnout z webu jako zip. Všechna cvičení najednou:

```
git clone --single-branch https://github.com/BPC-MBE/mbe-student.git
```

Každé cvičení se spouští ze svého adresáře a má vlastní `requirements.txt`; postup uvádí `README.md` cvičení. Aktualizace šablon se stáhnou příkazem `git pull`.

Repozitář generuje CI z podkladů vyučujících; ruční změny v něm se přepisují. Adresář `.site/` obsahuje nástroje publikace a pro cvičení se nepoužívá.
