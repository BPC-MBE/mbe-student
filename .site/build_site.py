"""Sestavení webu předmětu (MkDocs Material) z obsahu repozitáře ``mbe-student``.

Vstupy jsou dva stromy:

- ``main``: obsah větve ``main`` (``labs/cvNN_<slug>/`` se studentskými verzemi cvičení),
- ``lectures``: obsah větve ``lectures`` (``lectures/Lecture_N.pdf``,
  ``examples/examples_NN_<slug>.pdf``); může chybět.

Výstup (kořen webu, větev ``gh-pages``):

- ``index.html``: rozcestník (přednášky, cvičení, šablony, příklady, klonování,
  odkaz na doplňkové materiály),
- ``labs/<cvičení>/``: stránka cvičení z ``README.md`` a soubory cvičení (odkazy
  z README tak fungují i na webu),
- ``downloads/<cvičení>.zip``: šablona cvičení ke stažení,
- ``lectures/*.pdf``, ``examples/*.pdf``: PDF přednášek a zadání příkladů,
- ``.nojekyll``: GitHub Pages web nezpracovává Jekyllem.

Sestavení je deterministické: stejné vstupy a stejné ``SOURCE_DATE_EPOCH`` dají bajtově
stejný výstup (zip s pevným časem, MkDocs používá ``SOURCE_DATE_EPOCH``). Skript používá
standardní knihovnu a MkDocs z ``requirements.txt`` vedle sebe (``.site/requirements.txt``).

Použití::

    python build_site.py --main <strom main> [--lectures <strom lectures>] --out <web>
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

SITE_URL = "https://bpc-mbe.github.io/mbe-student/"
REPO_URL = "https://github.com/BPC-MBE/mbe-student"
SITE_NAME = "BPC-MBE – Modely v biologii a epidemiologii"
SUPPLEMENTARY_URL = "https://github.com/BPC-UIM/doplnkove-materialy"
LAB_RE = re.compile(r"^cv(\d{2})_[a-z0-9_]+$")
LECTURE_RE = re.compile(r"^Lecture_(\d)\.pdf$")
EXAMPLE_RE = re.compile(r"^examples_(\d{2})_([a-z0-9_]+)\.pdf$")
ZIP_DATE = (1980, 1, 1, 0, 0, 0)
MATHJAX_URL = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"

MATHJAX_CONFIG = """\
window.MathJax = {
  tex: {
    inlineMath: [["\\\\(", "\\\\)"]],
    displayMath: [["\\\\[", "\\\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};
"""


class SiteError(Exception):
    """Chyba vstupu nebo sestavení webu."""


def lab_title(readme: Path, fallback: str) -> str:
    """Vrátí první nadpis ``# …`` z README cvičení."""
    if readme.is_file():
        for line in readme.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return fallback


def find_labs(main_dir: Path) -> list[Path]:
    labs = main_dir / "labs"
    if not labs.is_dir():
        return []
    return sorted(p for p in labs.iterdir() if p.is_dir() and LAB_RE.match(p.name))


def write_zip(src: Path, dst: Path) -> int:
    """Zabalí adresář cvičení do ``dst`` (``<cvičení>/…``) deterministicky; vrátí počet souborů."""
    files = sorted(p for p in src.rglob("*") if p.is_file())
    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            info = zipfile.ZipInfo(f"{src.name}/{p.relative_to(src).as_posix()}", ZIP_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            info.create_system = 3
            zf.writestr(info, p.read_bytes())
    return len(files)


def _md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def index_markdown(labs: list[tuple[str, str]], lectures: list[str],
                   examples: list[str], repo_url: str) -> str:
    """Text rozcestníku (formální čeština, CLAUDE.md §9)."""
    out = [f"# {SITE_NAME}", "",
           "Studijní materiály předmětu BPC-MBE: přednášky, zadání cvičení se šablonami "
           "k stažení a příklady k procvičení.", ""]
    out += ["## Přednášky", ""]
    if lectures:
        rows = [[f"Přednáška {LECTURE_RE.match(n)[1]}", f"[{n}](lectures/{n})"]
                for n in lectures]
        out += [_md_table(["Přednáška", "PDF"], rows), ""]
    else:
        out += ["Přednášky zatím nejsou zveřejněny.", ""]
    out += ["## Cvičení", ""]
    if labs:
        rows = [[f"[{title}](labs/{name}/index.md)", f"[{name}.zip](downloads/{name}.zip)"]
                for name, title in labs]
        out += [_md_table(["Zadání", "Šablona ke stažení"], rows), ""]
        out += ["Šablonu cvičení rozbalte, vytvořte virtuální prostředí a nainstalujte "
                "závislosti ze souboru `requirements.txt`. Postup spuštění uvádí zadání "
                "každého cvičení.", ""]
    else:
        out += ["Cvičení zatím nejsou zveřejněna.", ""]
    out += ["### Všechna cvičení najednou (git)", "",
            "Šablony všech cvičení lze stáhnout také jako repozitář:", "",
            "```",
            f"git clone --single-branch {repo_url}.git",
            "```", "",
            "Aktualizace zveřejněných šablon se stáhnou příkazem `git pull` (vlastní "
            "změny v souborech je vhodné předem uložit commitem).", ""]
    out += ["## Příklady k procvičení", ""]
    if examples:
        rows = [[f"Sada {EXAMPLE_RE.match(n)[1]}", f"[{n}](examples/{n})"] for n in examples]
        out += [_md_table(["Sada", "PDF zadání"], rows), ""]
    else:
        out += ["Příklady zatím nejsou zveřejněny.", ""]
    out += ["## Doplňkové materiály", "",
            "Nepovinné doplňkové materiály k praktickému programování v Pythonu (git "
            "a GitHub, psaní a testování kódu, struktura projektu) jsou dostupné ve "
            f"[veřejném repozitáři]({SUPPLEMENTARY_URL}).", ""]
    return "\n".join(out)


def mkdocs_yaml(docs_dir: Path, site_dir: Path, nav_labs: list[tuple[str, str]],
                site_url: str, repo_url: str) -> str:
    nav = ["  - Rozcestník: index.md"]
    if nav_labs:
        nav.append("  - Cvičení:")
        nav += [f"      - {_yaml_str(title)}: labs/{name}/index.md" for name, title in nav_labs]
    return "\n".join([
        f"site_name: {_yaml_str(SITE_NAME)}",
        f"site_url: {_yaml_str(site_url)}",
        f"repo_url: {_yaml_str(repo_url)}",
        "edit_uri: ''",
        f"docs_dir: {_yaml_str(str(docs_dir))}",
        f"site_dir: {_yaml_str(str(site_dir))}",
        "use_directory_urls: true",
        "theme:",
        "  name: material",
        "  language: cs",
        "  font: false",
        "  features:",
        "    - navigation.sections",
        "    - content.code.copy",
        "plugins:",
        "  - search",
        "markdown_extensions:",
        "  - tables",
        "  - admonition",
        "  - toc:",
        "      permalink: true",
        "  - pymdownx.arithmatex:",
        "      generic: true",
        "  - pymdownx.highlight",
        "  - pymdownx.superfences",
        "extra_javascript:",
        "  - javascripts/mathjax.js",
        f"  - {_yaml_str(MATHJAX_URL)}",
        "validation:",
        "  omitted_files: warn",
        "  absolute_links: warn",
        "  unrecognized_links: warn",
        "  anchors: warn",
        "nav:",
        *nav,
        "",
    ])


def _yaml_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_site(main_dir: Path, lectures_dir: Path | None, out: Path,
               site_url: str = SITE_URL, repo_url: str = REPO_URL,
               python: str = sys.executable, epoch: int | None = None) -> dict[str, int]:
    """Sestaví web do ``out`` (nesmí existovat). Vrátí počty (cvičení, přednášky, příklady)."""
    # MkDocs bere site_dir relativně ke konfiguraci (dočasný adresář), proto absolutní cesta.
    main_dir, out = Path(main_dir).resolve(), Path(out).resolve()
    if out.exists():
        raise SiteError(f"{out}: výstup už existuje")
    labs = find_labs(main_dir)
    lectures: list[str] = []
    examples: list[str] = []
    if lectures_dir is not None and Path(lectures_dir).is_dir():
        ld = Path(lectures_dir)
        if (ld / "lectures").is_dir():
            lectures = sorted(p.name for p in (ld / "lectures").iterdir()
                              if LECTURE_RE.match(p.name))
        if (ld / "examples").is_dir():
            examples = sorted(p.name for p in (ld / "examples").iterdir()
                              if EXAMPLE_RE.match(p.name) and "reseni" not in p.name)

    with tempfile.TemporaryDirectory(prefix="mbe-site-") as tmp:
        docs = Path(tmp) / "docs"
        (docs / "javascripts").mkdir(parents=True)
        (docs / "javascripts" / "mathjax.js").write_text(MATHJAX_CONFIG, encoding="utf-8")
        nav_labs: list[tuple[str, str]] = []
        for lab in labs:
            dst = docs / "labs" / lab.name
            shutil.copytree(lab, dst)
            readme = dst / "README.md"
            title = lab_title(readme, lab.name)
            if readme.is_file():
                readme.rename(dst / "index.md")
            else:
                (dst / "index.md").write_text(f"# {title}\n", encoding="utf-8")
            nav_labs.append((lab.name, title))
            (docs / "downloads").mkdir(exist_ok=True)
            write_zip(lab, docs / "downloads" / f"{lab.name}.zip")
        for sub, names in (("lectures", lectures), ("examples", examples)):
            for name in names:
                (docs / sub).mkdir(exist_ok=True)
                shutil.copy2(Path(lectures_dir) / sub / name, docs / sub / name)
        (docs / "index.md").write_text(index_markdown(nav_labs, lectures, examples, repo_url),
                                       encoding="utf-8")
        cfg = Path(tmp) / "mkdocs.yml"
        cfg.write_text(mkdocs_yaml(docs, out, nav_labs, site_url, repo_url), encoding="utf-8")
        env = dict(os.environ)
        if epoch is not None:
            env["SOURCE_DATE_EPOCH"] = str(int(epoch))
        p = subprocess.run([python, "-m", "mkdocs", "build", "--strict", "--quiet",
                            "-f", str(cfg)], env=env, capture_output=True, text=True)
        if p.returncode != 0:
            shutil.rmtree(out, ignore_errors=True)
            raise SiteError("mkdocs build selhal:\n" + (p.stdout + p.stderr).strip())
    (out / ".nojekyll").write_text("", encoding="utf-8")
    return {"labs": len(labs), "lectures": len(lectures), "examples": len(examples)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sestavení webu mbe-student (MkDocs).")
    parser.add_argument("--main", type=Path, required=True, help="strom větve main")
    parser.add_argument("--lectures", type=Path, help="strom větve lectures (volitelně)")
    parser.add_argument("--out", type=Path, required=True, help="výstupní adresář webu")
    parser.add_argument("--site-url", default=SITE_URL)
    parser.add_argument("--repo-url", default=REPO_URL)
    args = parser.parse_args(argv)
    try:
        counts = build_site(args.main, args.lectures, args.out, args.site_url, args.repo_url)
    except SiteError as exc:
        print(f"chyba: {exc}", file=sys.stderr)
        return 1
    print(f"Web sestaven do {args.out}: {counts['labs']} cvičení, "
          f"{counts['lectures']} přednášek, {counts['examples']} sad příkladů.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
