"""Kontrola obsahu, který se publikuje do veřejného repozitáře ``mbe-student`` (CLAUDE.md §3).

Vrstva ochrany před pushem: kontroluje strom souborů tak, jak bude publikován, nezávisle
na generátoru (``tools/make_student.py``) a na ``tools/check_labs.py``. Skript používá jen
standardní knihovnu, protože se publikuje i do ``mbe-student/.site/`` a spouští se v CI
obou privátních repozitářů (vždy v jobu bez deploy klíče).

Druhy stromu (``kind``):

- ``main``: větev ``main`` v ``mbe-student`` (studentské verze cvičení ke klonování),
- ``lectures``: větev ``lectures`` (PDF přednášek a PDF zadání papírových příkladů),
- ``site``: sestavený web pro větev ``gh-pages``.

Kontroly (každé porušení je chyba, skript skončí kódem 1):

1. whitelist cest a přípon podle druhu stromu (cokoli jiného je chyba),
2. řádek podobný markeru bloku STUB/SOLUTION: dvě a více ``>`` nebo ``<`` před slovem
   STUB/SOLUT… (bez ohledu na velikost písmen), nebo komentář ``#``, ve kterém za ``>>``
   či ``<<`` následuje jakékoli slovo (překlep v obou markerech); v jakémkoli souboru,
   i binárním a uvnitř zip/npz; tento soubor proto markery ani v dokumentaci necituje,
3. otisk řešení (``--fingerprints-from labs/``): netriviální řádky z bloků SOLUTION všech
   cvičení se nesmí objevit v žádném publikovaném souboru (ani v zipu, npz, v HTML po
   dekódování entit); porovnává se bez ohledu na mezery a koncový komentář ``#``,
   řádky dlouhé aspoň 20 znaků i jako podřetězec,
4. název obsahující ``reseni``/``řešení``/``solution`` (PDF řešení příkladů, poznámky
   s řešením), zdroj LaTeXu a další zakázané přípony (MATLAB, Simulink, Office,
   ``pickle``, notebooky, klíče),
5. názvy jen ASCII ``[A-Za-z0-9._-]``; skryté soubory a adresáře jen povolené
   (``.gitignore``, ``.site/``, ``.nojekyll``),
6. cesta přes ``legacy/``, ``docs/``, ``tools/``, ``tests_paper/`` a podobné adresáře
   privátních repozitářů,
7. nepublikovaná cvičení (``cv00_sample``),
8. e-mailová adresa v textovém souboru cvičení (D32: do ``mbe-student`` nejdou osobní
   údaje z hlaviček),
9. obsah odpovídá příponě (hlavička PDF, zip, PNG, JPEG, GIF, písma; textové soubory
   v UTF-8), symbolické odkazy.

Použití::

    python check_publish.py main build/publish/main --fingerprints-from labs
    python check_publish.py site build/publish/site
"""

from __future__ import annotations

import argparse
import html
import io
import re
import sys
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath

KINDS = ("main", "lectures", "site")

# Cvičení, která se nikdy nepublikují (vzor infrastruktury, ne výukový obsah).
UNPUBLISHED_LABS = frozenset({"cv00_sample"})

LAB_NAME_RE = re.compile(r"^cv\d{2}_[a-z0-9_]+$")
LECTURE_PDF_RE = re.compile(r"^lectures/Lecture_\d\.pdf$")
EXAMPLE_PDF_RE = re.compile(r"^examples/examples_\d{2}_[a-z0-9_]+\.pdf$")
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

# Přípony souborů cvičení (zdrojový kód, konfigurace, data, obrázky).
LAB_SUFFIXES = frozenset({".py", ".md", ".yaml", ".yml", ".txt", ".ini", ".cfg", ".toml",
                          ".npz", ".csv", ".png", ".jpg", ".jpeg", ".svg", ".gif"})
LAB_NAMES = frozenset({".gitignore"})
TEXT_SUFFIXES = frozenset({".py", ".md", ".yaml", ".yml", ".txt", ".ini", ".cfg", ".toml",
                           ".csv", ".svg", ".html", ".css", ".js", ".json", ".xml", ".map"})
TEXT_NAMES = frozenset({".gitignore", ".nojekyll"})

# Hlavičky binárních souborů podle přípony.
MAGIC = {
    ".pdf": (b"%PDF-",),
    ".zip": (b"PK\x03\x04", b"PK\x05\x06"),
    ".npz": (b"PK\x03\x04", b"PK\x05\x06"),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".woff": (b"wOFF",),
    ".woff2": (b"wOF2",),
    ".ico": (b"\x00\x00\x01\x00",),
    ".gz": (b"\x1f\x8b",),
}
CONTAINER_SUFFIXES = frozenset({".zip", ".npz"})

# Infrastruktura v kořeni větve main (publikuje mbe-labs, tools/publish/stage_labs.py).
MAIN_FILES = frozenset({
    "README.md", ".gitignore",
    ".site/README.md", ".site/requirements.txt", ".site/check_publish.py",
    ".site/build_site.py", ".site/git_publish.py",
})
# Povolené skryté položky (celá relativní cesta k položce).
HIDDEN_OK = {
    "main": (".gitignore", ".site"),
    "lectures": (),
    "site": (".nojekyll",),
}

# Web (MkDocs Material): statické soubory motivu a vygenerované stránky.
SITE_SUFFIXES = frozenset({".html", ".css", ".js", ".json", ".xml", ".svg", ".png",
                           ".ico", ".woff", ".woff2", ".map"})
SITE_FILES = frozenset({".nojekyll", "sitemap.xml.gz"})

FORBIDDEN_DIRS = frozenset({"legacy", "docs", "tools", "tests_paper", "__pycache__",
                            ".git", ".venv", ".pytest_cache", ".ipynb_checkpoints",
                            "graphs", "_minted"})
FORBIDDEN_SUFFIXES = frozenset({".tex", ".sty", ".cls", ".bib", ".aux", ".log", ".m",
                                ".slx", ".mdl", ".mat", ".docx", ".doc", ".pptx", ".ppt",
                                ".xlsx", ".xls", ".odt", ".pkl", ".pickle", ".ipynb",
                                ".env", ".pem", ".key", ".pyc"})
FORBIDDEN_NAMES = frozenset({".studentignore", ".env", "id_rsa", "id_ed25519"})
# Název souboru nebo adresáře, který naznačuje řešení (po odstranění diakritiky).
SOLUTION_NAME_RE = re.compile(r"reseni|solution", re.IGNORECASE)

# Nezávislé (širší) výrazy než v generátoru: i ">>", jiná velikost písmen, zkrácené slovo,
# a komentář se šipkami před jakýmkoli slovem (překlep v obou markerech).
MARKER_RES = (re.compile(r"(>>|<<)[ \t]*(solut|stub)", re.IGNORECASE),
              re.compile(r"#[ \t]*(>{2,}|<{2,})[ \t]*\w"))
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

# Otisk řešení: platné markery bloku SOLUTION (jako generátor) a triviální řádky.
SOLUTION_OPEN_RE = re.compile(r"^[ \t]*#[ \t]*>>>[ \t]*SOLUTION[ \t]*$")
SOLUTION_CLOSE_RE = re.compile(r"^[ \t]*#[ \t]*<<<[ \t]*SOLUTION[ \t]*$")
FINGERPRINT_SUFFIXES = frozenset({".py", ".yaml", ".yml", ".toml", ".cfg", ".ini", ".txt"})
FINGERPRINT_MIN_LEN = 10
# Řádky otisku aspoň této délky se hledají i jako podřetězec (po odstranění mezer).
FINGERPRINT_SUBSTRING_LEN = 20
TRIVIAL_LINE_RE = re.compile(r"^(return|pass|break|continue|else|try|finally|raise|"
                             r"yield)\b[ \t]*[\w.]*:?$|^(import|from)[ \t]")


def _ascii_fold(text: str) -> str:
    """Odstraní diakritiku (``řešení`` -> ``reseni``)."""
    norm = unicodedata.normalize("NFKD", text)
    return "".join(c for c in norm if not unicodedata.combining(c))


def _suffix(path: PurePosixPath) -> str:
    return path.suffix.lower()


def _norm_line(line: str) -> str:
    return " ".join(line.split())


def _squash(text: str) -> str:
    return "".join(text.split())


class _Prints:
    """Vyhledávání otisku: shoda řádku bez ohledu na mezery (i bez koncového komentáře
    ``#``); řádky otisku dlouhé aspoň ``FINGERPRINT_SUBSTRING_LEN`` i jako podřetězec."""

    def __init__(self, prints: set[str] | None) -> None:
        prints = prints or set()
        self.exact = {_squash(p): p for p in prints}
        self.sub = [(_squash(p), p) for p in sorted(prints)
                    if len(p) >= FINGERPRINT_SUBSTRING_LEN]

    def __bool__(self) -> bool:
        return bool(self.exact)

    def hit(self, line: str) -> str | None:
        sq = _squash(line)
        if not sq:
            return None
        for cand in (sq, _squash(line.split("#", 1)[0])):
            if cand in self.exact:
                return self.exact[cand]
        for sub, orig in self.sub:
            if sub in sq:
                return orig
        return None


def load_fingerprints(labs_root: Path) -> set[str]:
    """Netriviální řádky z bloků SOLUTION všech cvičení v ``labs_root`` (otisk řešení)."""
    prints: set[str] = set()
    for p in sorted(Path(labs_root).rglob("*")):
        if not p.is_file() or p.suffix.lower() not in FINGERPRINT_SUFFIXES:
            continue
        if "__pycache__" in p.parts:
            continue
        inside = False
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if SOLUTION_OPEN_RE.match(line):
                inside = True
                continue
            if SOLUTION_CLOSE_RE.match(line):
                inside = False
                continue
            if inside:
                norm = _norm_line(line)
                if (len(norm) >= FINGERPRINT_MIN_LEN and sum(c.isalnum() for c in norm) >= 4
                        and not TRIVIAL_LINE_RE.match(norm)):
                    prints.add(norm)
    return prints


# Výstupy běhu cvičení: z adresáře output/ se publikuje jen output/.gitkeep (D77).
RUN_OUTPUT_DIR = "output"
RUN_OUTPUT_KEEP = PurePosixPath(RUN_OUTPUT_DIR, ".gitkeep")


def _keep_rules(where: str, path: PurePosixPath, data: bytes) -> list[str]:
    """``output/.gitkeep`` musí být prázdný (0 B); jinak by nesl obsah mimo kontrolu
    přípon (D77)."""
    if path.parts[-2:] == RUN_OUTPUT_KEEP.parts and data:
        return [f"{where}: {RUN_OUTPUT_KEEP} musí být prázdný (má {len(data)} B)"]
    return []


def _lab_file_ok(rest: PurePosixPath) -> bool:
    if rest == RUN_OUTPUT_KEEP:
        return True
    return _suffix(rest) in LAB_SUFFIXES or rest.name in LAB_NAMES


def _lab_rules(rel: PurePosixPath | str, lab: str, rest: PurePosixPath | None) -> list[str]:
    """Pravidla pro soubor ``labs/<lab>/<rest>`` (ve větvi main, na webu i v zipu)."""
    problems = []
    if lab in UNPUBLISHED_LABS:
        problems.append(f"{rel}: cvičení {lab} se nepublikuje")
    elif not LAB_NAME_RE.match(lab):
        problems.append(f"{rel}: adresář cvičení neodpovídá cvNN_<slug>")
    if rest is None or not str(rest):
        problems.append(f"{rel}: soubor mimo adresář cvičení")
    elif rest.parts[0] == RUN_OUTPUT_DIR and rest != RUN_OUTPUT_KEEP:
        problems.append(f"{rel}: výstup běhu v {RUN_OUTPUT_DIR}/ se nepublikuje "
                        f"(povolen jen {RUN_OUTPUT_KEEP})")
    elif not _lab_file_ok(rest):
        problems.append(f"{rel}: přípona není na seznamu povolených pro cvičení")
    return problems


def _published_pdf(s: str) -> bool:
    """PDF přednášky nebo zadání příkladů; PDF řešení (``*_reseni*``) nikdy."""
    if LECTURE_PDF_RE.match(s):
        return True
    return bool(EXAMPLE_PDF_RE.match(s)) and "reseni" not in s.lower()


def _whitelist(kind: str, rel: PurePosixPath) -> list[str]:
    s = rel.as_posix()
    parts = rel.parts
    if kind == "main":
        if s in MAIN_FILES:
            return []
        if parts[0] == "labs" and len(parts) >= 2:
            rest = PurePosixPath(*parts[2:]) if len(parts) > 2 else None
            return _lab_rules(rel, parts[1], rest)
        return [f"{rel}: cesta není na seznamu povolených (větev main)"]
    if kind == "lectures":
        if _published_pdf(s):
            return []
        return [f"{rel}: cesta není na seznamu povolených (větev lectures: jen "
                "lectures/Lecture_N.pdf a examples/examples_NN_<slug>.pdf)"]
    # site
    if parts[0] in ("lectures", "examples"):
        if _published_pdf(s):
            return []
        return [f"{rel}: v adresáři {parts[0]}/ smí být jen PDF přednášek / zadání příkladů "
                "(nikdy řešení)"]
    if parts[0] == "downloads":
        if len(parts) == 2 and _suffix(rel) == ".zip" and LAB_NAME_RE.match(rel.stem):
            return _lab_rules(rel, rel.stem, PurePosixPath("x.py"))
        return [f"{rel}: v downloads/ smí být jen <cvičení>.zip"]
    if parts[0] == "labs" and len(parts) >= 3:
        rest = PurePosixPath(*parts[2:])
        if rest.name == "index.html":     # stránka z README.md nebo z dalšího .md cvičení
            return _lab_rules(rel, parts[1], PurePosixPath("index.md"))
        return _lab_rules(rel, parts[1], rest)
    if s in SITE_FILES or _suffix(rel) in SITE_SUFFIXES:
        return []
    return [f"{rel}: přípona není na seznamu povolených (web)"]


def _name_rules(rel: PurePosixPath | str, parts: tuple[str, ...], kind: str) -> list[str]:
    problems = []
    for i, part in enumerate(parts):
        is_last = i == len(parts) - 1
        if not NAME_RE.match(part):
            problems.append(f"{rel}: název mimo ASCII [A-Za-z0-9._-] ({part!r})")
        if not is_last and part.lower() in FORBIDDEN_DIRS:
            problems.append(f"{rel}: zakázaný adresář '{part}' (privátní obsah)")
        if SOLUTION_NAME_RE.search(_ascii_fold(part)):
            problems.append(f"{rel}: název naznačuje řešení ('{part}')")
        if part.startswith("."):
            item = "/".join(parts[: i + 1])
            allowed = HIDDEN_OK.get(kind, ())
            keep = (kind in ("main", "zip") and is_last and i >= 1
                    and PurePosixPath(parts[i - 1], part) == RUN_OUTPUT_KEEP)
            if not (item in allowed or keep
                    or (kind in ("main", "zip") and part == ".gitignore")):
                problems.append(f"{rel}: skrytý soubor nebo adresář '{part}' se nepublikuje")
    name = parts[-1]
    if name.lower() in FORBIDDEN_NAMES:
        problems.append(f"{rel}: zakázaný soubor")
    suffixes = [x.lower() for x in PurePosixPath(name).suffixes]
    if any(x in FORBIDDEN_SUFFIXES for x in suffixes):
        problems.append(f"{rel}: zakázaná přípona ({''.join(PurePosixPath(name).suffixes)})")
    return problems


TAG_RE = re.compile(r"<[^>]*>")
PRINTABLE_RUN_RE = re.compile(r"[\x20-\x7e\u00a0-\u017f]{4,}")


def _texts(where: str, data: bytes) -> list[str]:
    """Textové podoby obsahu pro hledání markerů a otisků.

    HTML i bez značek a s dekódovanými entitami (zvýraznění kódu rozdělí řádek do
    ``<span>``); pole řetězců v ``.npy`` (UTF-32/UTF-16) jako úseky tisknutelných znaků.
    """
    texts = [data.decode("utf-8", errors="replace")]
    if where.endswith(".html"):
        texts.append(html.unescape(texts[0]))
        texts.append(html.unescape(TAG_RE.sub("", texts[0])))
    if where.endswith(".npy"):
        for enc in ("utf-32-le", "utf-16-le", "utf-8"):
            decoded = data.decode(enc, errors="ignore")
            texts.append("\n".join(PRINTABLE_RUN_RE.findall(decoded)))
    return texts


def _content_rules(where: str, suffix: str, name: str, data: bytes, lab_text: bool,
                   fingerprints: _Prints) -> list[str]:
    problems = []
    texts = _texts(where, data)
    found_marker = found_print = False
    for text in texts:
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not found_marker and any(r.search(line) for r in MARKER_RES):
                problems.append(f"{where}:{lineno}: řádek podobný markeru STUB/SOLUTION: "
                                f"{line.strip()[:80]!r}")
                found_marker = True
            if fingerprints and not found_print:
                orig = fingerprints.hit(line)
                if orig is not None:
                    problems.append(f"{where}:{lineno}: řádek z bloku SOLUTION (otisk řešení "
                                    f"{orig!r}): {line.strip()[:80]!r}")
                    found_print = True
    if lab_text:
        m = EMAIL_RE.search(texts[0])
        if m:
            problems.append(f"{where}: e-mailová adresa v souboru cvičení ({m.group(0)}); D32")
    if suffix in MAGIC:
        if not data.startswith(MAGIC[suffix]):
            problems.append(f"{where}: obsah neodpovídá příponě {suffix}")
    elif suffix in TEXT_SUFFIXES or name in TEXT_NAMES:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            problems.append(f"{where}: textový soubor {suffix or name} není v UTF-8 "
                            "(binární obsah?)")
        if any(data.startswith(m) for ms in MAGIC.values() for m in ms if len(m) >= 4):
            problems.append(f"{where}: textový soubor má hlavičku binárního formátu")
    return problems


def _is_lab_text(kind: str, rel: PurePosixPath) -> bool:
    in_lab = rel.parts[0] == "labs" or kind == "zip"
    return in_lab and _suffix(rel) in TEXT_SUFFIXES - {".html"}


def check_container(where: str, data: bytes, fingerprints: _Prints,
                    lab: str | None = None) -> list[str]:
    """Zkontroluje obsah zip/npz. ``lab``: zip se šablonou cvičení (jen ``<lab>/…``)."""
    problems: list[str] = []
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        return [f"{where}: poškozený zip"]
    with zf:
        for info in zf.infolist():
            name = info.filename
            member = PurePosixPath(name)
            mwhere = f"{where}!{name}"
            if info.is_dir():
                continue
            if name.startswith("/") or ".." in member.parts or "\\" in name:
                problems.append(f"{mwhere}: nebezpečná cesta v zipu")
                continue
            if lab is not None:
                if member.parts[0] != lab:
                    problems.append(f"{mwhere}: soubor mimo adresář {lab}/")
                    continue
                rest = PurePosixPath(*member.parts[1:]) if len(member.parts) > 1 else None
                problems += _lab_rules(mwhere, lab, rest)
                problems += _name_rules(mwhere, member.parts, "zip")
            content = zf.read(info)
            problems += _keep_rules(mwhere, member, content)
            suf = _suffix(member)
            problems += _content_rules(mwhere, suf, member.name, content,
                                       lab is not None and _is_lab_text("zip", member),
                                       fingerprints)
            if suf in CONTAINER_SUFFIXES:
                problems += check_container(mwhere, content, fingerprints)
    return problems


def check_tree(kind: str, root: Path, fingerprints: set[str] | None = None) -> list[str]:
    """Vrátí seznam porušení pro strom ``root`` (prázdný seznam = v pořádku).

    Adresář ``.git`` v kořeni (pracovní kopie publikovaného repozitáře) se přeskočí.
    ``fingerprints``: otisk řešení (``load_fingerprints``), který se ve stromu nesmí objevit.
    """
    if kind not in KINDS:
        raise ValueError(f"neznámý druh stromu: {kind}")
    prints = _Prints(fingerprints)
    root = Path(root)
    if not root.is_dir():
        return [f"{root}: adresář neexistuje"]
    problems: list[str] = []
    for p in sorted(root.rglob("*")):
        rel = PurePosixPath(p.relative_to(root).as_posix())
        if rel.parts[0] == ".git":
            continue
        if p.is_symlink():
            problems.append(f"{rel}: symbolický odkaz")
            continue
        if p.is_dir():
            if not NAME_RE.match(rel.name):
                problems.append(f"{rel}/: název mimo ASCII [A-Za-z0-9._-] ({rel.name!r})")
            continue
        problems += _whitelist(kind, rel)
        problems += _name_rules(rel, rel.parts, kind)
        data = p.read_bytes()
        problems += _keep_rules(str(rel), rel, data)
        suf = _suffix(rel)
        problems += _content_rules(str(rel), suf, rel.name, data, _is_lab_text(kind, rel),
                                   prints)
        if suf in CONTAINER_SUFFIXES:
            lab = rel.stem if (kind == "site" and rel.parts[0] == "downloads") else None
            problems += check_container(str(rel), data, prints, lab)
    return sorted(set(problems), key=problems.index)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kontrola obsahu publikovaného do mbe-student.")
    parser.add_argument("kind", choices=KINDS, help="druh stromu")
    parser.add_argument("root", type=Path, help="kořen kontrolovaného stromu")
    parser.add_argument("--fingerprints-from", type=Path, metavar="LABS",
                        help="adresář s řešeními cvičení (labs/); jejich bloky SOLUTION "
                             "se ve stromu nesmí objevit")
    args = parser.parse_args(argv)
    prints = load_fingerprints(args.fingerprints_from) if args.fingerprints_from else set()
    if args.fingerprints_from and not prints:
        print(f"chyba: v {args.fingerprints_from} není žádný blok SOLUTION (špatná cesta?)",
              file=sys.stderr)
        return 1
    problems = check_tree(args.kind, args.root, prints)
    n_files = sum(1 for p in args.root.rglob("*") if p.is_file()
                  and ".git" not in p.relative_to(args.root).parts[:1])
    extra = f", otisk řešení {len(prints)} řádků" if prints else ""
    if problems:
        for line in problems:
            print(f"chyba: {line}", file=sys.stderr)
        print(f"Kontrola publikace ({args.kind}) SELHALA: {len(problems)} porušení "
              f"v {n_files} souborech{extra}; nic se nepublikuje.", file=sys.stderr)
        return 1
    print(f"Kontrola publikace ({args.kind}): OK, {n_files} souborů{extra}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
