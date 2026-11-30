"""Příprava publikace do ``mbe-student`` (WP-0.3): přehled změn větve ``main`` a web.

Tento skript **nikdy nepushuje** a běží jen v jobech bez deploy klíče. Push dělá
samostatný job s klíčem, ve kterém běží jen kód z publikačního workflow (git, ssh, bash);
architektura je v ``README.md`` mbe-labs, sekce Publikace.

Větve ``mbe-student``:

- ``main``: jen publikace z ``mbe-labs`` (studentské verze cvičení), běžná historie,
- ``lectures``: jen publikace z ``mbe-lectures`` (PDF), jediný commit,
- ``gh-pages``: web sestavený z ``main`` + ``lectures``, jediný commit.

``site``: stáhne aktuální ``main``, ``lectures`` a ``gh-pages`` (veřejné čtení), web sestaví
(``build_site.py``), zkontroluje (``check_publish.py``) a zapíše do ``--out``. Do
``--manifest`` zapíše, z jakých zdrojů web vznikl (SHA větví), a zda se liší od
``gh-pages``. Job s klíčem web pushne jen tehdy, když se zdroje od sestavení nezměnily;
jinak web publikuje běh, který zdroje změnil (ten web sestavuje až po svém pushi).

``main``: vypíše, čím se připravený strom liší od aktuální větve ``main`` (náhled).

Použití::

    python git_publish.py main --tree build/publish/main --remote <url>
    python git_publish.py site --remote <url> --out DIR --manifest FILE
                               [--main-tree DIR] [--lectures-tree DIR] [--fingerprints-from labs]
"""

from __future__ import annotations

import argparse
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_site import REPO_URL, SITE_URL, SiteError, build_site  # noqa: E402
from check_publish import check_tree, load_fingerprints  # noqa: E402


class PublishError(Exception):
    """Příprava publikace se nepovedla; nic se nepublikuje."""


@dataclass
class SitePlan:
    main_sha: str | None
    lectures_sha: str | None
    gh_pages_sha: str | None
    site_tree: str
    changed: bool
    overrides: str

    def manifest(self) -> str:
        return "".join([
            f"main_sha={self.main_sha or ''}\n",
            f"lectures_sha={self.lectures_sha or ''}\n",
            f"gh_pages_sha={self.gh_pages_sha or ''}\n",
            f"site_tree={self.site_tree}\n",
            f"changed={'yes' if self.changed else 'no'}\n",
            f"overrides={self.overrides}\n",
        ])


def git(repo: Path, *args: str, env: dict[str, str] | None = None
        ) -> subprocess.CompletedProcess[bytes]:
    cmd = ["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "core.hooksPath=/dev/null",
           *args]
    p = subprocess.run(cmd, capture_output=True, env=env or dict(os.environ,
                                                                   GIT_TERMINAL_PROMPT="0"))
    if p.returncode != 0:
        err = (p.stderr or p.stdout).decode("utf-8", errors="replace").strip()
        raise PublishError(f"git {' '.join(args[:2])} selhal: {err}")
    return p


def _out(p: subprocess.CompletedProcess[bytes]) -> str:
    return p.stdout.decode("utf-8", errors="replace").strip()


class Work:
    """Dočasný bare repozitář pro čtení z ``remote`` (bez pracovní kopie)."""

    def __init__(self, remote: str) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mbe-publish-")
        self.path = Path(self._tmp.name)
        self.repo = self.path / "repo"
        git(self.path, "init", "-q", "--bare", str(self.repo))
        git(self.repo, "remote", "add", "origin", remote)

    def close(self) -> None:
        self._tmp.cleanup()

    def fetch(self, branch: str) -> str | None:
        """Stáhne větev (hloubka 1); vrátí SHA, nebo None, když větev neexistuje."""
        ls = _out(git(self.repo, "ls-remote", "origin", f"refs/heads/{branch}"))
        if not ls:
            return None
        sha = ls.split()[0]
        git(self.repo, "fetch", "-q", "--depth", "1", "origin",
            f"+refs/heads/{branch}:refs/remotes/origin/{branch}")
        return sha

    def export(self, ref: str, dst: Path) -> Path:
        data = git(self.repo, "archive", "--format=tar", ref).stdout
        dst.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            tf.extractall(dst, filter="data")
        return dst

    def tree_of_dir(self, src: Path) -> str:
        """Zapíše adresář jako strom gitu (bez ohledu na .gitignore) a vrátí jeho SHA."""
        env = dict(os.environ, GIT_INDEX_FILE=str(self.path / "index.tmp"))
        Path(env["GIT_INDEX_FILE"]).unlink(missing_ok=True)
        git(self.repo, "--work-tree", str(Path(src).resolve()), "add", "-A", "-f", ".", env=env)
        return _out(git(self.repo, "write-tree", env=env))

    def tree_of(self, sha: str | None) -> str | None:
        return _out(git(self.repo, "rev-parse", f"{sha}^{{tree}}")) if sha else None

    def commit_time(self, sha: str) -> int:
        return int(_out(git(self.repo, "show", "-s", "--format=%ct", sha)))

    def diff_stat(self, old_tree: str | None, new_tree: str) -> str:
        if old_tree is None:
            n = len(_out(git(self.repo, "ls-tree", "-r", "--name-only", new_tree)).splitlines())
            return f"nová větev, {n} souborů"
        return _out(git(self.repo, "diff", "--stat", old_tree, new_tree)) or "beze změny"


def _fail_on_problems(kind: str, root: Path, prints: set[str] | None = None) -> None:
    problems = check_tree(kind, root, prints)
    if problems:
        raise PublishError(f"kontrola publikace ({kind}) selhala, nic se nepublikuje:\n"
                           + "\n".join(problems))
    print(f"Kontrola publikace ({kind}): OK")


def report_main(tree: Path, remote: str, branch: str = "main") -> bool:
    """Vypíše změny stromu ``tree`` proti větvi ``branch``; vrátí, zda se liší."""
    tree = Path(tree).resolve()
    _fail_on_problems("main", tree)
    work = Work(remote)
    try:
        old = work.fetch(branch)
        new_tree = work.tree_of_dir(tree)
        old_tree = work.tree_of(old)
        if new_tree == old_tree:
            print(f"{branch}: beze změny proti {old[:12] if old else '-'}.")
            return False
        print(f"{branch}: změny proti {old[:12] if old else '(prázdné)'}:\n"
              + work.diff_stat(old_tree, new_tree))
        return True
    finally:
        work.close()


def plan_site(remote: str, out: Path, main_tree: Path | None = None,
              lectures_tree: Path | None = None, python: str = sys.executable,
              site_url: str = SITE_URL, repo_url: str = REPO_URL,
              fingerprints: set[str] | None = None) -> SitePlan:
    """Sestaví a zkontroluje web do ``out`` ze zdrojů v ``remote`` (nebo z náhradních stromů)."""
    out = Path(out).resolve()
    work = Work(remote)
    try:
        main_sha = work.fetch("main")
        lec_sha = work.fetch("lectures")
        gh_sha = work.fetch("gh-pages")
        tmp = work.path
        if main_tree is not None:
            main_dir = Path(main_tree).resolve()
        elif main_sha:
            main_dir = work.export("refs/remotes/origin/main", tmp / "main")
        else:
            raise PublishError("v mbe-student zatím není větev main (nejdřív musí "
                               "proběhnout publikace z mbe-labs)")
        if lectures_tree is not None:
            lec_dir: Path | None = Path(lectures_tree).resolve()
        elif lec_sha:
            lec_dir = work.export("refs/remotes/origin/lectures", tmp / "lectures")
        else:
            lec_dir = None
            print("Větev lectures zatím neexistuje; web bude bez přednášek.")
        _fail_on_problems("main", main_dir, fingerprints)
        if lec_dir is not None:
            _fail_on_problems("lectures", lec_dir)
        overrides = ",".join(n for n, t in (("main", main_tree), ("lectures", lectures_tree))
                             if t is not None) or "none"
        if overrides == "none":
            epoch = max(work.commit_time(s) for s in (main_sha, lec_sha) if s)
        else:
            epoch = int(time.time())
        if out.exists():
            shutil.rmtree(out)
        try:
            counts = build_site(main_dir, lec_dir, out, site_url=site_url, repo_url=repo_url,
                                python=python, epoch=epoch)
        except SiteError as exc:
            raise PublishError(str(exc)) from exc
        print(f"Web: {counts['labs']} cvičení, {counts['lectures']} přednášek, "
              f"{counts['examples']} sad příkladů.")
        _fail_on_problems("site", out, fingerprints)
        site_tree = work.tree_of_dir(out)
        old_tree = work.tree_of(gh_sha)
        changed = site_tree != old_tree
        print("gh-pages: " + (work.diff_stat(old_tree, site_tree) if changed else "beze změny"))
        return SitePlan(main_sha if main_tree is None else None,
                        lec_sha if lectures_tree is None else None,
                        gh_sha, site_tree, changed, overrides)
    finally:
        work.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Příprava publikace do mbe-student (bez pushe).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pm = sub.add_parser("main", help="vypsat změny stromu proti větvi main")
    pm.add_argument("--tree", type=Path, required=True)
    ps = sub.add_parser("site", help="sestavit a zkontrolovat web")
    ps.add_argument("--out", type=Path, required=True, help="výstupní adresář webu")
    ps.add_argument("--manifest", type=Path, required=True, help="soubor se zdroji webu")
    ps.add_argument("--main-tree", type=Path, help="místo větve main použít tento strom")
    ps.add_argument("--lectures-tree", type=Path,
                    help="místo větve lectures použít tento strom")
    ps.add_argument("--fingerprints-from", type=Path, metavar="LABS",
                    help="řešení cvičení (labs/) pro kontrolu otisku řešení")
    ps.add_argument("--site-url", default=SITE_URL)
    ps.add_argument("--repo-url", default=REPO_URL)
    for p in (pm, ps):
        p.add_argument("--remote", required=True, help="URL repozitáře mbe-student (čtení)")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "main":
            report_main(args.tree, args.remote)
        else:
            prints = load_fingerprints(args.fingerprints_from) if args.fingerprints_from else None
            plan = plan_site(args.remote, args.out, args.main_tree, args.lectures_tree,
                             site_url=args.site_url, repo_url=args.repo_url,
                             fingerprints=prints)
            args.manifest.write_text(plan.manifest(), encoding="utf-8")
            print(f"Manifest webu: {args.manifest}")
    except PublishError as exc:
        print(f"chyba: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
