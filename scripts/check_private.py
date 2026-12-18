#!/usr/bin/env python3
"""Private-data guard for this public repo (ROADMAP Workstream V). Stdlib only.

Blocks a commit when:
  1. a staged path is private: data/, corpus/pdfs/, *.db, *.db-journal, .env*,
     viewer/local.toml, *.local.toml
  2. staged content contains a tailnet hostname (<label>.<label>.ts.net) or a
     100.64.0.0/10 tailnet IP (placeholders such as `*.ts.net`, `100.x.y.z` and
     `<machine>.<tailnet>.ts.net` do not match)
  3. staged content contains any string longer than 3 chars from the local DB's
     ground-truth / recovered-text tables. Only file and line are printed, never
     the matched string. Skipped if the DB or the tables do not exist.

Usage:
  scripts/check_private.py            check the staged index (pre-commit hook)
  scripts/check_private.py --all      check all tracked files in the work tree (CI)
  scripts/check_private.py --no-db    skip check 3
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

PRIVATE_DIRS = ("data/", "corpus/pdfs/")
PRIVATE_GLOBS = ("*.db", "*.db-journal", "*.sqlite", "*.sqlite3", ".env", ".env.*",
                 "*.local.toml")
PRIVATE_FILES = ("viewer/local.toml",)

TS_HOST = re.compile(r"[a-z0-9-]+\.[a-z0-9-]+\.ts\.net", re.IGNORECASE)
TS_IP = re.compile(r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\d.]?\d)")

# Tables and text columns whose contents must never be committed.
SECRET_TABLES = ("ground_truth", "recovered", "recovered_text", "recoveries",
                 "recovered_spans", "candidates_accepted")
SECRET_COLUMNS = ("text", "answer", "truth", "recovered_text", "recovered", "value",
                  "candidate", "name", "span_text")
MIN_SECRET_LEN = 4  # "longer than 3 chars"
DEFAULT_DB = "data/unredactron.db"


def git(*args: str, root: Path) -> bytes:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def path_problem(path: str) -> str | None:
    p = path.replace("\\", "/")
    name = p.rsplit("/", 1)[-1]
    # data/ anywhere (mirrors .gitignore), corpus/pdfs/ at the root
    if "data" in p.split("/")[:-1] or any(p.startswith(d) for d in PRIVATE_DIRS):
        return "private directory"
    if p in PRIVATE_FILES:
        return "private config"
    if any(fnmatch.fnmatch(name, g) for g in PRIVATE_GLOBS):
        return "private file type"
    return None


def load_secrets(db: Path) -> list[str]:
    """Distinct strings (len > 3) from the secret tables, lower-cased. [] if unavailable."""
    if not db.exists():
        return []
    try:
        con = sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True)
    except sqlite3.Error:
        return []
    out: set[str] = set()
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in SECRET_TABLES:
            if t not in tables:
                continue
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')]
            for c in cols:
                if c.lower() not in SECRET_COLUMNS:
                    continue
                for (v,) in con.execute(f'SELECT DISTINCT "{c}" FROM "{t}" WHERE "{c}" IS NOT NULL'):
                    s = str(v).strip().lower()
                    if len(s) >= MIN_SECRET_LEN:
                        out.add(s)
    except sqlite3.Error:
        return sorted(out)
    finally:
        con.close()
    return sorted(out)


def scan_content(path: str, blob: bytes, secrets: list[str]) -> list[str]:
    if b"\0" in blob[:8192]:
        return []  # binary
    text = blob.decode("utf-8", errors="replace")
    probs = []
    for n, line in enumerate(text.splitlines(), 1):
        if TS_HOST.search(line):
            probs.append(f"{path}:{n}: tailnet hostname (*.ts.net)")
        if TS_IP.search(line):
            probs.append(f"{path}:{n}: tailnet IP (100.64.0.0/10)")
        if secrets:
            low = line.lower()
            if any(s in low for s in secrets):
                probs.append(f"{path}:{n}: matches ground-truth/recovered text from the local DB")
    return probs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--all", action="store_true", help="check all tracked files (work tree)")
    ap.add_argument("--no-db", action="store_true", help="skip the local DB string check")
    ap.add_argument("--db", default=DEFAULT_DB)
    a = ap.parse_args(argv)

    root = Path(git("rev-parse", "--show-toplevel", root=Path.cwd()).decode().strip())
    if a.all:
        paths = [p for p in git("ls-files", "-z", root=root).decode().split("\0") if p]
        read = lambda p: (root / p).read_bytes() if (root / p).is_file() else b""  # noqa: E731
    else:
        out = git("diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR", root=root)
        paths = [p for p in out.decode().split("\0") if p]
        read = lambda p: git("show", f":{p}", root=root)  # noqa: E731

    secrets = [] if a.no_db else load_secrets(root / a.db)
    self_path = Path(__file__).resolve()
    problems = []
    for p in paths:
        why = path_problem(p)
        if why:
            problems.append(f"{p}: {why} must not be committed")
            continue
        if (root / p).resolve() == self_path:
            continue  # holds the patterns themselves
        problems.extend(scan_content(p, read(p), secrets))

    if problems:
        print("check_private: BLOCKED (public repo). Problems:", file=sys.stderr)
        for pr in problems:
            print("  " + pr, file=sys.stderr)
        print("Unstage with `git restore --staged <file>` or remove the content.", file=sys.stderr)
        return 1
    db_note = "skipped" if a.no_db or not secrets else f"{len(secrets)} strings"
    print(f"check_private: ok ({len(paths)} files; DB check: {db_note})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
