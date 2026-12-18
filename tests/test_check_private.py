"""Tests for scripts/check_private.py using a throwaway git repo. Synthetic data only."""
from __future__ import annotations

import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_private.py"
# Built at runtime so this file never contains a literal tailnet name or IP.
FAKE_HOST = ".".join(["box", "fake-tailnet", "ts", "net"])
FAKE_IP = ".".join(["100", "101", "7", "9"])


def sh(cwd, *args):
    subprocess.run(args, cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    sh(tmp_path, "git", "init", "-q")
    sh(tmp_path, "git", "config", "user.email", "t@example.com")
    sh(tmp_path, "git", "config", "user.name", "t")
    return tmp_path


def run(repo, *extra):
    return subprocess.run([sys.executable, str(SCRIPT), *extra], cwd=repo,
                          capture_output=True, text=True)


def stage(repo, rel, content):
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    sh(repo, "git", "add", "-f", rel)


def test_clean_commit_passes(repo):
    stage(repo, "README.md", "hello, see https://<machine>.<tailnet>.ts.net or *.ts.net, 100.x.y.z\n")
    r = run(repo)
    assert r.returncode == 0, r.stderr


def test_blocks_staged_data_file(repo):
    stage(repo, "data/report.json", "{}\n")
    r = run(repo)
    assert r.returncode == 1
    assert "data/report.json" in r.stderr


@pytest.mark.parametrize("rel", ["corpus/pdfs/x.pdf", "x.db", ".env", ".env.local",
                                 "viewer/local.toml"])
def test_blocks_private_paths(repo, rel):
    stage(repo, rel, "x\n")
    assert run(repo).returncode == 1


def test_blocks_tailnet_hostname(repo):
    stage(repo, "notes.txt", f"ok\nserve at https://{FAKE_HOST}/\n")
    r = run(repo)
    assert r.returncode == 1
    assert "notes.txt:2" in r.stderr
    assert FAKE_HOST not in r.stderr


def test_blocks_tailnet_ip(repo):
    stage(repo, "a.cfg", f"host = {FAKE_IP}\n")
    assert run(repo).returncode == 1
    stage(repo, "a.cfg", "host = 100.200.1.1\n")  # outside 100.64/10
    assert run(repo).returncode == 0


def test_db_strings_blocked_without_echo(repo):
    db = repo / "data" / "unredactron.db"
    db.parent.mkdir()
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE ground_truth (id INTEGER, text TEXT)")
    con.executemany("INSERT INTO ground_truth VALUES (?,?)", [(1, "Zyxwv Synthetic"), (2, "abc")])
    con.commit()
    con.close()
    stage(repo, "out.txt", "line one\nthe answer was zyxwv synthetic\nabc is short\n")
    r = run(repo)
    assert r.returncode == 1
    assert "out.txt:2" in r.stderr and "out.txt:3" not in r.stderr
    assert "zyxwv" not in (r.stderr + r.stdout).lower()
    assert run(repo, "--no-db").returncode == 0
