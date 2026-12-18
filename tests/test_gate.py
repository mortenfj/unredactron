"""Purpose gate checks on synthetic documents (run: uv run pytest tests/test_gate.py)."""
import json
import re
import sqlite3

import pytest

from gate.__main__ import main as gate_main
from gate.classify import classify_docs, combine, propagate
from gate.context import load_doc
from gate.rules import RuleResult, doc_signals, evaluate
from ingest.db import SCHEMA
from llm.client import FakeBackend, LLMClient

LINE_H = 20


def make_db(path, docs):
    """docs: {sha: [line, ...]} with line = list of tokens; a token is a word or
    ("BAR", width) or ("HIDDEN", word) (text-layer word lying under the previous bar)."""
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    for sha, lines in docs.items():
        con.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?)", (sha, f"{sha}.pdf", "", 0, 1, 1, 0))
        con.execute("INSERT INTO pages (doc_sha256, page_no, img_w, img_h) VALUES (?,?,?,?)", (sha, 0, 816, 1056))
        widx = bidx = 0
        for lid, toks in enumerate(lines):
            y = 40 + lid * LINE_H
            x = 40
            last_bar = None
            for t in toks:
                if isinstance(t, tuple) and t[0] == "BAR":
                    con.execute("INSERT INTO bars (doc_sha256,page_no,idx,x,y,w,h,line_id) VALUES (?,?,?,?,?,?,?,?)",
                                (sha, 0, bidx, x, y, t[1], 17, lid))
                    last_bar = (x, t[1])
                    bidx += 1
                    x += t[1] + 5
                elif isinstance(t, tuple) and t[0] == "HIDDEN":
                    bx, bw = last_bar
                    con.execute("INSERT INTO words (doc_sha256,page_no,idx,text,x0,y0,x1,y1,line_id) "
                                "VALUES (?,?,?,?,?,?,?,?,?)", (sha, 0, widx, t[1], bx + 2, y + 1, bx + bw - 2, y + 15, lid))
                    widx += 1
                else:
                    w = 8 * len(t)
                    con.execute("INSERT INTO words (doc_sha256,page_no,idx,text,x0,y0,x1,y1,line_id) "
                                "VALUES (?,?,?,?,?,?,?,?,?)", (sha, 0, widx, t, x, y, x + w, y + 16, lid))
                    widx += 1
                    x += w + 5
            con.execute("INSERT INTO lines VALUES (?,?,?,?,?,?,?,?)", (sha, 0, lid, 40, y, x, y + 17, ""))
    con.commit()
    return con


B = lambda w: ("BAR", w)  # noqa: E731

GOV_EMAIL = [["From:", B(120)], ["To:", B(140)], ["Subject:", "Camera", "repairs"],
             ["Please", "fix", "the", "cameras", "at", "MCC", "New", "York", "today."],
             ["Thanks,"], [B(90)], ["Associate", "Warden"], ["Federal", "Bureau", "of", "Prisons"]]
VICTIM_EMAIL = [["From:", B(120)], ["Subject:", "Update"],
                ["We", "spoke", "with", B(60), "who", "was", "a", "minor", "at", "the", "time."],
                ["Her", "mother", "will", "call", "us."], ["Regards,"], [B(80)]]
BUSINESS = [["From:", B(150)], ["To:", B(130)], ["Subject:", "Wire", "transfer", "invoice"],
            ["Please", "transfer", "the", "payment", "for", "the", "invoice", "to", "the", "account."],
            ["Best,"], [B(70), "Esq."]]
LEAK = [["From:", B(100), ("HIDDEN", "SECRETNAME")], ["Subject:", "Lunch", "meeting"],
        ["See", "you", "at", "the", "meeting."]]


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "t.db"
    make_db(p, {"gov": GOV_EMAIL, "vic": VICTIM_EMAIL, "biz": BUSINESS, "leak": LEAK})
    return p


def loaded(db, sha):
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return load_doc(con, sha)


def fake_client(tmp_path, label="non_victim_likely", conf=0.95):
    def responder(prompt):
        ids = re.search(r"Classify these bars: (.*)$", prompt, re.M).group(1).split(", ")
        return {"doc_type": "email", "bars": [{"id": i, "purpose": label, "confidence": conf,
                                               "role": "x", "reason": "y"} for i in ids]}
    return LLMClient(FakeBackend(responder), cache_dir=tmp_path / "cache", backoff_s=0)


def test_context_marks_bars_and_drops_hidden_words(db):
    d = loaded(db, "leak")
    assert d.bars[0].field_role == "from"
    assert "[R1 REDACTED len≈100px]" in d.bars[0].line_text
    assert "SECRETNAME" not in d.text  # a text-layer word under a bar never leaves context


def test_prompt_contains_no_hidden_text(db, tmp_path):
    c = fake_client(tmp_path)
    classify_docs([loaded(db, "leak")], c)
    assert c.backend.calls and all("SECRETNAME" not in p for p in c.backend.calls)


def test_victim_rule_beats_model(db, tmp_path):
    d = loaded(db, "vic")
    out = classify_docs([d], fake_client(tmp_path, "non_victim_likely", 0.99))
    by_tag = {x.bar.tag: x for x in out}
    assert by_tag["R2"].purpose == "victim_likely"  # 'minor' on the bar's line
    assert all(x.purpose != "non_victim_likely" for x in out)


def test_gov_signature_is_staff(db, tmp_path):
    d = loaded(db, "gov")
    ds = doc_signals(d)
    assert ds.gov and ds.doc_type == "email"
    sig = next(b for b in d.bars if b.w == 90)
    rr = evaluate(sig, d, ds)
    assert "signature_title_next_line" in rr.staff
    out = classify_docs([d], fake_client(tmp_path, "staff_privacy", 0.9))
    assert {x.purpose for x in out} == {"staff_privacy"}


def test_business_header_needs_agreement(db, tmp_path):
    d = loaded(db, "biz")
    out = classify_docs([d], fake_client(tmp_path, "non_victim_likely", 0.9))
    assert {x.purpose for x in out} == {"non_victim_likely"}
    out = classify_docs([d], fake_client(tmp_path / "u", "uncertain", 0.9))
    assert {x.purpose for x in out} == {"uncertain"}


def test_combine_policy():
    nv = {"purpose": "non_victim_likely", "confidence": 0.99}
    assert combine(RuleResult(victim=["near_word:minor"]), nv)[0] == "victim_likely"
    assert combine(RuleResult(cap=["near_personal:her"]), nv)[0] == "uncertain"
    assert combine(RuleResult(cap=["doc_mentions:victim"], staff=["gov_doc_header:to"]),
                   {"purpose": "staff_privacy", "confidence": 0.8})[0] == "staff_privacy"
    assert combine(RuleResult(cap=["doc_mentions:victim"], staff=["gov_doc_header:to"]), nv)[0] == "uncertain"
    assert combine(RuleResult(), {"purpose": "non_victim_likely", "confidence": 0.6})[0] == "uncertain"
    assert combine(RuleResult(), nv)[0] == "non_victim_likely"
    assert combine(RuleResult(nonvictim=["business_word:wire"]), {"purpose": "non_victim_likely",
                                                                    "confidence": 0.7})[0] == "uncertain"
    assert combine(RuleResult(staff=["title_adjacent_left"]), nv)[0] == "staff_privacy"
    assert combine(RuleResult(), {"purpose": "victim_likely", "confidence": 0.1})[0] == "victim_likely"
    assert combine(RuleResult(nonvictim=["header_field:to"]), None)[0] == "non_victim_likely"


def test_missing_model_answer_is_not_permissive(db, tmp_path):
    c = LLMClient(FakeBackend(lambda p: {"bars": []}), cache_dir=None, backoff_s=0)
    out = classify_docs([loaded(db, "biz")], c)
    assert all(x.purpose == "uncertain" and "llm_unavailable" in x.reasons for x in out)


def test_propagation_same_doc_and_context(db, tmp_path):
    d = loaded(db, "biz")
    out = classify_docs([d], fake_client(tmp_path))
    assert {x.purpose for x in out} == {"non_victim_likely"}
    out[0].purpose = "victim_likely"  # pretend the 150 px bar is a victim
    twin = out[1]
    twin.bar.w = out[0].bar.w + 1      # same doc, width within 1 px
    assert propagate(out) == 1 and twin.purpose == "uncertain"
    # cross-document: same width and the same neighbour words
    out2 = classify_docs([loaded(db, "biz")], fake_client(tmp_path))
    sig = next(x for x in out2 if x.bar.after.startswith("Esq"))
    far = [("otherdoc", sig.bar.w + 2, sig.bar.h, "", "esq")]
    assert propagate(out2, far) == 0      # width differs by 2 px: no link
    other_ctx = [("otherdoc", sig.bar.w, sig.bar.h, "", "llc")]
    assert propagate(out2, other_ctx) == 0  # different neighbour words: no link
    same = [("otherdoc", sig.bar.w + 1, sig.bar.h, "", "esq")]
    assert propagate(out2, same) == 1 and sig.purpose == "uncertain"
    assert any(r.startswith("propagated:same_context") for r in sig.reasons)


def test_cli_rules_only_idempotent(db):
    assert gate_main(["--db", str(db), "--no-llm"]) == 0
    con = sqlite3.connect(db)
    n1 = con.execute("SELECT count(*) FROM bar_purpose").fetchone()[0]
    assert n1 == con.execute("SELECT count(*) FROM bars").fetchone()[0]
    con.execute("UPDATE bar_purpose SET purpose='victim_likely', source='manual' WHERE idx=0 AND doc_sha256='biz'")
    con.commit()
    assert gate_main(["--db", str(db), "--no-llm", "--doc", "biz"]) == 0
    assert con.execute("SELECT count(*) FROM bar_purpose").fetchone()[0] == n1
    assert con.execute("SELECT purpose FROM bar_purpose WHERE idx=0 AND doc_sha256='biz'").fetchone()[0] \
        == "victim_likely"  # manual override kept
    labels = {r[0] for r in con.execute("SELECT purpose FROM bar_purpose")}
    assert labels <= {"victim_likely", "non_victim_likely", "uncertain", "staff_privacy"}
    rec = json.loads(con.execute("SELECT reasons FROM bar_purpose LIMIT 1").fetchone()[0])
    assert "reasons" in rec


def test_viewer_reads_bar_purpose(db):
    gate_main(["--db", str(db), "--no-llm"])
    from viewer.data import connect_ro, purpose_sql
    con = connect_ro(db)
    pexpr, rexpr, join = purpose_sql(con)
    assert pexpr == "bp.purpose" and rexpr == "bp.reasons"
    rows = con.execute(f"SELECT {pexpr} FROM bars b {join}").fetchall()
    assert all(r[0] for r in rows)
