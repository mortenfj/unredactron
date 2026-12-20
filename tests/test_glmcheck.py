import numpy as np

from candidates import glmcheck as C
from render.autofit import OWord


def test_context_marks_target_and_other_bars_and_masks_tokens():
    words = [OWord(0, "From:", 10, 10, 40, 20, 1), OWord(1, "Alex", 45, 10, 70, 20, 1),
             OWord(2, "Hello", 10, 30, 40, 40, 2), OWord(3, "Quillan,", 45, 30, 90, 40, 2),
             OWord(4, "Thanks", 10, 50, 50, 60, 3)]
    bars = [{"x": 75, "y": 10, "w": 60, "h": 10, "line_id": 1}, {"x": 60, "y": 50, "w": 30, "h": 10, "line_id": 3}]
    txt = C.context_text(words, bars, (1, 75.0, 135.0), {"quillan"})
    assert txt.splitlines() == ["From: Alex [TARGET]", "Hello [REDACTED]", "Thanks [REDACTED]"]


def test_parse_normalises_and_rejects_bad_replies():
    p, none = C.parse({"p": [0.5, 0.3], "none": 0.2}, 2)
    assert np.allclose(p, [0.5, 0.3]) and abs(none - 0.2) < 1e-9
    p, none = C.parse({"p": [2, 0], "none": 0}, 2)
    assert np.allclose(p, [1.0, 0.0])
    assert C.parse({"p": [0.5]}, 2) is None and C.parse({"x": 1}, 2) is None


def test_prompt_lists_candidates_in_order():
    pr = C.build_prompt("ctx [TARGET]", "email", ["a@x.org", "b@y.org"])
    assert "1. a@x.org\n2. b@y.org" in pr and "an email address" in pr


def test_truth_tokens_mask_substrings_not_generic_parts():
    assert C.truth_tokens("jane.quillan@gmail.com") == {"jane", "quillan"}
    words = [OWord(0, "cc:", 10, 10, 30, 20, 1), OWord(1, "jquillan@x.org", 35, 10, 90, 20, 1)]
    assert "jquillan" not in C.context_text(words, [], (1, 200.0, 220.0), {"quillan"})


def test_viewer_glm_opinion_only_when_candidates_unchanged():
    import json
    import sqlite3
    from viewer import data as D
    con = sqlite3.connect(":memory:")
    con.row_factory = sqlite3.Row
    con.execute(C.GLM_DDL)
    con.execute("INSERT INTO bar_glmcheck VALUES ('s',0,1,?,?,?,?,?,?,0)",
                (C.PROMPT_VERSION, "cand-v8", json.dumps(["ann", "bob"]), json.dumps([0.6, 0.3]), 0.1, "fits"))
    cur = [{"text": "ann", "fits": True}, {"text": "bob", "fits": True}, {"text": "cy", "fits": False}]
    g = D.glm_opinion(con, "s", 0, 1, cur)
    assert g["p"] == {"ann": 0.6, "bob": 0.3} and g["none"] == 0.1
    assert D.glm_opinion(con, "s", 0, 1, [{"text": "bob", "fits": True}, {"text": "ann", "fits": True}]) is None
    assert D.glm_opinion(con, "s", 0, 2, cur) is None
