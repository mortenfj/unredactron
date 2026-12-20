"""Candidate generation (Phase 3): slot rules, pools, contact extraction. Synthetic data only."""
from __future__ import annotations

import collections

import numpy as np
import pandas as pd

from candidates import pool as P
from candidates.contacts import phone_forms, scan_text
from candidates.generate import blanks
from candidates.slots import ATTEMPTED, slot_type


def test_secret_numbers_never_attempted():
    for role in ("bank account number", "ABA routing number", "conference passcode", "credit card",
                 "recipient account number", "passport number", "SSN"):
        assert slot_type(role, "No:", None) == "skip:secret_number", role


def test_slot_types():
    assert slot_type("sender email address", "From:", None) == "email"
    assert slot_type("email", None, "@example.com") == "email_local"
    assert slot_type("email", "hq@", None) == "email_domain"
    assert slot_type("law firm phone number", "Tel:", None) == "phone"
    assert slot_type("office address line", None, None) == "address"
    assert slot_type("recipient name", "To:", None) == "name"
    assert slot_type("unclear", None, None) == "skip:other"
    assert set(ATTEMPTED) == {"name", "email", "email_local", "email_domain", "phone", "address"}


def test_blanks_email_parts():
    est = {"right_px": 10.0}
    assert blanks("email_local", "<", "@example.com>", est) == ("", "", "@")
    assert blanks("email", "mailto:", "]", est)[0] == ""
    assert blanks("name", "To:", None, {"right_px": None}) == (" ", "", None)


def test_dedupe_keeps_best_prior_and_blanks_shared_person():
    df = pd.DataFrame({"variant": ["Oswin Pell", "Oswin Pell", "O. Pell", "Pell"],
                       "person_key": ["oswin-pell", "oswin-pell", "oswin-pell", "x-pell"],
                       "prior": [3.0, 7.0, 1.0, 2.0], "source": ["lexicon"] * 4})
    pl = P._dedupe(df)
    assert pl.words == ["Oswin Pell", "Pell", "O. Pell"]
    assert pl.prior[0] == 7.0 and pl.person[0] == "oswin-pell"
    df2 = pd.concat([df, pd.DataFrame({"variant": ["Pell"], "person_key": ["oswin-pell"], "prior": [1.0],
                                       "source": ["lexicon"]})])
    assert P._dedupe(df2).person[list(P._dedupe(df2).words).index("Pell")] == ""


def test_persons_in(monkeypatch):
    idx = {"oswin pell": frozenset({"oswin-pell"}), "pell oswin": frozenset({"oswin-pell"}),
           "delia marrow": frozenset({"delia-marrow"})}
    monkeypatch.setattr(P, "name_index", lambda lex=P.LEX: idx)
    assert P.persons_in("From: Pell, Oswin <[bar]>") == {"oswin-pell"}
    assert P.persons_in("Délia  MARROW email address") == {"delia-marrow"}
    assert P.persons_in("Pell wrote") == set()


def test_phone_forms_and_scan():
    assert phone_forms("+1 212-555-0199") == [("+1 212-555-0199", "phone"), ("212-555-0199", "phone_no_cc"),
                                               ("555-0199", "phone_local")]
    ph, ad, seen = collections.Counter(), collections.Counter(), set()
    scan_text("Tel (212) 555-0147. 1200 North Elm Street, Suite 400, Springfield, IL 62701. "
              "Acct 1234-5678-9012.", ph, ad, seen)
    assert ("(212) 555-0147", "phone") in ph
    assert not any("9012" in s for s, _ in ph)                 # long digit runs are not phones
    assert ("1200 North Elm Street, Suite 400", "street") in ad
    assert ("Springfield, IL 62701", "city_line") in ad


def test_visible_label_beats_role():
    assert slot_type("attorney email address", "Facsimile:", None) == "phone"
    assert slot_type("contact phone", "E-mail:", None) == "email"
    assert slot_type("account number", "Tel:", None) == "skip:secret_number"   # secrets still first


def test_ocr_garbled_addresses_dropped():
    import pandas as pd
    from candidates.pool import drop_ocr_noise
    att = pd.DataFrame({"person_key": ["a", "a", "b", "c", "c"],
                        "variant": ["holidayhq@mail.test", "ho1idayhq@mail.test", "olidayhqrolidayhq@mail.test",
                                    "rare.name@mail.test", "holidayhq@other.test"],
                        "n_total": [5000, 40, 12, 3, 2]})
    kept = set(drop_ocr_noise(att).variant)
    assert kept == {"holidayhq@mail.test", "rare.name@mail.test", "holidayhq@other.test"}


def test_pool_keeps_owners_and_doc_counts():
    import pandas as pd
    from candidates.pool import _dedupe
    df = pd.DataFrame({"variant": ["Dana Vale", "Dana Vale", "dvale@mail.test"],
                       "person_key": ["dana-vale", "dana-vale-2", "dana-vale"],
                       "prior": [50.0, 10.0, 0.5], "source": ["lexicon", "lexicon", "lexicon_generated"],
                       "n_docs": [12, 3, 0]})
    pl = _dedupe(df)
    i, j = pl.words.index("Dana Vale"), pl.words.index("dvale@mail.test")
    assert pl.person[i] == "" and pl.owners[i] == "dana-vale|dana-vale-2" and pl.n_docs[i] == 12
    assert pl.owners[j] == "dana-vale" and pl.n_docs[j] == 0


def test_flank_shape_filter():
    from candidates.flank import shape_ok
    assert shape_ok("email", "<dana.vale@mail.test>") == "dana.vale@mail.test"
    assert shape_ok("email_local", "dana.vale@mail.test") == "dana.vale"
    assert shape_ok("email", "/td></tr><tr><td") is None
    assert shape_ok("phone", "(555) 010-4477") == "(555) 010-4477"
    assert shape_ok("phone", "</u></change>") is None
    assert shape_ok("name", "Dana Vale") == "Dana Vale"
    assert shape_ok("name", "L.L.P.") is None and shape_ok("name", "320 East 82nd Street") is None
    assert shape_ok("address", "12 Harbor Street") == "12 Harbor Street"


# ---------------------------------------------------------------------------- width tables
SYNTH_WORDS = ["Oswin Pell", "o.pell", "opell@example.org", "Tavi Quorne", "AVAWAY", "To:", "Yvette",
               "office", "fifty", "x", "W.", "llama-77@sample.net", "Quill, Brann", "(Ferro)", "ÆØÅ dæk",
               "naïve", "Ťomáš Ľuboš", "שלום", "a b", "\u201cQuote\u201d", "LT.Vy", "Py"]


def test_width_table_matches_dictionary_exactly(tmp_path):
    from bench.widths import Dictionary
    from candidates import widths as W
    from render.autofit import spec_for

    enc = W.Encoding(SYNTH_WORDS, cache=tmp_path)
    joins = [("", "", None), (" ", "", None), (" ", " ", "x"), ("", "", "@"), ("<", ">", ","), (" ", "", "."),
             ("", " ", "T"), ("(", ")", None)]
    for font, size in [("times", 16.0), ("times", 13.333), ("times_bold", 17.5), ("arial", 14.667),
                       ("calibri", 14.667), ("calibri", 20.0), ("courier", 13.0)]:
        spec = spec_for(font, size)
        ref = Dictionary(SYNTH_WORDS, spec)
        fast = W.fast_dictionary(SYNTH_WORDS, spec, enc)
        assert np.array_equal(ref.iso, fast.iso), (font, size)
        for j in joins:
            assert np.array_equal(ref.gap_widths(*j), fast.gap_widths(*j)), (font, size, j)


def test_width_cache_roundtrip(tmp_path):
    from candidates import widths as W
    from render.autofit import spec_for

    spec = spec_for("calibri", 15.0)
    a = W.Encoding(SYNTH_WORDS, cache=tmp_path)
    va = W.validity(a, spec)
    assert list(tmp_path.glob("*-valid.npy")) and list(tmp_path.glob("*-pid.npy"))
    b = W.Encoding(SYNTH_WORDS, cache=tmp_path)          # loaded from disk
    assert b.pairs == a.pairs and np.array_equal(b.pid, a.pid) and np.array_equal(b.off, a.off)
    assert np.array_equal(W.validity(b, spec), va)
    assert not va[SYNTH_WORDS.index("שלום")]            # right-to-left: laid out in full instead
    c = W.Encoding(SYNTH_WORDS + ["Zed"], cache=tmp_path)  # other content -> other key
    assert c.key != a.key


def test_pool_cache_roundtrip(tmp_path, monkeypatch):
    lex = tmp_path / "lex"
    lex.mkdir()
    pd.DataFrame({"person_key": ["oswin pell", "tavi quorne"], "confidence": ["high", "medium"],
                  "ocr_suspect_of": [None, None], "victim_context": [False, False],
                  "emails": [["opell@example.org"], []]}).to_parquet(lex / "persons.parquet")
    pd.DataFrame({"person_key": ["oswin pell", "oswin pell", "tavi quorne", "tavi quorne"],
                  "variant": ["Oswin Pell", "Pell", "Tavi Quorne", "Pell"],
                  "kind": ["full", "last", "full", "last"], "attested": [True, True, True, False],
                  "generated": [False, False, False, True], "n_total": [5, 3, 2, 0],
                  "n_text_docs": [4, 2, 1, 0]}).to_parquet(lex / "variants.parquet")
    monkeypatch.setattr(P, "POOL_CACHE", tmp_path / "cache")
    P.pool.cache_clear()
    try:
        a = P.pool("name", lex)
        assert len(list((tmp_path / "cache").glob("name-*.parquet"))) == 1
        P.pool.cache_clear()
        b = P.pool("name", lex)
    finally:
        P.pool.cache_clear()
    ref = P.build_pool("name", lex)
    for pl in (a, b):
        assert pl.words == ref.words
        for f in ("source", "person", "prior", "n_docs", "owners"):
            assert getattr(pl, f).tolist() == getattr(ref, f).tolist(), f


def test_audit_flags(monkeypatch):
    import candidates.audit as A
    idx = ({"dana.vale@mail.test": 400, "ho1idayhq@mail.test": 3, "holidayhq@mail.test": 900},
           {"mail.test": [("dana.vale", 400), ("ho1idayhq", 3), ("holidayhq", 900)]},
           {"dana.vale": {"mail.test"}, "ho1idayhq": {"mail.test"}, "holidayhq": {"mail.test"}})
    monkeypatch.setattr(A, "_email_index", lambda: idx)
    monkeypatch.setattr(A, "_tlds", lambda: frozenset({"test", "com"}))
    seen = {"n_docs": 5, "person": "p", "source": "lexicon"}
    assert "garbled" in A.flags("ho1idayhq@mail.test", "email", seen)            # near copy of a 300x commoner address
    assert "garbled" not in A.flags("dana-vale@mail.test", "email", {"n_docs": 0})  # generated format guess
    assert "garbled" in A.flags("dana@mail.corn", "email", seen)                  # unknown TLD
    assert "domain_mismatch" in A.flags("dana.vale@other.com", "email", {"n_docs": 0})
    assert "garbled" in A.flags("Dana Vale Vale", "name", seen)
    assert A.flags("Dana Vale", "name", seen) == set()


# ------------------------------------------------------------------ cand-v7: tiers, ranking, leave-doc-out
def test_fit_quality_is_worst_measured_side():
    from candidates.generate import fit_quality
    assert fit_quality({"left_quality": "exact", "right_quality": "good"}) == "good"
    assert fit_quality({"left_quality": "exact", "right_quality": None}) == "exact"
    assert fit_quality({"left_quality": "fair", "right_quality": "poor"}) == "poor"
    assert fit_quality({}) is None


def test_tiers_need_positive_llr_where_pixels_apply():
    from candidates.generate import (TIER_PLAUSIBLE, TIER_SUPPORTED, TIER_WIDTH, assign_tiers)
    seen = [True, True, True, False, True]
    ctx = [True, True, False, False, True]
    doc = [False, False, False, False, False]
    llr = [2.0, -1.0, -5.0, -5.0, np.nan]
    off = assign_tiers(seen, ctx, doc, llr, False)
    assert off.tolist() == [TIER_PLAUSIBLE, TIER_PLAUSIBLE, TIER_PLAUSIBLE, TIER_WIDTH, TIER_PLAUSIBLE]  # no pixels: never supported
    on = assign_tiers(seen, ctx, doc, llr, True)
    # llr > 0 needed for supported; unscored (NaN) cannot be supported; llr < -3 caps at plausible
    assert on.tolist() == [TIER_SUPPORTED, TIER_PLAUSIBLE, TIER_PLAUSIBLE, TIER_WIDTH, TIER_PLAUSIBLE]


def test_rank_score_pixels_order_within_tier():
    from candidates.generate import rank_score
    err = np.array([0.1, 0.1, 0.1])
    s = rank_score(err, 0.2, np.array([4.0, -2.0, np.nan]), [3, 3, 3], [1, 1, 1], [False] * 3, [False] * 3)
    assert s[0] > s[2] > s[1]       # unscored = no pixel evidence either way
    w = {"docs": 1.0, "prior": 0.0, "ctx": 5.0, "onpage": 0.0, "pixels": 1.0}
    s2 = rank_score(err, 0.2, np.full(3, np.nan), [0, 10, 0], [1, 1, 1], [False, False, True], [False] * 3, w)
    assert s2[2] > s2[1] > s2[0]    # context person, then corpus documents
    s3 = rank_score(err, 0.2, np.array([4.0, 0.0, 0.0]), [0] * 3, [1, 1, 1], [False] * 3, [False] * 3,
                    {**w, "pixels": 0.0})
    assert s3[0] == s3[1]           # pixel weight 0 switches the pixel term off


def test_e2e_split_is_fixed_by_document():
    from candidates.e2e import split_of
    shas = [f"{i:064x}" for i in range(400)]
    a = [split_of(s) for s in shas]
    assert a == [split_of(s) for s in shas]
    assert 150 < a.count("tune") < 250


def test_leave_doc_out_view(monkeypatch):
    from candidates import loo as L
    v = pd.DataFrame({"person_key": ["oswin pell", "tavi quorne", "tavi quorne"],
                      "variant": ["Oswin Pell", "Tavi Quorne", "T. Quorne"],
                      "variant_key": ["oswin pell", "tavi quorne", "t. quorne"],
                      "kind": ["full", "full", "initial_last"], "attested": [True, True, False],
                      "n_total": [3, 1, 0], "n_text_docs": [2, 1, 0]})
    pl = P.Pool(["Oswin Pell", "Tavi Quorne", "T. Quorne"], np.array(["lexicon", "lexicon", "lexicon_generated"], object),
                np.array(["oswin pell", "tavi quorne", "tavi quorne"], object), np.array([3.0, 1.0, 0.1]),
                np.array([2, 1, 0]), np.array(["oswin pell", "tavi quorne", "tavi quorne"], object))
    occ = pd.DataFrame({"doc": ["00000001", "00000001", "00000002"],
                        "variant_key": ["oswin pell", "tavi quorne", "oswin pell"], "n": [2, 1, 1]})
    ment = pd.DataFrame({"doc": [], "person_key": [], "variant_key": [], "n": []})
    monkeypatch.setattr(L, "_variants", lambda: v)
    monkeypatch.setattr(L, "_text_occ", lambda: (occ, occ.groupby("doc").indices))
    monkeypatch.setattr(L, "_mentions", lambda: (ment, {}))
    monkeypatch.setattr(P, "pool", lambda slot, lex=None: pl)
    L._sources.cache_clear()
    L._word_index.cache_clear()
    try:
        a = L.view("name", "EFTA00000001.pdf")
        b = L.view("name", "vol00009-efta00000003-pdf")
    finally:
        L._sources.cache_clear()
        L._word_index.cache_clear()
    # attested only in the test doc -> dropped, and the person's generated forms with it
    assert a.keep.tolist() == [True, False, False]
    assert a.n_docs[0] == 1 and a.prior[0] == 1.0
    assert b.keep.all() and b.n_docs.tolist() == [2, 1, 0]
    assert L.doc_key("vol00009-efta00000003-pdf") == "EFTA00000003"


def test_caps_line_and_nodot_initial():
    import pandas as pd
    from candidates import pool as P
    assert P.is_caps_line("TO: HAROLD EXAMPLE, ACME LLC")
    assert not P.is_caps_line("To: Harold Example")
    assert not P.is_caps_line("TO:")                      # too few letters
    v = pd.DataFrame({"person_key": ["harold-example"] * 2, "variant": ["Harold Q. Example", "Harold Example"],
                      "kind": ["full_middle", "full"], "attested": [True, True]})
    r = P.name_rows(v)
    assert "Harold Q Example" in set(r.variant)
    assert not bool(r.attested[r.variant == "Harold Q Example"].iloc[0])


def test_doubled_token_runs_and_name_garble_rule():
    from candidates import audit as A
    from candidates import pool as P
    assert P._doubled_token("Harold Quimby Quimby") and P._doubled_token("Ann Lee Ann Lee")
    assert not P._doubled_token("Harold Hartley Quimby")
    assert "garbled" in A.flags("Ann Lee Ann Lee", "name", {"n_docs": 2})
    assert "garbled" in A.flags("Quimbyquimby", "name", {"n_docs": 2})
    assert "garbled" not in A.flags("Rolando Rolandez Pell", "name", {"n_docs": 2})   # shared prefix, two names


def test_e2e_bar_fractional_rows_and_ingest_box():
    import numpy as np
    from candidates import e2e
    g = np.full((20, 40), 255, np.uint8)
    out = e2e.paint_bar(g, 5.0, 30.0, 4.4, 12.6)
    assert out[8, 10] == 0 and out[2, 10] == 255
    assert 100 < out[4, 10] < 180            # row 4 is 60% covered
    assert 100 < out[12, 10] < 180           # row 12 is 60% covered
    assert e2e.ingest_rows(4.4, 12.6) == (5, 12)
    old = e2e.BAR_STYLE
    try:
        e2e.BAR_STYLE = "ink"
        assert e2e.bar_rows("times", 16.0, 50, (38, 54)) == (37, 55)
        e2e.BAR_STYLE = "line_box"
        y0, y1 = e2e.bar_rows("times", 16.0, 50, (38, 54))
        assert 35.5 < y0 < 36.5 and 53.0 <= y1 < 53.6      # Times line box: ~14.2 px up, ~3.4 px down
    finally:
        e2e.BAR_STYLE = old


def test_e2e_edge_errors_only_touch_partial_edge_pixels():
    import numpy as np
    from candidates import e2e
    g = e2e.paint_bar(np.full((20, 40), 255, np.uint8), 5.3, 30.6, 4.4, 12.6)
    old_p = e2e.EDGE_ERR_P
    try:
        e2e.EDGE_ERR_P = 1.0
        out = e2e.edge_errors(g, 5.3, 30.6, 4.4, 12.6, seed=3)
    finally:
        e2e.EDGE_ERR_P = old_p
    d = out.astype(int) - g.astype(int)
    assert (d[8, 10:25] == 0).all() and (d[0:3] == 0).all()            # interior and paper untouched
    assert (np.abs(d[4, 10:25]) >= 3).all() and (np.abs(d[4, 10:25]) <= 8).all()   # top partial row offset
    assert d[8, 5] != 0 and d[8, 30] != 0                                # left/right partial columns offset


def test_contact_info_role_is_not_a_name_slot():
    from candidates.slots import slot_type
    assert slot_type("Quillan Ames contact info", "Ames:", "Work:") == "skip:contact_info"
    assert slot_type("contact person at the bank", "Attn:", None) == "name"


def test_blanks_honour_the_estimates_suffix_and_justified_right():
    from candidates.generate import blanks
    est = {"left_px": 10.0, "right_px": 90.0, "prefix": "", "suffix": "", "justified_right": True}
    assert blanks("name", "to", "Smith", est) == ("", "", None)
    assert blanks("name", "to", "Smith", {"left_px": 10.0, "right_px": 90.0}) == (" ", " ", "S")
