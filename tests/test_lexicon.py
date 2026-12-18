"""Small checks for lexicon/ (no network; output checks skip if the build has not run)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from lexicon.build import _ocr_similar, person_hash
from lexicon.names import (email_local_parts, generate_variants, parse_participant, parse_person_name,
                           person_key, slug, split_header_value, variant_key)
from lexicon import textscan

OUT = Path(__file__).resolve().parent.parent / "data" / "lexicon"


def test_person_key_normalization():
    assert person_key("Élodie", "de Vries") == "elodie-de-vries"
    assert person_key("Fergus", "O'Malley") == "fergus-omalley"
    assert slug("Corwin-Ashby") == "corwin-ashby"
    assert variant_key("  HAROLD   Quïmby ") == "harold quimby"


@pytest.mark.parametrize("raw,first,last,form", [
    ("Harold Quimby", "Harold", "Quimby", "first_last"),
    ("Thistle, Martin L.", "Martin", "Thistle", "last_first"),
    ("MAVIS C ORTOLAN", "Mavis", "Ortolan", "upper"),
    ("harold quimby", "Harold", "Quimby", "first_last"),
    ("H. Quimby", "H.", "Quimby", "initial_last"),
    ("harold Q.", "Harold", "Q.", "first_initial"),
    ("Elodie de Vries", "Elodie", "de Vries", "first_last"),
    ("Petra T Lindqvist, Esq.", "Petra", "Lindqvist", "first_last"),
    ("Halvorsen, Greta J. (NO) (FBI)", "Greta", "Halvorsen", "last_first"),
])
def test_parse_names(raw, first, last, form):
    p = parse_person_name(raw)
    assert p is not None and (p.first, p.last, p.form) == (first, last, form)


@pytest.mark.parametrize("raw", ["Google Calendar", "[REDACTED]", "█████ ███", "Unnamed recipient",
                                 "Multiple redacted email addresses", "Wendel BrenqI", "Jane Doe",
                                 "Houzz Updates", "hqtravel@example.com", "Felicia"])
def test_reject_non_names(raw):
    assert parse_person_name(raw) is None


def test_participants_and_header_split():
    assert parse_participant("Tobias Wrenfield < twrenfield@example.com >") == ("Tobias Wrenfield", "twrenfield@example.com")
    assert parse_participant("<hqproject@example.org>") == ("", "hqproject@example.org")
    assert parse_participant("Ansel Brightwater <unknown>")[0] == "Ansel Brightwater"
    assert split_header_value("Pell, Oswin; Marrow, Delia") == ["Pell, Oswin", "Marrow, Delia"]
    assert split_header_value("MAVIS C ORTOLAN, Tobias Wrenfield, Ines Holloway") == [
        "MAVIS C ORTOLAN", "Tobias Wrenfield", "Ines Holloway"]


def test_variant_generation():
    kinds = {k for _, k in generate_variants("Oswin", "Pell")}
    assert {"full", "last", "first", "last_first", "initial_last"} <= kinds
    texts = {t for t, _ in generate_variants("Oswin", "Pell")}
    assert {"Oswin Pell", "Pell, Oswin", "O. Pell"} <= texts
    assert {"oswin.pell", "opell"} <= set(email_local_parts("Oswin", "Pell"))


def test_ocr_similarity():
    assert _ocr_similar("harrold", "harold")
    assert _ocr_similar("brennanlla", "brenn")
    assert not _ocr_similar("quimby", "ortolan")


def test_textscan_matches_token_sequences():
    textscan._KEYS = {"oswin pell": 0, "pell, oswin": 1, "pell": 2, "martin l. thistle": 3,
                      "hqtravel@example.com": 4}
    textscan._PREFIXES = {"oswin", "pell", "martin", "martin l"}
    hits = [v for v, _, _ in textscan.scan_text(
        "Call OSWIN PELL or Pell, Oswin. Martin L. Thistle wrote to hqtravel@example.com. Pellerin no.")]
    assert hits.count(0) == 1 and hits.count(1) == 1 and hits.count(3) == 1 and hits.count(4) == 1
    assert hits.count(2) == 2  # unigram counted inside both full-name forms, not inside "Pellerin"


@pytest.mark.skipif(not (OUT / "persons.parquet").exists(), reason="lexicon not built")
def test_outputs_consistent():
    p = pd.read_parquet(OUT / "persons.parquet")
    v = pd.read_parquet(OUT / "variants.parquet")
    ex = pd.read_parquet(OUT / "excluded_persons.parquet")
    assert p["person_key"].is_unique
    assert set(v["person_key"]) <= set(p["person_key"])
    # victim-context persons never appear in the default exports
    assert not p["victim_context"].any()
    assert not set(p["person_key"].map(person_hash)) & set(ex["person_hash"])
    assert "person_key" not in ex.columns and "display_name" not in ex.columns
    db = json.loads((OUT / "person_db.json").read_text())
    assert set(db) == {"names", "persons"}
    some = next(iter(db["names"].values()))[0]
    assert set(some) == {"person_id", "match_type", "tier"}
    assert "jeffrey-epstein" in db["persons"]
    assert db["names"]["epstein"]
