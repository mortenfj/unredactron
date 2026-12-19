"""Address / name hygiene for the lexicon (lexicon/hygiene.py and its use in lexicon/build.py).

All names, addresses and domains here are synthetic."""

import pandas as pd

from lexicon import build
from lexicon.hygiene import (canonical_domains, cluster_addresses, garble_family, glued_name_token, junk_reason,
                             skeleton, wrong_owner_garbles)
from lexicon.names import parse_person_name


def test_skeleton_folds_ocr_confusions():
    assert skeleton("rnarrow") == skeleton("marrow")
    assert skeleton("c1aire") == skeleton("claire") == skeleton("daire")
    assert skeleton("vvren") == skeleton("wren")
    assert skeleton("harb0rlight") == skeleton("harborlight")
    assert skeleton("tidevvater") == skeleton("tidewater")
    assert skeleton("oswin") != skeleton("delia")


def test_junk_reason():
    assert junk_reason("oswin.pell@postbox.com") is None
    assert junk_reason("delia_marrow@tidewater.co.uk") is None
    assert junk_reason("mailtooswin@postbox.com") == "local_glued"
    assert junk_reason("malltooswin@postbox.com") == "local_glued"
    assert junk_reason("oswinpostbox.com@postbox.com") == "local_glued"
    assert junk_reason("oswin=20pell@postbox.com") == "local_qp"
    assert junk_reason("oswin pell@postbox.com") == "local_chars"
    assert junk_reason("redacted@postbox.com") == "placeholder"
    assert junk_reason("oswin@example.com") == "placeholder"
    assert junk_reason("oswin@postbox.corn") == "tld"
    assert junk_reason("oswin@postbox.corn", check_tld=False) is None
    assert junk_reason("oswin@postbox.comj") == "tld"
    assert junk_reason("oswin@postbox.museum") is None
    assert junk_reason("oswin@postbox.comxdeliaellpostmail.com") == "domain"
    assert junk_reason("oswin@-postbox.com") == "domain"


def test_canonical_domains():
    counts = {"postmail.com": 100_000, "pastel.com": 5_000, "rnail.org": 900, "postrnail.com": 400,
              "postmail.corn": 300, "postmaii.com": 30, "postmall.com": 2, "acme.com": 40, "acme.corn": 3,
              "acme.cm": 2, "postmail.co.uk": 50, "mail.com": 80, "zeta.corn": 1}
    cmap = canonical_domains(counts, top=5)
    assert cmap["postrnail.com"] == "postmail.com"      # skeleton equal, even inside the top list
    assert cmap["postmail.corn"] == "postmail.com"
    assert cmap["postmaii.com"] == "postmail.com"       # skeleton equal
    assert cmap["postmall.com"] == "postmail.com"       # Levenshtein 1 at >= 200x
    assert cmap["acme.corn"] == "acme.com" and cmap["acme.cm"] == "acme.com"
    assert "pastel.com" not in cmap and "acme.com" not in cmap
    assert "mail.com" not in cmap                       # real look-alike, whitelisted
    assert "zeta.corn" not in cmap                      # no zeta.com: left for the TLD junk check


def test_cluster_same_domain_garbles():
    counts = {"harborlight@postmail.com": 5_000, "harborlignt@postmail.com": 3,   # Levenshtein
              "harb0rlight@postmail.com": 40,                                        # skeleton at >= 10x
              "oswinharborllght@postmail.com": 2,                                    # glued prefix
              "delia.marrow@postmail.com": 300, "delia.marow@postmail.com": 2,
              "dmarrow@postmail.com": 100}                                           # unrelated, kept
    merge, flag = cluster_addresses(counts)
    assert merge["harborlignt@postmail.com"][0] == "harborlight@postmail.com"
    assert merge["harb0rlight@postmail.com"] == ("harborlight@postmail.com", "skeleton")
    assert merge["oswinharborllght@postmail.com"] == ("harborlight@postmail.com", "glued")
    assert merge["delia.marow@postmail.com"][0] == "delia.marrow@postmail.com"
    assert "dmarrow@postmail.com" not in merge and "harborlight@postmail.com" not in merge
    assert not flag


def test_cluster_near_and_far_domain():
    counts = {"harborlight@postmail.com": 5_000,
              "harborlight@postrnaii.com": 4,          # garbled domain -> merge (near domain)
              "harborlignt@xpostmail.com": 2,          # name glued on the domain -> merge
              "harborlight@tidewater.com": 3,          # exact local part elsewhere: may be an alias
              "ueharborlightue@tidewater.com": 3,      # glued garble at an unrelated domain -> flag
              "oswin.harborlight@tidewater.com": 2,    # first.hub: real pattern, not flagged
              "harborlightm@tidewater.com": 2}         # hub + initial: real pattern, not flagged
    merge, flag = cluster_addresses(counts)
    assert merge["harborlight@postrnaii.com"] == ("harborlight@postmail.com", "near_skeleton")
    assert merge["harborlignt@xpostmail.com"][0] == "harborlight@postmail.com"
    assert "harborlight@tidewater.com" not in merge and "harborlight@tidewater.com" not in flag
    assert flag["ueharborlightue@tidewater.com"] == ("harborlight@postmail.com", "xdomain_glued")
    assert "oswin.harborlight@tidewater.com" not in flag
    assert "harborlightm@tidewater.com" not in flag


def test_glued_name_tokens():
    assert glued_name_token("Pellgmailcom")
    assert glued_name_token("Marrowmaitcom")
    assert glued_name_token("Mailtooswin")
    assert glued_name_token("Pellcorn")
    hubs = frozenset({"harborlight"})
    assert glued_name_token("Oharborlight", hubs)
    assert not glued_name_token("Harborlight", hubs)   # equal to a local part: may be a real name
    assert not glued_name_token("Ismail")
    assert not glued_name_token("Corn")
    assert parse_person_name("Oswin Pellgmailcom") is None
    assert parse_person_name("Oswin Pellgmailcom", reject_glued=False) is not None
    assert parse_person_name("Ismail Quimby") is not None
    assert parse_person_name("Delia Corn") is not None


def _mentions(rows):
    return pd.DataFrame(rows, columns=["display", "address", "source", "n"])


def test_build_hygiene_rehomes_garbles():
    m = _mentions([
        ("Oswin Pell", "harborlight@postmail.com", "email_header", 400),
        ("Delia Marrow", "harborlignt@postmail.com", "doc_header", 6),          # garble glued to Delia
        ("Delia Marrow", "uqharborlightuq@tidewater.com", "doc_header", 5),     # far-domain garble
        ("Delia Marrow", "delia.marrow@tidewater.com", "email_header", 30),
        ("Ines Holloway", "ines=20holloway@tidewater.com", "doc_header", 3),    # quoted-printable junk
        ("", "oswin.pell@postmail.corn", "doc_header", 2),                      # rare domain garble
        ("Oswin Pellharborlight", "", "doc_header", 2),                         # phantom person
        ("Tobias Wrenfield", "", "email_header", 3),
    ])
    m, hyg = build.clean_addresses(m)
    addrs = set(m["address"]) - {""}
    assert "harborlignt@postmail.com" not in addrs and "ines=20holloway@tidewater.com" not in addrs
    assert "oswin.pell@postmail.com" in addrs
    assert hyg["stats"]["junk_dropped"] == {"local_qp": 1}
    assert hyg["stats"]["garbles_merged"]
    assert "uqharborlightuq@tidewater.com" in hyg["flag"]
    assert "harborlight" in hyg["hubs"]
    m, info = build.resolve(m, hyg)
    ak = info["addr_key"]
    assert ak["harborlight@postmail.com"] == "oswin-pell"
    assert ak["delia.marrow@tidewater.com"] == "delia-marrow"
    assert ak["oswin.pell@postmail.com"] == "oswin-pell"
    # the far-domain garble does not make Delia its owner; it is kept as a hint on the hub owner
    assert "uqharborlightuq@tidewater.com" not in ak
    assert info["suspects"] == {"uqharborlightuq@tidewater.com": "oswin-pell"}
    assert info["parsed"]["Oswin Pellharborlight"] is None
    assert info["stats"]["phantom_displays_rejected"] == 1


def test_far_domain_garble_kept_when_local_names_owner():
    m = _mentions([
        ("Oswin Pell", "harborlight@postmail.com", "email_header", 400),
        ("Delia Marrow", "deliaharborlight@tidewater.com", "email_header", 5),
    ])
    m, hyg = build.clean_addresses(m)
    assert "deliaharborlight@tidewater.com" in hyg["flag"]
    m, info = build.resolve(m, hyg)
    assert info["addr_key"]["deliaharborlight@tidewater.com"] == "delia-marrow"
    assert not info["suspects"]


def test_ocr_suspect_skeleton_twins():
    p = pd.DataFrame({"person_key": ["delia-marrow", "dclia-rnarrow", "oswin-pell", "osvvin-peii",
                                     "ltta-quimby", "itta-quimby"],
                      "first": ["Delia", "Dclia", "Oswin", "Osvvin", "Ltta", "Itta"],
                      "last": ["Marrow", "Rnarrow", "Pell", "Peii", "Quimby", "Quimby"],
                      "n_mentions": [300, 5, 400, 30, 500, 10]})
    mixed = {"delia-marrow", "oswin-pell", "itta-quimby"}
    res = dict(zip(p["person_key"], build._ocr_suspects(p, mixed)))
    assert res["dclia-rnarrow"] == "delia-marrow"
    assert res["osvvin-peii"] == "oswin-pell"
    assert res["delia-marrow"] is None and res["oswin-pell"] is None
    # the frequent form looks like the garble (not mixed case, OCR-looking): do not flag the clean one
    assert res["itta-quimby"] is None


def test_quality_helpers():
    locs = ["harborlight", "harborlignt", "xxharborlightxx", "harb0rlight", "deliamarrow"]
    assert garble_family(locs, "harborlight") == [0, 1, 2, 3]
    emails = [("harborlight@postmail.com", "oswin-pell", 1000), ("harborllght@postmail.com", "delia-marrow", 5),
              ("harb0rlight@tidewater.com", "ines-holloway", 3), ("harborlight@tidewater.com", "oswin-pell", 4),
              ("delia.marrow@tidewater.com", "delia-marrow", 30)]
    assert wrong_owner_garbles(emails) == 2
