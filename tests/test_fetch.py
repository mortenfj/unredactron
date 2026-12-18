from corpus.fetch import Target, derive_url, quote_url


def t(batch, url=None, name="EFTA00037366.pdf"):
    return Target(original_filename=name, release_batch=batch, jmail_id="x", source_url=url, expected_bytes=None)


def test_source_url_wins():
    assert derive_url(t("VOL00009", "https://example/x.pdf")) == ("https://example/x.pdf", "source_url")


def test_derived_from_volume_batches():
    base = "https://www.justice.gov/epstein/files/DataSet 8/EFTA00037366.pdf"
    for batch in ("VOL00008", "VOL00008-2", "VOL00008-OFFICIAL-DOJ-LATEST"):
        assert derive_url(t(batch)) == (base, "derived")
    assert derive_url(t("DataSet11"))[0].endswith("/DataSet 11/EFTA00037366.pdf")


def test_unknown_batch_has_no_url():
    assert derive_url(t("batch-3")) == (None, "none")


def test_quote_url_encodes_spaces_only_in_path():
    assert quote_url("https://www.justice.gov/epstein/files/DataSet 8/a.pdf") == \
        "https://www.justice.gov/epstein/files/DataSet%208/a.pdf"
