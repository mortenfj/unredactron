# lexicon: person list built from the corpus (roadmap Phase 3.1)

Builds the list of people who appear **unredacted** in the jmail archive, every
surface form they are written in, and where/when each form occurs. Candidate
generation (Phase 3) uses it as its first source; locality weighting uses the
per-variant batch/thread/date statistics and the mention tables.

```bash
uv run python -m lexicon.build             # full build, ~15-25 min on 8 cores (needs ~470 MB documents-full cache)
uv run python -m lexicon.build --no-docs   # metadata only (people, imessage, email headers), ~4 min
uv run python -m lexicon.quality sample --n 100     # random persons for a hand precision check
uv run python -m lexicon.quality candidates         # compare with candidates.csv
uv run pytest tests/test_lexicon.py
```

## Sources

| source | what | creates persons? |
|---|---|---|
| `people` | jmail `people.parquet` (rekognition, contact filter, email resolution) | yes |
| `imessage` | conversation names and sender names | yes |
| `email_header` | sender/to/cc/bcc of non-promotional emails in `emails-slim` ("Name <addr>", bare names, "Last, First", bare addresses) | yes |
| `doc_header` | `From:/To:/Cc:/Bcc:/Sent by:` lines inside `documents-full` text (plain, `**bold**`, markdown table rows) | yes |
| `doc_honorific` | `Mr./Ms./Dr./Judge/Agent/President ... First [M.] Last` in document text | multi-token only; `Ms. Last` only attests a surname for existing persons |
| `candidates_csv` | the hand-made `candidates.csv` ("A/B" entries split) | yes (flagged by `n_candidates_csv`) |
| `doc_text` | count pass: every variant string found as a capitalized token sequence in document text | no (statistics only) |

## person_key (contract for context/, compare/, ...)

```python
from lexicon.names import person_key, parse_person_name
person_key("Élodie", "de Vries")              # 'elodie-de-vries'
parse_person_name("Thistle, Martin L.").key   # 'martin-thistle'
```

* `person_key = slug(first) + "-" + slug(last)`.
* `slug`: Unicode NFKD, accents dropped, curly quotes -> `'`, lowercase, apostrophes removed
  (`O'Brien` -> `obrien`), every other run of non `[a-z0-9]` -> `-`, trimmed.
* `first` = first given-name token. `last` = final token **plus preceding lowercase particles**
  (de, da, van, von, der, del, della, di, du, la, le, bin, ibn, al, el, ten, ter, st)
  and hyphenated parts (`Corwin-Ashby`).
* Not part of the key: middle names / initials, suffixes (Jr, Sr, II, III, Esq, MD, PhD ...),
  parentheticals (`(FBI)`, `[Contractor]`), case.
* "Last, First [M.]" is swapped before keying. ALL-CAPS and all-lowercase tokens are title-cased.
* Nicknames: `Tom Pell` is keyed to `thomas-pell` **only if** the formal form with the same
  surname is attested in the corpus (map in `names.NICKNAMES`); otherwise it keeps its own key.
* Initial-only forms (`J. Epstein`, `jeffrey E.`) never create persons; they attach to the person
  with that surname + initial (or first name + last initial) when that person has >= 80% of the
  mentions among the possible matches.
* Addresses: an address belongs to the person whose full-name display pairs with it in >= 60% of
  occurrences; display strings that are not full names on such an address become `display_alias`.
* Collisions: two different people with the same first+last share a key (by design; the key is a
  name key, not an identity). The jmail `people.id` slugs use the same scheme for simple names, so
  `people.id` usually equals the person_key (e.g. `jeffrey-epstein`).
* OCR variants (`Jefffrey Epstein`) are kept as their own persons with
  `ocr_suspect_of = <dominant key>` and `confidence = low`; filter on it.
* Excluded persons are referenced only as `person_hash = sha1(person_key)[:16]`
  (`lexicon.build.person_hash`).

## Outputs (`data/lexicon/`)

* `persons.parquet` - person_key, first, last, middle, display_name, `n_<source>` counts,
  sources, n_sources, n_threads, first_seen/last_seen (email dates), emails, n_text_full,
  n_mentions, ocr_suspect_of, victim_near, victim_docs, n_text_specific, n_docs_specific,
  victim_near_share, victim_doc_share, public_figure, victim_context (always false here), tier (1-3), confidence (low/medium/high).
* `variants.parquet` - one row per (person_key, variant_key):
  `variant` (display text), `variant_key` (casefolded lookup key), `kind`
  (full, full_middle, last_first, initial_last, first_initial, first, last, title_last, nickname,
  nickname_full, display_alias, email, email_local, email_local_generated), `generated` (made by
  `names.generate_variants`), `attested` + `attested_in` (comma list of sources where the exact key was
  seen), `n_attributed` (mentions attributed to this person in headers/people/imessage/honorifics),
  `n_text` / `n_text_docs` / `n_text_upper` (occurrences of the string in document text, shared by
  every person with that key; upper = written in capitals), `n_threads`, `batches` (JSON
  batch -> count; email batches are `emails-<n>`, documents use `documents.release_batch`),
  `first_seen`/`last_seen`, `n_persons_sharing` (ambiguity of the string), victim_near, victim_docs.
  Case is not part of `variant_key`, so the ALL-CAPS form is the same row (see `n_text_upper`).
  Generated nicknames are kept only when attested.
* `mentions.parquet` - every attributed mention: person_key, variant_key, source, role
  (sender/to/cc/bcc, honorific, ...), thread_id (emails_slim.doc_id or documents.id), batch, date, n.
  This is the table to join for "same thread / batch / week" weighting.
* `text_occurrences.parquet` - document-level hits of multi-token variants: variant_key, doc_id, batch, n.
* `person_db.json` - reference `unredact` person database schema (`names` lowercased variant ->
  [{person_id, match_type, tier}], `persons` id -> {name, category, tier}). OCR-suspect persons left out.
* `excluded_persons.parquet` - victim-context persons: person_hash + counts, **no name strings**.
* `build_stats.json`, `candidates_comparison.json`, `precision_check.json`.

## Victim-context exclusion (project policy)

Only redactions that do not protect victims are in scope. During the text scan each document is
flagged victim-protective (`textscan.VICTIM_DOC_RE`: Jane Doe / Victim-N, victim interview or
statement, police/incident/offense report, forensic interview, ...) and every hit of a
person-specific multi-token variant is checked for a victim term within 150 characters
(`VICTIM_TERM_RE`: victim, minor, girl, underage, massage, abuse, recruit, years old, ...).
Aggregated over the person's unambiguous multi-token variants (`n_persons_sharing == 1`):

```
victim_context = (victim_near > 0 or victim_docs > 0)
                 and (victim_doc_share >= 0.10 or victim_near_share >= 0.10 or n_docs_specific < 20)
                 and not public_figure          # public_figure = person is in jmail people.parquet
```

(`lexicon.build.victim_rule`, thresholds `VICTIM_*`). A first version that excluded anyone with any
hit removed ~10k persons, including prominent associates, staff, lawyers and prosecutors who are
named near the word "victim" in court filings and news; the share rule keeps those while still
excluding names that are concentrated in victim material or have too little evidence to clear
them. It remains over-inclusive (investigators and lawyers on victim reports are excluded too).
Excluded persons and every person-specific variant string they share are removed from
persons/variants/mentions/text_occurrences/person_db; only `excluded_persons.parquet`
(person_hash + counts) records them. Not covered: victims who are named only in emails or in
documents without victim wording; review before using any candidate.

## Limits

* Precision is limited by OCR in the VOL00009-11 email extractions (see precision_check.json).
* Organization names that look like "First Last" ("Maison Paris") survive the stop-word filter.
* Unigram `n_text` counts include occurrences inside longer names and sentence-initial words.
* Dates exist only for email mentions; documents have no reliable date in metadata.
