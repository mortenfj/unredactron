# Unredactron Roadmap

**Goal:** recover as much redacted text as possible, and back every recovery with
evidence that has been measured, so that each result says how much it can be trusted.

Two numbers drive every decision:

- **Coverage**: the share of redactions where we produce a short list that contains
  the right answer.
- **Precision**: when we say "high confidence", how often we are right. This is
  measured on a benchmark, not estimated.

A change that does not improve one of these on the benchmark does not get merged.

---

## What we learned on 2026-12-18 (starting facts)

- Each sample PDF page (`files/EFTA*.pdf`) is a **single lossless 816×1056 8-bit
  grayscale PNG (96 DPI)** with an invisible OCR text layer on top. There is no
  vector text under the bars.
- **We have been working at the wrong resolution.** Rendering at 1200 DPI enlarges
  each source pixel 12.5×, which invents in-between gray values. Width "precision"
  below about 12 px at 1200 DPI is not real, and the "anti-aliasing artifacts" we
  found are partly smoothing from that enlargement. All analysis moves to the
  native embedded image, extracted with no resampling.
- The image is lossless, so the original anti-aliased gray levels are **exact**.
  That makes pixel-exact matching against a re-rendered line a realistic aim. It is
  the biggest opportunity we have.
- Our earlier claims ("Kellen" at a width match of 118%, "Wexner CONFIRMED") were
  not supported by the data. `font_profiler.py` fits a scale factor from one word,
  so any font can match it and it cannot tell fonts apart.
- Reference implementation: `reference/unredact/` (Alex-Gilbert/unredact, gitignored).
- **The jmail Data API indexes the whole released archive** (about 1.4M documents,
  2.4M pages, plus emails, people and photos) as Parquet files that SQL can query,
  with links to the official justice.gov PDFs. That makes the work about **the
  corpus**, not one document at a time.
- **Comparing releases gives certain answers, but only for pairs that were not
  re-redacted for victim reasons.** 9,420 PDFs were released more than once, most of
  them Volume 8, which DOJ replaced to remove victim information. That pair is
  excluded (0.1). The same emails may also appear in other sources (House
  Oversight, the Yahoo/DDoSecrets emails). Wherever one copy shows text that
  another hides, we have an answer that needs no inference, and those answers
  become the test set for everything else.

---

## Phase 0: Foundations (corpus, ground truth, benchmark)

Nothing after this phase can be validated without it.

### 0.1 Corpus acquisition
- [ ] **Index: the jmail Data API** (docs at `https://jmail.world/docs/llms.txt`).
      These are static Parquet files at `https://data.jmail.world/v1/`, which
      DuckDB can query over HTTP:
      `SELECT … FROM read_parquet('https://data.jmail.world/v1/documents.parquet')`.
      (The `FROM 'https://jmail.world'` form in some summaries does not work.)
  - `documents.parquet` has about 1.4M documents and 2.4M pages. Its columns include
    `id, source, release_batch, original_filename, page_count, size,
    document_description, source_url, path`.
  - `source_url` points to the official DOJ file, for example
    `https://www.justice.gov/epstein/files/DataSet 9/EFTA00211376.pdf`. It is set
    for about 683k rows.
  - Full extracted text is in `documents-full/{VOL00008,VOL00009,VOL00010,DataSet11,other}.parquet`.
    Emails are in `emails.parquet` and `emails-slim.parquet`, and people in `people.parquet`.
- [ ] `corpus/fetch.py`: choose targets with SQL, for example single-page email
      PDFs that mention a redaction. Download from `source_url` with polite rate
      limits. Record each file's origin, `release_batch` and sha256 in
      `corpus/manifest.csv`.
- [x] `corpus/fetch.py` exists (2026-12-18). It sends justice.gov's age
      self-attestation cookie (`justiceGovAgeVerified=true`; the project owner
      chose this), adds a polite delay, resumes after interruption, and checks
      each file's size against jmail's recorded `size`.
- [x] **Volume 8 original vs replacement: EXCLUDED (2026-12-18).** DOJ replaced
      Data Set 8 because the original exposed victim information (DOJ letter to the
      court, US v. Maxwell, SDNY Dkt 850, 5 Feb 2026). The redactions added in the
      replacement are therefore victim-protective by definition. We do not fetch,
      store or compare pre-replacement copies (the DDoSecrets "original copy" zip,
      or Wayback snapshots of DataSet 8 from before the replacement).
      `corpus/old_copies.py` blocks these sources in code. The 16 pilot copies
      were deleted. Replacement copies are available from the DOJ, or by range
      reads on the DDoSecrets "replacement copy" zip.
- [ ] Apply the same rule to any other release replaced for victim reasons:
      check why each multi-release batch exists before comparing it.
- [ ] **Releases that differ: 9,420 PDFs appear in more than one `release_batch`.**
      Example: our `EFTA00037366.pdf` (34,632 bytes) is the
      VOL00008-OFFICIAL-DOJ-LATEST copy. The VOL00008-2 copy is 1,489,054 bytes,
      so it is clearly a different file, and it has no `source_url`. Find where to
      get such copies, then compare their redactions (see 0.3).
- [ ] **jmail.world** (a viewer of the released Epstein emails, about 7.5k emails):
      use it to find redacted emails and to read their context. Follow its
      robots.txt: crawl delay of 10 s, and no `/api/` or `/person/`. The site renders
      in the browser, so collect from it with a browser or manually, not with a
      bulk scraper.
  - Documents are at `jmail.world/thread/<EFTA-ID>`, for example
    `/thread/EFTA01986762` or `/thread/vol00009-efta00503413-pdf`. They are listed
    in `sitemap.xml`, which points to 212 child sitemaps (`/sitemap/N.xml`).
    That gives a list of EFTA IDs to request from the official source without
    scraping pages. No direct PDF links were seen.
  - Review `jmail.world/unredactions` ("Unredaction Requests", 2,129 entries
    across 22 pages) as a list of targets others care about, and as possible
    ground truth when an answer has since been confirmed. Also see
    `/wiki/redacted-files`.
  - The jmail app menu has Jmail, JDrive, JPhotos, JCal, JFlights, JShred, JVR,
    Jamazon, JeffTube and Jwiki. **Only emails, documents, photos, people,
    iMessages, star counts and release batches are in the data API.** JCal,
    JFlights and JShred exist only in the web app, whose `/api/` robots.txt
    disallows. Do not scrape them. Rebuild that data from the source documents
    instead (see 0.5), or ask the maintainers (Luke Igel, Riley Walz) for an
    export.
- [ ] The corpus folder is gitignored. Only the manifest and hashes are committed.

### 0.2 Ingestion at native resolution
- [ ] `ingest.py`: extract the embedded page image byte-for-byte (PyMuPDF
      `extract_image`) and keep the OCR text layer with word bounding boxes. Never
      rasterize scanned pages again.
- [ ] Bar detection on the native image, porting the rules from
      `reference/unredact/unredact/pipeline/detect_redactions.py` (threshold,
      morphological close, aspect ratio, fill ratio). Scale the size limits to
      96 DPI.
- [ ] Store pages, OCR lines, bars and line membership in SQLite (`unredactron.db`).

### 0.3 Certain answers first: leaks and release comparison
- [ ] For each document, check for text hidden under or inside the redactions: OCR
      layer words inside bar areas, PDF object streams, incremental saves or older
      revisions, annotations, metadata.
- [x] Leak check on the two samples (2026-12-18). The OCR text layer was made
      after redaction (words inside bars are only misreadings of the bar).
      Earlier save versions add only the text layer and page stamp, with no pixel
      changes. No annotations, metadata or embedded objects.
- [ ] **Letter remnants at bar edges**: in EFTA00513855, parts of letters stick
      out past some bars (tops of letters, digits beyond the right edge,
      descenders along the bottom edge). At least one bar only partly covers an
      otherwise readable phone number. Measure this across the corpus using the
      stored `edge_profiles`. It goes through the purpose gate like everything
      else.
- [ ] **Compare releases (top priority).**
  1. Copies of the same file: the 9,420 `original_filename` values that appear in
     more than one `release_batch`. Line up the copies page by page at their
     original resolution, compare them to find each bar that exists in only one
     copy, and read the hidden text by OCR on the other copy.
  2. The same content under different file names: match documents by their
     extracted text (`documents-full`), using near-duplicate matching on the
     text around each redaction. Covers the DOJ volumes against each other and
     against House Oversight.
  3. Emails: match redacted DOJ email PDFs to `emails.parquet` (which includes
     the Yahoo/DDoSecrets source) by sender, date and subject. If a match has the
     body unredacted, the gap text is known.
  4. Mark each answer with where it came from and keep it in the
     `ground_truth` table. Answers under redactions that protect victims stay out
     of anything shared (see Principles).

### 0.4 Ground-truth benchmark

**Status 2026-12-18:** synthetic benchmark built (`bench/`): 250 pages, 2,097 bars,
made with invented names through the real pipeline, with 20% held out. Baselines on
the dev split, for names:
- Even with a perfectly measured gap, width alone leaves a median of **77 candidates
  within 0.25 px**, and 27 of them have exactly the same width. Top-1 is 14% and top-20 is 71%.
- The old bar-width approach gets 0.4% top-1 while reporting about 99% "match"
  (ECE 0.99).
- Using bar edges as the gap is within 1 px only 30% of the time, so Phase 2 must fix
  that.
- Conclusion: the candidate priors from the corpus (3.1, 0.5), consistency across
  occurrences (4.4), and context (4.3) must narrow candidates by a factor of about 50–100.
  Every result must show its ambiguity count.

- [ ] **Real ground truth**: every redaction answered by 0.3 (expected to be the
      largest source), plus any answer confirmed independently. Keep about 20%
      aside and never tune on it.
- [ ] **Synthetic ground truth**: once Phase 1 can reproduce the renderer, render
      known text in documents laid out like the corpus, draw bars the same way,
      and keep the answers. This tests the whole pipeline at scale.
- [ ] `bench/run.py` reports coverage (answer in top 1, 5 and 20), how well
      confidence scores match actual accuracy, and how many candidates fit each
      bar.
- [ ] Turn the pytest suite on, and require the benchmark to run on every change.

### 0.5 Timeline and context index (who, when, where)
Redactions sit in documents with dates. Knowing who was in contact with whom, and
who was where, around that date narrows the candidates and gives evidence that
does not depend on pixels.
- [ ] Build an `events` table of (date and time, people, place, type, source
      document):
  - Emails: `emails-slim.parquet` (`sent_at`, sender, to, cc, bcc).
  - iMessages: `imessage_messages.parquet`.
  - **Calendar**: calendar entries in phone and device extraction reports in the
    corpus. Our own sample `EFTA00513855.pdf` lists "Calendar Items, Calls,
    Contacts, Messages, Notes". This is probably where JCal's data comes from.
  - **Flights**: flight log documents in the corpus (`document_description
    ILIKE '%flight%'`), parsed into date, route and passengers. This is probably
    where JFlights' data comes from.
  - Contact lists and call logs from the same extraction reports.
  - Photos: `photos.parquet` + `photo_faces.parquet` + `people.parquet` give a
    date and the people in each photo.
- [ ] Give each `events` row a reliability label: structured record, OCR-parsed,
      or AI-generated description. Never use AI-generated descriptions as
      evidence, only as search aids.
- [ ] Used by: the Phase 3 candidate priors, layer 4 of Phase 4 (consistency), and
      layer 5 (confirmation).

### 0.6 Clean up past claims
- [ ] Mark `solution_report.txt`, `forensic_report.txt` and the evidence cards as
      unvalidated. Remove "CONFIRMED" wording until Phase 4 can justify it.

**Exit criteria:** corpus manifest exists, ingestion runs at native resolution,
the leak report has run over the corpus, and the benchmark has at least 30 real or
200 synthetic labelled redactions.

---

## Phase 1: Reproduce the renderer exactly

**Status 2026-12-18: solved for the sample documents.** The pages are a digital PDF
rendered by MuPDF at 96 DPI, not scans. The spec is Times New Roman 7.11 at
16 px (12 pt), unhinted, with advances and kerning at 1/1000 em, HarfBuzz
kerning (also across spaces), pen positions on a 1/4 px grid, whole-pixel
baselines, and MuPDF glyph bitmaps. On visible ink, 99.5–99.95% of pixels match
exactly, and 143 of 144 words land at ±0 px. The bars are vector rectangles with
anti-aliased edges, so they can be measured to sub-pixel precision. Code:
`render/` (`python -m render.fit`). Open: Times New Roman Bold for header
labels, one rounding tie, and validating the model across the corpus.

The aim is to re-render visible text lines **pixel-for-pixel**. Then any gap in
the text can be filled with a candidate and checked against the gray pixels
around it.

- [ ] Font and size detection by **line pixel overlap**, not single-word width.
      Port `reference/.../font_detect.py`, but score on gray levels (the source is
      lossless) rather than black and white. Mask the bars, allow small shifts,
      try each whole pixel size, and reuse the previous line's font when it scores
      close.
- [ ] Identify the **rendering engine**: hinting mode, anti-aliasing style and
      gamma (for example GDI, FreeType or Core Text). With hinting on, advances
      snap to whole pixels, so widths come in fixed steps, which is a strong
      constraint. Collect real fonts (Times New Roman, Arial, Calibri and others)
      alongside the metric-compatible Liberation fonts. Hinting differs even when
      metrics match.
- [ ] Layout model for each line: baseline, left margin, word spacing, and
      how lines wrap (for example email client width, header fields such as
      `From:`, `To:` and `Subject:`).
- [ ] Measure fit as **leftover pixel difference** on visible lines. Target: the
      median visible line is reproduced to within the size of the image noise.

**Exit criteria:** on held-out visible lines, the re-rendered words line up with
the page to ±0 px horizontally, and the per-pixel difference is at noise level.

---

## Phase 2: Gap and bar geometry

**Status 2026-12-19: done (exit criterion met on dev; held-out 1 point under, within noise).** Code at b112267.
- Bench dev (saved run 20261219, `--gap gap.measure:estimate`): gap within 1 px **95.2%** of 1,714 bars
  (closed 98.7%, open 90.1%, median |err| 0.02 px); coverage names **97.1%**, all 97.8%; names top-1 5.2%,
  top-20 45.2% (width only). With the pixel matcher (`gap[...]+pixels`): top-1 35.3%, names 20.0%, email 76.8%.
- Bench held-out, run once, no tuning (20261219-120219): gap within 1 px **94.0%** of 383 (closed 98.7%,
  open 86.3%); coverage names **97.0%**, all 97.9%. 94.0% vs 95.2% on dev is ~1 binomial SE (n=383).
- Real pages (`candidates.selftest --n 200`, painted bars on visible text, corpus style): covered **95.0%**,
  within 1 px 91.5%; closed gaps (status ok, n=66) median |err| **0.039 px**. Per font: times n=184 covered
  95.7% med 0.078 px; calibri 7, 100%, 0.041; courier 3, 100%, 0.10; arial/cambria_bold/garamond 1 each,
  covered; times_bold 3, 33%, 6.8 px (we lack TNR Bold). 98 spans alone on their line are outside the frame
  (no gap to measure).
- Fixes that got there: punctuation of OCR tokens that straddle a bar kept as visible anchors (05a48cd);
  the space before right-open bars decided from the text, not the bar edge (14862aa); sigma 1.0 px for right
  pens mirrored from the left padding (b112267). Tab-column bars (bench gap starts at the column, the
  estimator after label + space) remain off by one space in the gap metric but not in candidate widths.
- Left for later: fonts we lack (TNR Bold, Calibri Bold, Segoe UI) dominate real-page errors; OCR-dropped
  punctuation between visible text and a bar ('Name <[bar]>') is being fixed separately (gap.measure.absorb_punct).

**Status 2026-12-18:** `gap/` + `render/autofit.py`.
- Bar rectangles are measured to ±0.03 px.
- Corpus bars equal the hidden text's advance box with no padding (top and bottom match ascent and descent).
- Bench (dev): the gap is within 1 px for 88.8% of bars, 97.9% when there is text on both sides, and 75.9% for open
  ends (line start or end, which still needs work).
- **Update 2026-12-18 evening:** right-open gaps now reuse the bar's measured left padding (bars are padded
  symmetrically; corpus bars have no padding). Bench dev (saved run 20261218-221159): **93.2%** within 1 px
  (closed 97.7%, open 86.8%, right-open 77.5%). Names top-1 4.5% -> 4.9%, top-20 39.1% -> 43.7%; coverage 96.4% ->
  94.2% because right-open sigma went from 1.0 to 0.5 px (tune it). What is left:
  - 16 "start" bars after a label at a tab column: the estimator reads label + space, the bench truth uses the
    column start. These are off by exactly one space, and the hidden text's start comes out the same, so they don't
    affect candidates.
  - About 60 right-open bars with asymmetric padding or ink-box bars. These follow the bench's own random
    priors and cannot be measured from one side. This puts the ceiling at about 95% on this bench.
  - About 12 closed bars next to punctuation (`,` `<` `;`), where the OCR token straddles the bar ("[bar],") and is
    masked, so that side looks open. Fix: fit the visible tail of tokens that straddle a bar.
- Bar detection (`ingest/bars.py`) measures each bar on its 5x5-opened core. Touching glyph ink no longer moves
  the edges (538 of 5,726 bars on a 1,500-page sample had their edges corrected). Bars that touching ink hid are
  rescued when they are pure black and rectangular (+45 bars on the sample). The corpus DB still holds bars
  from the old detector: re-ingest, then re-run the gate and remnants.
- Corpus closed gaps: median uncertainty 0.12 px.
- The TNR 16 px model fits 178 of 496 sampled docs. Calibri 11 and Arial 10 also fit exactly; 244 docs need fonts we lack
  (TNR Bold, Calibri Bold, Open Sans/Segoe), or are scans.
- OCR text needs correcting for 3.6% of words.

- [ ] Measure where each bar's edges fall within a pixel (from partial gray edge
      columns).
- [ ] **The gap from the layout is the real target, not the bar.** The gap is the
      distance from the end of the visible text on the left to the start of the
      visible text on the right. Bars may include padding or cover spaces. Learn
      how bars relate to the text under them from ground truth (padding, whether
      spaces are covered, whether bars snap to word edges).
- [ ] Handle bars at the end of a line, using line wrapping: the next word did
      not fit, which bounds the width from above or below. Also handle bars that
      span several lines, merged bars, and lines that are fully redacted.
- [ ] Classify bars: single name, full name, email address, phone or number, a
      phrase, or a block.

**Exit criteria:** on the benchmark, the predicted gap width is within ±1 native
pixel of the true text width for at least 95% of redactions.

---

## Phase 2.5: Purpose classification gate (before any recovery attempt)

Every bar gets a `purpose` label: `victim_likely`, `non_victim_likely` or
`uncertain`. **Only `non_victim_likely` bars go to Phases 3 and 4.** The
others are recorded only by location and size, and no candidates are generated
for them.

- [ ] Signals that a bar is protecting a victim (any one of these sends the bar to
      `victim_likely`):
  - Document type: victim interviews or statements, FBI 302s of victims, Jane
    Doe and "Victim-N" court filings, police reports, school or medical records,
    and photos.
  - Words near the bar: victim, minor, girl, Jane Doe, age, school, massage,
    recruit, and similar.
  - The same entity (the same bar width and context, linked across documents) is
    `victim_likely` anywhere else. Then it is excluded everywhere.
- [ ] Signals that it is not protecting a victim:
  - The bar is a sender or recipient in email headers of business, legal,
    political, financial or scheduling correspondence.
  - Words near the bar about meetings, transactions, travel with known public
    figures, or "co-conspirators".
  - Professional titles or roles nearby (attorney, banker, assistant to, ...).
- Status 2026-12-19 (ingest v4, `--effort low`): 42,164 bars -> 37,305 uncertain, 3,011 victim_likely,
  1,136 non_victim_likely, 712 staff_privacy. Hand-label check: 0 unsafe passes.
- [x] **Decided 2026-12-18 (owner): `staff_privacy` bars are skipped** like `uncertain` (location and size
      only, no candidates).
- [ ] A separate category, `staff_privacy`: names of law-enforcement agents and
      government staff, which are typically withheld to protect their privacy.
      These are not victims, but they are lower priority. The project owner
      decides whether to include them.
- [ ] Start with rules plus a Claude classifier. The classifier sees only the
      visible context, never any candidates. Check its accuracy on a sample
      labelled by hand. Tune for **few victim bars slipping through**, even if
      that means skipping more non-victim bars.
- [ ] The text-level release comparison (0.3) runs the same gate on each
      recovered span. For spans that are `victim_likely` or `uncertain`, keep only
      location and length, and discard the text.

## Phase 3: Candidate generation (coverage)

- [ ] Measure each candidate's width **together with its neighbours**: measure
      the left character, candidate and right character together, then subtract the
      neighbours (as unredact does), using the Phase 1 renderer. Measure
      in whole-pixel steps when hinting is on.
- [ ] Candidate sources, in priority order:
  1. A **person list built from the corpus**: every name that appears unredacted
     anywhere in the released documents, with the forms it appears in (First
     Last, Last First, initials, nicknames, email addresses). Sources: jmail
     `people.parquet`, the sender and recipient fields of `emails-slim.parquet`,
     and names found in `documents-full` text. Weight each name by how often it
     appears **in the same thread, batch or date range** as the redaction, using
     the `events` table from 0.5. For example, for a redacted email recipient,
     raise the weight of people who emailed, called, flew with or had calendar
     entries with the sender that week.
  2. `candidates.csv` (moved into a schema that records where each entry came
     from).
  3. Generic first and last name lists, plus email-address patterns
     (`first.last@`, `flast@` and so on).
  4. Dictionary words and phrases.
  5. **Full search** for short gaps: port the Rust branch-and-bound solver from
     `reference/unredact/unredact-wasm/src/solver/`, with pattern limits such as
     Capitalized or First Last.
- [ ] Use format clues: the email header field type, a capital letter after the
      bar, an apostrophe-s, "a" or "an" before the bar, and punctuation.
- [ ] Report **how ambiguous each bar is**: how many candidates fit, from each
      source. A bar with one fitting name is very different from one with 400.

**Exit criteria:** on the benchmark, the answer is among the fitting candidates
for at least 90% of name redactions (coverage of the candidate set).

**Status 2026-12-19 (Phase 3 goal closed; cand-v7):**
- Pipeline (`candidates/`): slot typing, lexicon pools (name, email, phone, address; names in capitals on
  capitalised lines, middle initials without period), width tables, pixel evidence (`evidence.pixels`,
  used only where the visible line fits exact/good), trust tiers (width only / plausible / supported /
  corroborated; "supported" needs llr > 0 where pixels apply, llr < -3 caps at plausible), flank
  corroboration, ranking. All 1,136 cleared bars regenerated as cand-v7.
- End-to-end real-page self-test (`selftest --e2e --n 300`, leave-doc-out, document-hash split fixed
  before tuning, weights tuned on the tune half only). Held-out half: truth in pool 100%, top-20 57.0%,
  names top-1 24.7%, emails top-1 44.9%; exact-fit lines top-1 46.5% / top-20 76.1%, poor 10.8% / 29.7%.
  Truth llr < -3 on exact/good lines: 2 of 130 (1.5%).
- Fonts: real Microsoft fonts (gitignored fonts/ms) as extra search fonts. Cleared bars whose adjacent
  visible runs fit exact/good (stored page fits): 9.7% -> 23.1%; by the generator's own fresh fits 244 of
  608 measured bars (40%). Measured ceiling, not 50%: the rest are scans, faxes and rescaled renders;
  with 32 font searches per page (vs 4) the best fit on sampled poor pages still has median MAE 32 and
  0.7% exact ink pixels (17 of 18 pages ~0% exact/good), at 5x the CPU.
- absorb_punct (OCR-dropped brackets, also when touching the bar): dev bench unchanged, 95.2% within 1 px.
- Junk audit (`python -m candidates.audit`): 0 garbled in any top-5, flagged email top-1 1.4%.
- Bench names coverage 97.1% (exit criterion 90% met); names top-1 5.2% by width, 19.8% with pixels.
- Open: the sentence (context) evidence layer; uncertain bars re-gate (`gate/regate.py`, separate table,
  0 unsafe passes on 206 hand-labelled bars, ~1% yield) awaiting the full run and the owner's merge decision.

**Status 2026-12-22 (cand-v8 .. cand-v11, owner spot checks):**
- Gap: the column snap compares a lead with the line's own word spacing (justified lines were misread as a
  column start). On justified lines the stretched space is measured from the line's fitted pens
  (`gap.measure.line_space`) and taken out of the gap on both sides; `blanks()` honours the estimate's
  suffix. Paired check on 42 hidden words of real justified lines: within 0.25 px 0% -> 97.6%, all within
  1 px. The synthetic bench and the self-test cannot see this (no justified lines; the self-test hides words
  only inside multi-word runs): add justified sampling to the self-test.
- Tiers (cand-v9): Supported needs a passed pixel check (pixels apply and llr > 0); without pixels the
  maximum is Plausible. Measured on the e2e self-test: Supported with pixels 20/23 tune, 20/27 held; without
  pixels 7/33. A separation rule and a higher llr threshold were tried and not adopted (no gain on tune).
  Role words ("contact info") are not name slots.
- Pixels (pixels-v3, cand-v10): punctuation that touches a bar and was lost by the text layer (">", ".",
  ")") is recovered next to the bar (`evidence.pixels.recover_edge_glyphs`: glyph pens only outside the gap,
  so hidden text sticking out stays evidence) and joins the line context (static layer, kerning neighbour).
  Before: unmodelled ink within 4 px of the bar on 188 of 556 rendered bars. Over the 599 ok bars it recovers
  115 glyphs (> 55, < 38, ] 11, ) 4, ( 2, . 2, one each of ! " ;), 45 as the kerning neighbour; cand-v10 changed
  the top candidate on 22 bars, tiers unchanged (Supported 50).
- Line fits no longer depend on run order (cand-v11, 2026-12-22). `render.autofit` learned a process-wide prior
  from earlier pages, so the shard count changed fonts and gaps. It now tries a fixed list, `CORPUS_SPECS` (the
  four specs with the most exact/good words in the corpus fit). A test fits a page before and after another
  one; on real pages, 59 bars computed in a sharded run and in separate per-document runs were identical. All
  1,136 cleared bars regenerated: v10 -> v11 changed font/size on 36 bars, the gap by > 1 px on 25 and the top
  candidate on 33, none of them on a line that fitted exact/good in v10. Supported stays 50; ok 599 (one bar
  gained a gap, one lost it). This makes poor-fit lines reproducible, not more accurate.
- Owner review of 20 Supported bars: the viewer's Pillow drawing was a second renderer (0.3-1.5 px wider,
  pens off up to 2.6 px), so most complaints were the overlay, not the fit. The viewer now shows the
  scorer's own render (`candidates.renders`, table bar_render) with an "expected page" toggle; ink the bar
  hides completely is drawn faint. Remaining real signals found: a likely hyperlink underline under some
  hidden emails (6 bars, not modelled), bars where the pixels decide nothing (fully covered ink; many ties).

---

## Phase 4: Validation (independent evidence, combined into one score)

Each layer gives a score for how much more likely the evidence is if the candidate
is right than if it is wrong, so the layers can be combined. Each layer is
calibrated on the benchmark separately before it is trusted.

1. **Layout and width fit**: how likely the measured gap is for this candidate,
   given the measurement error found in Phase 2. This replaces "% error".
2. **Pixel evidence**: residual ink at the bar edges, such as the tops of
   ascenders, the bottoms of descenders, accents, and partly covered edge columns.
   Render the candidate with the Phase 1 renderer and compare **against a
   baseline**: random strings of the same width must not match as well. First
   measure on synthetic data whether this signal exists in the corpus at all.
3. **Language context**: Claude scores how well the candidate fits the sentence
   (port `reference/.../llm_validate.py`), plus hard grammar checks such as
   pronoun gender later in the email, plural agreement, and a/an.
4. **Consistency across the corpus**: the same person is often redacted many
   times. A candidate must fit **every** occurrence linked to the same thread,
   recipient, or repeated phrase, so they are solved together.
5. **Independent confirmation**: the candidate appears unredacted in another
   release, in the same thread, or in a public record of the same event. Search
   for it automatically: for a top candidate, search `documents-full` and
   `emails.parquet` for the same surrounding sentence with the candidate in
   place.

- [ ] Combine the layers into a single probability of being right, with prior
      weights by candidate source. Check on the benchmark that stated confidence
      matches accuracy.
- [ ] Evidence levels shown in all outputs:
  - **Fits**: passes width and layout only.
  - **Supported**: two or more independent layers agree, and the ambiguity is low.
  - **Corroborated**: layer 5, independent confirmation. Only this level may be
    called confirmed.

**Exit criteria:** on the benchmark, results labelled "Supported" are at least 90%
correct.

---

## Phase 5: Scale and review

- [ ] Batch pipeline over the whole corpus that can resume after interruption,
      with results in SQLite.
- [ ] Viewer: see Workstream V.
- [ ] Generate evidence cards only from Supported or Corroborated results. Each
      card shows the ambiguity count and the scores of the runner-up candidates.
- [ ] Merge the ~45 one-off scripts in `helpers/` into an `unredactron/`
      package. Archive the rest.

---

## Workstream L: AI-in-the-loop jobs (z.ai GLM only)

- [x] **`--effort low` measured 2026-12-18** on the 116 hand labels: 0 victim or uncertain bars made storable
      (same as default effort), accuracy 0.66 (same), about 7 s per call with 3 workers instead of 70–150 s.
      The full gate runs with `python -m gate --effort low` (stored model `glm-5.4@low`). Failed calls fall back to
      `uncertain`.
- [ ] `llm/` provides one client for every job that needs a model: the purpose
      gate (2.5), context scoring (4.3), parsing flight logs and calendars (0.5),
      and spot-checking name extraction (3.1).
- [ ] **Backend: GLM-5.4 on the owner's z.ai GLM Coding Plan. Never the Anthropic
      API (no Anthropic API costs).**
- [ ] **Follow the plan's usage policy**: the plan may only be used inside
      officially supported tools, and Claude Code is one. So jobs run as
      **headless Claude Code** (`claude -p --output-format json`) with
      `ANTHROPIC_BASE_URL=https://api.z.ai/api/anthropic`,
      `ANTHROPIC_AUTH_TOKEN=$ZAI_API_KEY`, `--model glm-5.4`, and
      `ANTHROPIC_API_KEY` unset. Verified working on 2026-12-18. Do not
      call `/api/coding/paas/v4` from our own scripts, and do not use
      `/api/paas/v4`, which bills account balance.
- [ ] Respect the plan's concurrency limits: a small worker pool, backoff on
      429 errors, and running large batches off-peak.
- [ ] Keys live only in `.env` (gitignored, chmod 600). Never in code, logs or chat.
- [ ] Every call goes into a local, gitignored cache (prompt hash → response),
      for reproducibility and to save quota.
- [ ] Each job records the model with its output. The gate and the scorer are
      evaluated on the benchmark before they are trusted.
- [ ] What may be sent: visible context only. The purpose gate never sees
      candidates. Candidates for `victim_likely` and `uncertain` bars are never
      generated, so they are never sent.

## Workstream V: Private viewer (tailnet only)

A web app where the project owner can watch and review the work. It starts
early (right after 0.2 ingestion) and grows with each phase. It is **never
public**: the repo is public on GitHub, so the code is public, but the data,
results and deployment config are not.

### What it shows
- [ ] **Dashboard**: corpus progress (fetched, ingested, bars found, purpose
      classes, recovered or attempted), benchmark metrics over time, and the
      status of background jobs.
- [ ] **Document viewer**: the original page image at native pixels with zoom,
      bars overlaid and coloured by purpose class and status, and the text
      layer toggled on and off.
- [ ] **Bar panel**: geometry and sub-pixel edges, the gap measurement, the
      purpose label and its reasons, candidates with each evidence layer's
      score, the ambiguity count, and a rendered overlay of a candidate on the
      page that can be flipped through (as in `reference/unredact`).
      `victim_likely` and `uncertain` bars are shown only as grey boxes, with no
      candidates and no text.
- [ ] **Release comparison view**: two copies of a page side by side, and their
      difference.
- [ ] **Timeline and people explorer**: who, when and where around a document's
      date (0.5, 3.1).
- [ ] **Review actions**: accept or reject a candidate, override a purpose
      label, add notes. Stored in SQLite as labelled data for the benchmark.

### Exposure: tailnet only
- [ ] The app binds to **127.0.0.1 only**, never 0.0.0.0.
- [ ] It is exposed with **`tailscale serve`** (tailnet-only HTTPS on the
      machine's `*.ts.net` name). **Never `tailscale funnel`**, which makes it
      public on the internet.
- [ ] The app checks the `Tailscale-User-Login` header that `tailscale serve`
      adds, against an allowlist in local config. Requests without it, or from
      anyone not on the list, get 403. This also blocks other local processes
      that call 127.0.0.1 directly.
- [ ] A start script (`viewer/serve.sh`) runs the app and `tailscale serve`, and
      refuses to run if funnel is turned on for that port.

### Keeping private things out of the public repo
- [ ] Everything with content stays in gitignored paths: `data/` (database,
      reports, debug images, recovered text), `corpus/pdfs/`, `.env`, and
      `viewer/local.toml` (allowlist, port, hostnames). Commit only
      `viewer/local.example.toml` with placeholders.
- [ ] No tailnet hostnames, IPs, user logins or recovered text in code, docs,
      tests or commit messages. Test fixtures use synthetic documents only.
- [ ] A **pre-commit guard** (`scripts/check_private.py`, installed as a local
      git hook and also run in CI) blocks a commit if:
  - any file is staged under `data/`, `corpus/pdfs/`, `*.db` or `.env`
  - a file contains `*.ts.net` hostnames or `100.x.y.z` tailnet IPs
  - a file contains strings from the local `ground_truth` or recovered-text
    tables (checked against the local database, so the check itself leaks
    nothing).
- [ ] `corpus/manifest.csv` holds only public file names, URLs and hashes, which
      is fine to commit.

## Principles

- **Measure before claiming.** Every confidence number traces back to the
  benchmark.
- **Report ambiguity.** "Fits, along with 36 other names" is an honest result.
  "Match" is not.
- **Native pixels only.** No enlarged images in any measurement.
- **Non-victim redactions only.** We target redactions that hide people other than
  victims, for example correspondents, associates, staff of public figures, and
  business contacts. Every bar goes through the purpose classification gate
  (Phase 2.5) before any candidate is generated. Bars that are likely to protect
  victims, or are **uncertain**, are skipped, not attempted. Recovered text that
  later turns out to protect a victim is deleted, not stored.
- **Everything is reproducible**: corpus hashes, pinned dependencies, and saved
  benchmark runs.

## Order of work

1. `0.1 corpus index`: query jmail with DuckDB and write `corpus/fetch.py`.
2. `0.2 ingestion`: read the original page images, detect bars, set up SQLite.
3. `0.3 release comparison`: start with the copies released more than once, which
   gives the first certain answers. **Milestone: the first verified
   recovery and a labelled set.**
4. `0.4 benchmark`: built from 0.3's answers.
5. `Phase 1 renderer` → `Phase 2 gap` → `Phase 2.5 purpose gate` → `Phase 3 candidates` → `Phase 4
   validation` → `Phase 5 scale`.

Phase 3.1 (the corpus person list), 0.5 (the timeline index), 4.3 (Claude
scoring) and Workstream V (viewer, once 0.2 exists) depend only on the jmail data, so they can run in parallel with Phase 1.
