"""The "How it works" page: a plain-language tour for people new to the project.

Every name, address and sentence in the diagrams is invented (example.com, made-up
people). The only live data is a handful of counts (documents, bars, bars per
purpose class); nothing about any single bar, document or candidate is used.
"""
from __future__ import annotations

from . import data

# Hand-maintained status, kept in step with ROADMAP.md. Update when a phase moves.
GAP_WITHIN_1PX = 95.2    # bench dev, % of bars whose gap is within 1 px (Phase 2 done 2026-12-19)
GAP_TARGET = 95.0        # Phase 2 exit criterion
NAME_TOP1 = 5.2          # bench: right name ranked first on width alone (%)
NAME_TOP1_PIXELS = 19.8  # bench: right name ranked first with pixel evidence added (%)
EXACT_LINE_SHARE = 23    # % of cleared bars whose neighbouring text our fonts reproduce exactly/well
GATE_HAND_LABELS = 116   # hand-labelled bars checked against the gate
BENCH_PAGES, BENCH_BARS = 250, 2097

# Invented example for step 05: name -> rendered width in px (toy numbers).
GAP_PX, GAP_TOL = 64.50, 0.5
TOY = [("Harold Quimby", 96.3), ("Oswin Pell", 64.4), ("Ada Fenwick", 79.8),
       ("Ned Ivo", 47.2), ("Mira Lusk", 64.7), ("Tobias Ferrante", 112.9)]

# Times-style advances at 16 px for the letters of an invented surname (step 03).
GLYPHS = [("Q", 11.55), ("u", 8.0), ("i", 4.45), ("m", 12.45), ("b", 8.0), ("y", 8.0)]

# A tiny anti-aliased glyph bitmap (an "a"), 0 = paper .. 9 = full ink (step 03).
BITMAP = ["0000000000", "0025775200", "0380003860", "0000000590", "0002577990",
          "0287520590", "0790000690", "0790003990", "0287752593", "0000000000"]


def _n(v: int) -> str:
    return f"{v:,}"


def _p(n: int, total: int) -> float:
    return 100.0 * n / total if total else 0.0


def step(n: int, title: str, text: str, figure: str, cls: str = "") -> str:
    return (f"<section class='hw-step {cls}' id='s{n}' aria-labelledby='s{n}-h'>"
            f"<div class='hw-txt'><span class='hw-no'>{n:02d}</span>"
            f"<h2 id='s{n}-h'>{title}</h2>{text}</div>"
            f"<figure class='hw-fig'>{figure}</figure></section>")


def svg(view: str, label: str, body: str, cls: str = "") -> str:
    return (f"<svg class='hw-svg {cls}' viewBox='{view}' role='img' aria-labelledby='t-{cls}'"
            f" xmlns='http://www.w3.org/2000/svg'><title id='t-{cls}'>{label}</title>{body}</svg>")


# ------------------------------------------------------------------ figures
def fig_problem() -> str:
    # an invented email on "paper"; monospace so segment positions are predictable
    lines = [
        (40, [("From: ", 0), ("bar", 64, 92), (" <", 160), ("bar", 182, 66), ("@example.com>", 252)]),
        (64, [("To: Harold Quimby <h.quimby@example.com>", 0)]),
        (88, [("Subject: Thursday lunch", 0)]),
        (124, [("Dear ", 0), ("bar", 50, 74), (", thanks for the notes.", 128)]),
        (148, [("I spoke with ", 0), ("bar", 128, 118), (" about the", 250)]),
        (172, [("schedule. Lunch at ", 0), ("bar", 192, 52), (" works.", 248)]),
        (208, [("Best, Oswin", 0)]),
    ]
    out = ["<rect class='paper' x='0' y='0' width='440' height='236'/>"]
    for y, segs in lines:
        for s in segs:
            if s[0] == "bar":
                out.append(f"<rect class='redact' x='{26 + s[1]}' y='{y - 13}' width='{s[2]}' "
                           "height='17'/>")
            else:
                out.append(f"<text class='pmono' x='{26 + s[1]}' y='{y}'>{s[0]}</text>")
    page = "".join(out)
    return svg("0 0 440 236", "An invented email with five black redaction bars", page, "problem") + \
        "<figcaption>Invented example. The real documents look much like this: ordinary " \
        "text with black bars over some words.</figcaption>"


def fig_gate(purpose: dict[str, int]) -> str:
    total = sum(purpose.values())
    rows = [
        ("all", "Bars found", total, "every bar we detected in the released documents", "all"),
        (data.VICTIM_LIKELY, "Likely protecting a victim", purpose.get(data.VICTIM_LIKELY, 0),
         "skipped", "vl"),
        (data.STAFF_PRIVACY, "Likely staff privacy", purpose.get(data.STAFF_PRIVACY, 0),
         "skipped", "sp"),
        (data.UNCERTAIN, "Not sure", purpose.get(data.UNCERTAIN, 0), "skipped", "un"),
    ]
    unclassified = purpose.get(data.UNCLASSIFIED, 0)
    if unclassified:
        rows.append((data.UNCLASSIFIED, "Not classified yet", unclassified, "waiting", "uc"))
    cleared = purpose.get(data.NON_VICTIM_LIKELY, 0)
    out = []
    x_icon = "<i class='fn-x' aria-hidden='true'></i>"
    for key, label, n, note, slug in rows:
        w = max(_p(n, total), 0.6) if n else 0
        skip = key != "all"
        out.append(
            f"<div class='fn-row{' skip' if skip else ''}'>"
            f"<span class='fn-l'>{x_icon if skip else ''}{label}</span>"
            f"<svg class='fn-bar' width='100%' height='14' aria-hidden='true'>"
            f"<rect class='p-{slug if skip else 'tot'}' width='{w:.2f}%' height='14'/></svg>"
            f"<span class='fn-n'>{_n(n)}</span><span class='fn-note'>{note}</span></div>")
    out.append(
        f"<div class='fn-row pass'><span class='fn-l'><i class='fn-ok' aria-hidden='true'></i>"
        f"Not protecting a victim</span>"
        f"<svg class='fn-bar' width='100%' height='14' aria-hidden='true'>"
        f"<rect class='p-nv' width='{max(_p(cleared, total), 0.6) if cleared else 0:.2f}%' "
        f"height='14'/></svg><span class='fn-n'>{_n(cleared)}</span>"
        f"<span class='fn-note'>cleared for study &middot; {_p(cleared, total):.1f}%</span></div>")
    return (f"<div class='funnel' role='group' aria-label='purpose gate: {_n(total)} bars in, "
            f"{_n(cleared)} cleared'>{''.join(out)}</div>"
            "<figcaption>Live counts from our database. Only the green row ever goes further. "
            "For every other bar we keep just its position and size, and never try to read "
            "it.</figcaption>")


def fig_render() -> str:
    sc = 7.0
    x, boxes, labels = 10.0, [], []
    for ch, adv in GLYPHS:
        w = adv * sc
        boxes.append(f"<rect class='gbox' x='{x:.2f}' y='14' width='{w:.2f}' height='112'/>"
                     f"<text class='glyph' x='{x + w / 2:.2f}' y='104'>{ch}</text>")
        labels.append(f"<text class='glbl' x='{x + w / 2:.2f}' y='146'>{adv:g}</text>")
        x += w
    total = sum(a for _, a in GLYPHS)
    ticks = "".join(f"<line class='tick{' maj' if i % 10 == 0 else ''}' x1='{10 + i * sc:.2f}' "
                    f"y1='160' x2='{10 + i * sc:.2f}' y2='{168 if i % 10 == 0 else 164}'/>"
                    for i in range(int(total) + 1))
    ruler = (f"<line class='rule' x1='10' y1='160' x2='{x:.2f}' y2='160'/>{ticks}"
             f"<text class='glbl' x='10' y='184' text-anchor='start'>0</text>"
             f"<text class='glbl hi' x='{x:.2f}' y='184' text-anchor='end'>{total:.2f} px</text>")
    left = svg(f"0 0 {x + 14:.0f} 194",
               "The invented word Quimby split into six letters, each with a fixed width "
               f"in pixels, adding up to {total:.2f} pixels",
               "".join(boxes) + "".join(labels) + ruler, "render")

    def grid(ox):
        cells = []
        for r, row in enumerate(BITMAP):
            for c, v in enumerate(row):
                cells.append(f"<rect class='px g{v}' x='{ox + c * 10}' y='{4 + r * 10}' "
                             "width='10' height='10'/>")
        return "".join(cells)
    right = svg("0 0 250 130", "Pixels from the page and pixels from our re-render are identical",
                grid(2) + "<text class='eq' x='125' y='54'>=</text>" + grid(148)
                + "<text class='glbl' x='52' y='124'>on the page</text>"
                + "<text class='glbl' x='198' y='124'>our render</text>", "pixels")
    return (f"<div class='fig2'>{left}{right}</div>"
            "<figcaption>Each letter always takes the same width (numbers in pixels). Our "
            "re-render matches the page's own pixels 99.5&ndash;99.95% exactly.</figcaption>")


def fig_gap() -> str:
    body = (
        "<rect class='paper' x='0' y='0' width='540' height='200'/>"
        "<text class='line' x='150' y='70' text-anchor='end'>Dear</text>"
        "<rect class='redact' x='166' y='44' width='258' height='34'/>"
        "<text class='line' x='430' y='70'>, thanks</text>"
        # pens
        "<line class='pen' x1='166' y1='26' x2='166' y2='98'/>"
        "<line class='pen' x1='424' y1='26' x2='424' y2='98'/>"
        "<text class='plbl' x='166' y='18' text-anchor='middle'>hidden text starts</text>"
        "<text class='plbl' x='424' y='18' text-anchor='middle'>hidden text ends</text>"
        # dimension
        "<line class='dim' x1='166' y1='114' x2='424' y2='114'/>"
        "<path class='dimcap' d='M166 108v12M424 108v12'/>"
        f"<text class='dlbl' x='295' y='138' text-anchor='middle'>{GAP_PX:.2f} px &plusmn; 0.12</text>"
        # zoom on the right edge: pixel columns with partial coverage
        "<rect class='zoomsrc' x='417' y='44' width='12' height='34'/>"
        "<path class='zoomln' d='M429 78 L516 150 M417 78 L380 150'/>"
        "<rect class='zpx k' x='380' y='150' width='34' height='34'/>"
        "<rect class='zpx k' x='414' y='150' width='34' height='34'/>"
        "<rect class='zpx m' x='448' y='150' width='34' height='34'/>"
        "<rect class='zpx w' x='482' y='150' width='34' height='34'/>"
        "<text class='zlbl' x='465' y='172' text-anchor='middle'>40%</text>"
        "<line class='pen' x1='461.6' y1='144' x2='461.6' y2='190'/>"
        "<text class='plbl' x='366' y='166' text-anchor='end'>one pixel 40% grey</text>"
        "<text class='plbl' x='366' y='182' text-anchor='end'>= edge 0.4 px into it</text>"
    )
    return (svg("0 0 540 200", "The word Dear, a black bar, then comma thanks. Marks show where "
                "the hidden text starts and ends, and a zoom shows a partly grey edge pixel",
                body, "gap")
            + "<figcaption>We place the visible words exactly, then read the grey edge pixels. "
            f"On our test set the gap is right to within 1 pixel for {GAP_WITHIN_1PX}% of bars."
            "</figcaption>")


def fig_candidates() -> str:
    span = 120.0  # px shown across the full bar width
    lo, hi = GAP_PX - GAP_TOL, GAP_PX + GAP_TOL
    band = (f"<rect class='band' x='{_p(lo, span):.2f}%' y='0' width='{_p(hi - lo, span):.2f}%' "
            f"height='100%'/><line class='gapln' x1='{_p(GAP_PX, span):.2f}%' y1='0' "
            f"x2='{_p(GAP_PX, span):.2f}%' y2='100%'/>")

    def row(name, w, cls, verdict):
        return (f"<li class='cd {cls}'><span class='cd-n'>{name}</span>"
                f"<svg class='cd-bar' width='100%' height='26' aria-hidden='true'>{band}"
                f"<rect class='cd-r' x='0' y='6' width='{_p(w, span):.2f}%' height='14'/></svg>"
                f"<span class='cd-v'>{verdict}</span></li>")
    rows = [row("the gap", GAP_PX, "gapref", f"{GAP_PX:.2f} px")]
    for name, w in TOY:
        fits = lo <= w <= hi
        verdict = "fits" if fits else ("too long" if w > hi else "too short")
        rows.append(row(name, w, "fit" if fits else "nofit", f"{w:.1f} px &middot; {verdict}"))
    return (f"<ol class='cands' aria-label='six invented names compared with a gap of "
            f"{GAP_PX:.2f} pixels; two fit'>{''.join(rows)}</ol>"
            "<figcaption>Invented names and widths. Two of six fit, so width alone cannot tell "
            "them apart. On real bars, dozens of names often fit one gap.</figcaption>")


def fig_evidence() -> str:
    layers = [
        ("Width", "the candidate fits the measured gap", "w"),
        ("Letter fragments", "tiny bits of letters peeking out at the bar's edges match", "f"),
        ("Sentence", "the name makes sense in the sentence around it", "s"),
        ("Same bar elsewhere", "it also fits every other place the same text was hidden", "r"),
        ("Independent source", "it appears, unhidden, in another release or record", "i"),
    ]
    lay = "".join(
        f"<li class='ly ly-{k}'><b>{t}</b><span>{d}</span></li>" for t, d, k in layers)
    ladder = (
        "<ol class='ladder' aria-label='evidence levels'>"
        "<li class='lv1'><span class='lvn'>Fits (width only)</span><span class='lvd'>passes the "
        "width test, nothing more</span></li>"
        "<li class='lv2'><span class='lvn'>Plausible</span><span class='lvd'>fits, and either "
        "appears in the documents or belongs to a person named on the page</span></li>"
        "<li class='lv3'><span class='lvn'>Supported</span><span class='lvd'>both, and where the "
        "letter fragments can be read they agree (they never contradict it)</span></li>"
        "<li class='lv4'><span class='lvn'>Corroborated</span><span class='lvd'>another document "
        "shows this text, unhidden, between the same words. Still a lead, checked by a person "
        "before anything is called confirmed.</span></li></ol>")
    return (f"<div class='ev'><ul class='layers' aria-label='evidence layers'>{lay}</ul>"
            f"{ladder}</div><figcaption>Each layer is tested on its own before we trust it. "
            "A result is labelled by the highest level it reaches. Width, letter fragments and "
            "same text elsewhere are in use; the sentence check is not built yet.</figcaption>")


def fig_bench() -> str:
    flow = (
        "<ol class='flow' aria-label='how the benchmark works'>"
        "<li><b>Make a page</b><span>write invented text we know</span></li>"
        "<li><b>Black it out</b><span>add bars like the real ones</span></li>"
        "<li><b>Run blind</b><span>our steps never see the answer</span></li>"
        "<li><b>Score</b><span>compare with the known answer</span></li></ol>")

    def meter(label, val, target, note):
        tgt = (f"<line class='tgt' x1='{target}%' y1='0' x2='{target}%' y2='12'/>"
               if target is not None else "")
        return (f"<div class='mt'><span class='mt-l'>{label}</span>"
                f"<svg class='mt-bar' width='100%' height='12' aria-hidden='true'>"
                f"<rect class='mt-bg' width='100%' height='12'/>"
                f"<rect class='mt-v' width='{val}%' height='12'/>{tgt}</svg>"
                f"<span class='mt-n'>{val:g}%</span><span class='mt-note'>{note}</span></div>")
    meters = (meter("Gap within 1 px", GAP_WITHIN_1PX, GAP_TARGET, f"goal {GAP_TARGET:g}%")
              + meter("Right name first, width only", NAME_TOP1, None,
                      "why step 06 matters")
              + meter("Right name first, with letter fragments", NAME_TOP1_PIXELS, None,
                      "pixel evidence added"))
    gate = (f"<p class='mt-gate'><b>0</b> unsafe passes: of {GATE_HAND_LABELS} bars we checked by "
            "hand, the gate never cleared one that protects a victim or that it should have "
            "been unsure about.</p>")
    return (f"{flow}<div class='meters'>{meters}</div>{gate}"
            f"<figcaption>Test set: {BENCH_PAGES} invented pages with {_n(BENCH_BARS)} bars. "
            "Numbers are from our latest run, good or bad.</figcaption>")


def fig_status(docs: int, bars: int) -> str:
    rows = [
        ("done", "Find every bar", f"{_n(docs)} documents, {_n(bars)} bars measured"),
        ("done", "Reproduce the font rendering", "pixel-exact where a page was rendered from a "
         f"known font: about {EXACT_LINE_SHARE}% of cleared bars. Most of the rest are scans "
         "and faxes no font reproduces exactly"),
        ("run", "Purpose gate", f"every bar classified; 0 unsafe passes on "
         f"{GATE_HAND_LABELS} hand-checked bars"),
        ("done", "Measure the gap", f"{GAP_WITHIN_1PX}% within 1 px; goal {GAP_TARGET:g}%"),
        ("prog", "Candidate lists", "ranked with trust levels and letter-fragment scores; "
         "tested end to end on real pages"),
        ("prog", "Evidence layers", "width, letter fragments and same text elsewhere in use; "
         "sentence check not started"),
        ("todo", "Confirmed results", "none. Nothing has been confirmed."),
    ]
    word = {"done": "done", "run": "running", "prog": "in progress", "todo": "not started"}
    li = "".join(
        f"<li class='stt st-{s}'><span class='stt-s'>{word[s]}</span><b>{t}</b>"
        f"<span class='stt-d'>{d}</span></li>" for s, t, d in rows)
    return f"<ol class='status-strip' aria-label='project status'>{li}</ol>"


# ------------------------------------------------------------------ page
def body(purpose: dict[str, int], docs: int) -> str:
    total = sum(purpose.values())
    cleared = purpose.get(data.NON_VICTIM_LIKELY, 0)
    toc_items = ["The problem", "Ethics first", "Why it's possible", "Measuring the gap",
                 "Candidates", "Evidence", "Tested first", "Where we are"]
    toc = "<nav class='hw-toc' aria-label='steps'>" + "".join(
        f"<a href='#s{i}'><b>{i:02d}</b>{t}</a>" for i, t in enumerate(toc_items, 1)) + "</nav>"
    hero = (
        "<header class='hw-hero'><p class='hw-kicker'>How it works</p>"
        "<h1>How we look under redaction bars, and when we refuse to.</h1>"
        "<p class='hw-lede'>Eight short steps, about three minutes. Every name and sentence in "
        "the pictures below is invented.</p></header>")
    steps = [
        step(1, "Black bars hide words",
             "<p>The released documents have black bars over some words. Most bars are there "
             "for good reasons, such as protecting victims.</p>", fig_problem()),
        step(2, "Ethics first: the purpose gate",
             "<p>Before anything else, each bar is sorted by <em>why</em> it is probably there. "
             "Only bars judged <strong>not protecting a victim</strong> are studied.</p>"
             "<p>Victim, staff-privacy and unsure bars are skipped. Their hidden text is never "
             "guessed or stored. <strong>When in doubt, skip.</strong></p>",
             fig_gate(purpose), "hw-gate"),
        step(3, "Why it is possible at all",
             "<p>Many of these pages were made by software at a fixed resolution, so every letter "
             "has an exact, predictable width.</p><p>We rebuilt that rendering (font, size, letter "
             "spacing, kerning) so our version matches the page pixel for pixel. Scanned and "
             "faxed pages cannot be matched that exactly, and we say so for each bar.</p>",
             fig_render()),
        step(4, "Measuring the gap",
             "<p>From the visible words on each side of a bar, we work out exactly where the "
             "hidden text starts and ends, to a fraction of a pixel.</p>", fig_gap()),
        step(5, "Candidates: what could fit?",
             "<p>We list possible texts: names and email addresses that appear unredacted "
             "elsewhere in the released documents, plus phone numbers and addresses.</p>"
             "<p>Each is drawn in the exact font, and only those matching the gap's width are "
             "kept. Often many fit. We call that <em>ambiguity</em>, and we report it.</p>",
             fig_candidates()),
        step(6, "Evidence, not guesses",
             "<p>Width alone is never enough. Independent kinds of evidence are combined, and "
             "every result carries one of four labels.</p>", fig_evidence()),
        step(7, "Tested before trusted",
             "<p>We built practice pages where we know the hidden answer, and measure every step "
             "on them. The numbers are shown as they are.</p>", fig_bench()),
        step(8, "Where the project is now",
             "<p>An honest status. No hidden text has been recovered or confirmed yet.</p>",
             fig_status(docs, total), "now"),
    ]
    rule = (f"<p class='hw-rule'><span>The rule</span>Of {_n(total)} bars, {_n(cleared)} "
            f"({_p(cleared, total):.1f}%) pass the purpose gate. The rest are never "
            "studied.</p>")
    return hero + toc + rule + "".join(steps)
