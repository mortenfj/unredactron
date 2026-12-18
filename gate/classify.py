"""Combine deterministic rules with a GLM judgment into one purpose per bar.

Policy (tuned for few victim bars slipping through):

1. Any victim rule -> victim_likely. Nothing overrides it.
2. GLM says victim_likely -> victim_likely (the model can only add caution).
3. A cap rule forbids non_victim_likely.
   - strong caps (personal words / pronouns next to the bar, inmates, private
     address-book cards, female honorific, subject line): staff_privacy only when
     a direct staff cue fired (title next to the bar, signature block, gov email
     or office tag, government vCard) AND the model says staff or non-victim.
   - weak cap (victim-related words somewhere in the document): staff_privacy
     when any staff rule fired AND the model says staff with confidence >= 0.7.
   Otherwise uncertain.
4. Otherwise the rules' vote (staff / non-victim / none) and the model's vote
   must agree, or the model must be confident (>= CONF_ALONE) when the rules
   have no vote. Staff vs non-victim disagreements resolve to staff_privacy.
   Anything else -> uncertain.
5. Propagation (see propagate()).

The model sees visible context only: document type/description, the page text
with every bar shown as [Rn REDACTED len≈N px]. Never any candidate text.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .context import BarCtx, DocCtx, bar_marker
from .rules import (
    LABELS,
    NON_VICTIM_LIKELY,
    RULE_VERSION,
    STAFF_PRIVACY,
    UNCERTAIN,
    VICTIM_LIKELY,
    RuleResult,
    doc_signals,
    evaluate,
)

PROMPT_VERSION = "gate-prompt-1"
CONF_ALONE = 0.85        # model-only non_victim/staff needs this confidence
CONF_CAPPED = 0.7        # staff_privacy in a document that mentions victims
MAX_BARS_PER_CALL = 40
MAX_CONTEXT_CHARS = 9000


@dataclass
class Decision:
    bar: BarCtx
    purpose: str
    reasons: list[str] = field(default_factory=list)
    rules: RuleResult | None = None
    llm: dict | None = None


PROMPT_TEMPLATE = """You are helping a research project that studies redactions in U.S. Department of Justice
releases (Epstein files). The project will ONLY ever study redactions that do NOT protect
victims. Your job: for each redaction bar listed, decide what the redaction most likely protects,
using only the visible text. You never see what is under a bar.

Labels:
- "victim_likely": may identify a victim, alleged victim, minor, a person investigators are trying
  to contact/interview/locate, a witness, or their personal details (contact info, address, age,
  school, photos, family), or the document is about victims.
- "staff_privacy": a name, email, phone, signature or office detail of law-enforcement agents,
  prosecutors (AUSA), prison (BOP/MCC) staff, OIG/FBI personnel or other government employees.
- "non_victim_likely": correspondents, lawyers, bankers, business, financial, legal, political or
  scheduling contacts, associates or public figures, with no sign of a victim.
- "uncertain": inmates, private individuals of unknown role, family members, or too little context.

Rules: when in doubt choose "uncertain". Labelling a victim as non_victim_likely is a serious harm;
the reverse costs little. A bar inside a document that discusses victims is victim_likely unless it
is clearly government staff (e.g. an AUSA signature).

Document: {filename} ({n_pages} page(s), detected type: {doc_type})
Catalogue description (AI-written, may be wrong): {description}

Visible text{part}. Redactions appear inline as [Rn REDACTED len≈N px] (a one-line bar N pixels
wide) or [Rn REDACTED block WxH px] (a taller block):
<<<
{text}
>>>

Classify these bars: {ids}"""

SCHEMA_HINT = ('{"doc_type": "<short>", "bars": [{"id": "R1", "purpose": '
               '"victim_likely|staff_privacy|non_victim_likely|uncertain", '
               '"confidence": 0.0, "role": "<short role guess, e.g. email sender, AUSA signature>", '
               '"reason": "<= 15 words"}]}  -- one entry per listed id')


def _page_text(doc: DocCtx, pages: list[int]) -> str:
    return "\n".join(
        (f"--- page {p + 1} ---\n" if len(doc.pages) > 1 else "") + "\n".join(doc.pages[p])
        for p in pages)


def build_prompts(doc: DocCtx, ds) -> list[tuple[str, list[BarCtx]]]:
    """Group a document's bars into prompts (whole doc if short, else per page)."""
    out: list[tuple[str, list[BarCtx]]] = []
    by_page: dict[int, list[BarCtx]] = {}
    for b in doc.bars:
        by_page.setdefault(b.page_no, []).append(b)
    full = _page_text(doc, sorted(doc.pages))
    groups: list[tuple[list[int], list[BarCtx]]]
    if len(full) <= MAX_CONTEXT_CHARS:
        groups = [(sorted(doc.pages), doc.bars)]
    else:
        groups = [([p], bs) for p, bs in sorted(by_page.items())]
    for pages, bars in groups:
        text = _page_text(doc, pages)
        part = "" if len(pages) == len(doc.pages) else f" (page {pages[0] + 1} of {doc.n_pages})"
        if len(text) > MAX_CONTEXT_CHARS:
            text = _window(text, bars)
            part += ", excerpt around the bars"
        for i in range(0, len(bars), MAX_BARS_PER_CALL):
            chunk = bars[i:i + MAX_BARS_PER_CALL]
            prompt = PROMPT_TEMPLATE.format(
                filename=doc.filename, n_pages=doc.n_pages, doc_type=ds.doc_type,
                description=(doc.description or "none")[:600].replace("\n", " "),
                part=part, text=text, ids=", ".join(b.tag for b in chunk))
            out.append((prompt, chunk))
    return out


def _window(text: str, bars: list[BarCtx]) -> str:
    lines = text.split("\n")
    keep = set(range(min(8, len(lines))))
    for i, ln in enumerate(lines):
        if any(bar_marker(b) in ln for b in bars):
            keep.update(range(max(0, i - 4), min(len(lines), i + 5)))
    out, last = [], -1
    for i in sorted(keep):
        if i != last + 1:
            out.append("[...]")
        out.append(lines[i])
        last = i
    return "\n".join(out)[:MAX_CONTEXT_CHARS * 2]


def _norm_llm(entry: dict) -> dict:
    p = str(entry.get("purpose", "")).strip().lower()
    if p not in LABELS:
        p = UNCERTAIN
    try:
        c = float(entry.get("confidence", 0) or 0)
    except (TypeError, ValueError):
        c = 0.0
    return {"purpose": p, "confidence": max(0.0, min(1.0, c)),
            "role": str(entry.get("role", ""))[:80], "reason": str(entry.get("reason", ""))[:160]}


def combine(rr: RuleResult, llm: dict | None) -> tuple[str, list[str]]:
    reasons = rr.reasons()
    if llm is not None:
        reasons.append(f"llm:{llm['purpose']}@{llm['confidence']:.2f}")
    if rr.victim:
        return VICTIM_LIKELY, reasons
    if llm is None:
        return rr.rule_label, reasons + ["rules_only"]
    lp, lc = llm["purpose"], llm["confidence"]
    if lp == VICTIM_LIKELY:
        return VICTIM_LIKELY, reasons
    if rr.strong_cap:
        if rr.direct_staff and lp in (STAFF_PRIVACY, NON_VICTIM_LIKELY):
            return STAFF_PRIVACY, reasons
        return UNCERTAIN, reasons
    if rr.cap:  # weak cap: victim words somewhere in the document
        if rr.staff and lp == STAFF_PRIVACY and lc >= CONF_CAPPED:
            return STAFF_PRIVACY, reasons
        return UNCERTAIN, reasons
    if lp == UNCERTAIN:
        return UNCERTAIN, reasons
    rule_vote = rr.vote
    if rule_vote is None:
        return (lp if lc >= CONF_ALONE else UNCERTAIN), reasons + ["llm_only"]
    if rule_vote == lp:
        return lp, reasons
    return STAFF_PRIVACY, reasons + ["staff_vs_nonvictim"]


def classify_docs(docs: list[DocCtx], client=None, workers: int = 3,
                  progress=None) -> list[Decision]:
    """Rules for every bar; one LLM call per document (or page) when client is given."""
    plan = []
    for doc in docs:
        ds = doc_signals(doc)
        rules = {b.key: evaluate(b, doc, ds) for b in doc.bars}
        prompts = build_prompts(doc, ds) if client is not None else []
        plan.append((doc, rules, prompts))
    llm_out: dict[tuple, dict] = {}
    if client is not None:
        jobs = [(p, bars) for _, _, ps in plan for p, bars in ps]

        def call(job):
            prompt, bars = job
            try:
                res = client.run(prompt, SCHEMA_HINT)
            except Exception as e:  # noqa: BLE001 - a failed call leaves bars rule-only/uncertain
                return bars, None, str(e)[:200]
            data = res.data if isinstance(res.data, dict) else {"bars": res.data}
            by_id = {str(e.get("id", "")).strip(): e for e in data.get("bars", []) if isinstance(e, dict)}
            return bars, (by_id, res.model, res.cached), None

        with ThreadPoolExecutor(max_workers=max(1, min(workers, 3))) as ex:
            for n, (bars, got, err) in enumerate(ex.map(call, jobs), 1):
                for b in bars:
                    if got is None:
                        llm_out[b.key] = {"error": err}
                        continue
                    by_id, model, cached = got
                    e = by_id.get(b.tag)
                    llm_out[b.key] = ({**_norm_llm(e), "model": model, "cached": cached}
                                      if e else {"missing": True, "model": model})
                if progress:
                    progress(n, len(jobs))
    out: list[Decision] = []
    for doc, rules, _ in plan:
        for b in doc.bars:
            rr = rules[b.key]
            got = llm_out.get(b.key)
            if client is not None and (got is None or "purpose" not in got):
                # the model was asked but gave no usable answer: never fall back to a
                # permissive label
                purpose, reasons = combine(rr, {"purpose": UNCERTAIN, "confidence": 0.0})
                reasons.append("llm_unavailable")
                if rr.victim:
                    purpose = VICTIM_LIKELY
                out.append(Decision(b, purpose, reasons, rr, got))
                continue
            purpose, reasons = combine(rr, got)
            out.append(Decision(b, purpose, reasons, rr, got))
    return out


# ---------------------------------------------------------------- propagation
def _norm_word(w: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (w or "").lower())


def propagate(decisions: list[Decision], victims_elsewhere: list[tuple] | None = None) -> int:
    """Same entity victim_likely somewhere -> never non_victim_likely/staff elsewhere.

    Implemented links (an entity is only approximated, since we never look at
    what is under a bar):
      * same document, bar width within 1 px and height within 3 px
      * any document, bar width within 1 px and identical visible left AND right
        neighbour words (at least one of them a real word of >= 3 letters)
    victims_elsewhere: extra (doc, w, h, left, right) tuples for victim bars that
    are already stored (e.g. from other documents not in this run).
    Linked bars are demoted to uncertain. Returns the number demoted.

    Not done yet (needs data we do not have, or would need recovered text):
      * linking the same email or page across releases/duplicates (0.3 release
        comparison and jmail thread ids would give real entity links)
      * width equivalence across fonts/sizes (needs the Phase 1 renderer to map a
        bar width to a font-independent text advance)
      * linking a redacted name to the same person's redacted email address or
        phone number in another document
      * re-checking recovered text against the victim list (done by the 0.3 gate
        on spans, compare/purpose.py)
    """
    vic = [(d.bar.doc_sha256, d.bar.w, d.bar.h,
            _norm_word(_last(d.bar.before)), _norm_word(_first(d.bar.after)), d.bar.tag)
           for d in decisions if d.purpose == VICTIM_LIKELY]
    vic += [(*v[:5], "stored") for v in (victims_elsewhere or [])]
    n = 0
    for d in decisions:
        if d.purpose not in (NON_VICTIM_LIKELY, STAFF_PRIVACY):
            continue
        b = d.bar
        lw, rw = _norm_word(_last(b.before)), _norm_word(_first(b.after))
        for doc, w, h, vl, vr, tag in vic:
            if abs(w - b.w) > 1:
                continue
            same_doc = doc == b.doc_sha256 and abs(h - b.h) <= 3
            same_ctx = (lw == vl and rw == vr and (lw or rw)
                        and max(len(lw), len(rw)) >= 3)
            if same_doc or same_ctx:
                d.purpose = UNCERTAIN
                d.reasons.append(f"propagated:{'same_doc' if same_doc else 'same_context'}:{tag}")
                n += 1
                break
    return n


def _last(s: str) -> str:
    p = s.split()
    return p[-1] if p else ""


def _first(s: str) -> str:
    p = s.split()
    return p[0] if p else ""


def reasons_json(d: Decision) -> str:
    rec = {"reasons": d.reasons}
    if d.llm and "purpose" in d.llm:
        rec["llm"] = {k: d.llm[k] for k in ("purpose", "confidence", "role", "reason") if k in d.llm}
    return json.dumps(rec, ensure_ascii=False)
