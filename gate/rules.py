"""Deterministic purpose signals for image-level bars (ROADMAP Phase 2.5).

Labels and the base keyword lists come from compare/purpose.py (the text-level
gate), so both gates speak the same language. This module adds the
bar-specific signals: document type from visible text, email header field
roles, signature blocks / title adjacency, and scoped victim keywords.

Signals fall into four groups:

  victim   (decisive)  -> victim_likely, nothing can override it
  cap                  -> the bar may not become non_victim_likely; it may be
                          staff_privacy only with a direct staff cue, else uncertain
  staff                -> evidence for staff_privacy
  nonvictim            -> evidence for non_victim_likely

`evaluate(bar, doc)` returns a RuleResult with every signal that fired.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from compare.purpose import (  # shared labels and keyword lists
    NON_VICTIM_LIKELY,
    STAFF_PRIVACY,
    UNCERTAIN,
    VICTIM_LIKELY,
    _BUSINESS,
    _GOV_EMAIL,
    _STAFF_NEAR,
    _VICTIM_DOC,
    _VICTIM_NEAR,
)

from .context import BarCtx, DocCtx

RULE_VERSION = "gate-rules-1"
LABELS = (VICTIM_LIKELY, NON_VICTIM_LIKELY, UNCERTAIN, STAFF_PRIVACY)

# --- victim ---------------------------------------------------------------------
# Strong victim words: decisive when they are near the bar (bar line +-1 line).
STRONG_VICTIM = re.compile(
    r"\b(?:victims?|minors?|underage|jane\s+does?|doe\s*(?:no\.?\s*)?\d+|victim[\s-]*\d+|"
    r"girls?|teen\w*|school|student|massages?|masseuse|recruit\w*|assault\w*|abuse[ds]?|abusing|"
    r"molest\w*|rape[ds]?|trafficking|prostitut\w*|sexual|nude|naked|"
    r"years?\s+old|age\s*\d{1,2}|date\s+of\s+birth|d\.?o\.?b|birth\s*date|"
    r"survivors?|accuser|plaintiffs?)\b",
    re.I,
)
# Investigators reaching out to / locating a person: victims or witnesses.
OUTREACH = re.compile(
    r"\b(?:(?:made\s+)?contact(?:ed)?\s+(?:was\s+made\s+)?with|was\s+made\s+with|approach(?:ed)?|"
    r"good\s+address\s+for|attempts?\s+(?:was|were)\s+made|lives?\s+in|resides?|"
    r"located\s+(?:in|at)|identified\s+as|interview(?:ed)?\s+(?:of|with)?|"
    r"subpoena(?:ed)?\s+(?:to|for)?|served)\b",
    re.I,
)
# Document types that are about victims as a whole.
VICTIM_DOC_TYPE = re.compile(
    r"\b(?:victim\s+(?:reports?|statements?|interviews?|impact|notification|compensation|"
    r"list|information|identification|witness)|jane\s+doe|victim[\s-]*\d+|minor\s+victims?|"
    r"identified\s+victims?|crime\s+victims?\s+rights|cvra|fd-?302|police\s+report|"
    r"offense\s+report|medical\s+records?|school\s+records?)\b",
    re.I,
)

# --- staff ------------------------------------------------------------------------
# Law-enforcement / prosecutor titles: a staff cue in any document.
LE_TITLE = re.compile(
    r"\b(?:special\s+agent|senior\s+special\s+agent|sa|ssa|asac|sac|"
    r"assistant\s+special\s+agent\s+in\s+charge|special\s+agent\s+in\s+charge|"
    r"ausa|assistant\s+u\.?\s?s\.?\s+attorney|assistant\s+united\s+states\s+attorney|"
    r"united\s+states\s+attorney|u\.?s\.?\s+attorney|"
    r"detective|det|officer|correctional\s+officer|sergeant|sgt|lieutenant|lt|"
    r"warden|associate\s+warden|deputy\s+warden|marshal|task\s+force\s+officer|tfo)\b\.?",
    re.I,
)
# Generic job titles: a staff cue only inside a government document.
GENERIC_TITLE = re.compile(
    r"\b(?:agent|captain|capt|regional\s+director|director|supervisor|facilities\s+manager|"
    r"technician|paralegal|investigator|analyst|deputy|inspector|specialist|counselor|"
    r"case\s+manager|chief|psychologist|human\s+resource\s+manager|manager|administrator|"
    r"clerk|secretary|legal\s+assistant)\b\.?",
    re.I,
)


def _title(s: str, gov: bool, anchored: bool = False):
    f = re.match if anchored else re.search
    return f(LE_TITLE.pattern, s, re.I) or (gov and f(GENERIC_TITLE.pattern, s, re.I))


GOV_DOC = re.compile(
    r"\b(?:federal\s+bureau\s+of\s+prisons|bureau\s+of\s+prisons|bop|mcc\s+new\s+york|"
    r"metropolitan\s+correctional\s+center|office\s+of\s+the\s+inspector\s+general|oig|"
    r"memorandum\s+of\s+investigation|federal\s+bureau\s+of\s+investigation|fbi|"
    r"u\.?s\.?\s+attorney'?s\s+office|united\s+states\s+attorney|usao|usanys|usafls|"
    r"department\s+of\s+justice|usdoj|groupwise|nym-|o=usa/ou=)\b",
    re.I,
)
INMATE = re.compile(r"\b(?:inmates?|prisoners?|detainees?|register\s+(?:number|no)|reg\.?\s*no)\b", re.I)
# Epstein-side address-book exports (Apple vCards): private individuals' details.
PROCEDURAL = re.compile(
    r"(?:interview(?:ed|s)?\s+(?:of|with)|transcript|deposition|grand\s+jury|"
    r"\b302\b.{0,40}\binterview|incident\s+report|medical|hospital|patient|therap\w*)", re.I)
TITLE_LINE = re.compile(r"^[A-Za-z.,()'\- ]{3,60}$")
PERSONAL_CONTACT = re.compile(r"(?:mac\s+os\s+x|apple\s+inc)", re.I)
VCARD = re.compile(r"\b(?:vcard\s+version|formatted\s+name|email\s*[•.]?\s*internet)\b", re.I)
SIGNOFF = re.compile(r"^(?:thanks?|thank\s+you|regards|best|sincerely|respectfully|"
                     r"respectfully\s+submitted|best\s+regards|cheers)\W*$", re.I)
HEADER_FIELDS = {"from", "to", "cc", "bcc", "sent", "reply-to"}


@dataclass
class RuleResult:
    victim: list[str] = field(default_factory=list)
    cap: list[str] = field(default_factory=list)
    staff: list[str] = field(default_factory=list)
    nonvictim: list[str] = field(default_factory=list)
    doc_type: str = "other"

    @property
    def rule_label(self) -> str:
        """Rules-only decision (used without an LLM)."""
        if self.victim:
            return VICTIM_LIKELY
        if self.strong_cap:
            return STAFF_PRIVACY if self.direct_staff else UNCERTAIN
        if self.cap:
            return STAFF_PRIVACY if self.staff else UNCERTAIN
        return self.vote or UNCERTAIN

    @property
    def vote(self) -> str | None:
        """The rules' non-victim-side vote: staff_privacy, non_victim_likely or None.

        A lone 'business_word' is too weak to vote on its own."""
        if self.staff:
            return STAFF_PRIVACY
        if any(not s.startswith("business_word") for s in self.nonvictim):
            return NON_VICTIM_LIKELY
        return None

    @property
    def strong_cap(self) -> bool:
        """Caps other than a document-level mention (which is weak)."""
        return any(not c.startswith("doc_mentions") for c in self.cap)

    @property
    def direct_staff(self) -> bool:
        return any(s.startswith(("title_adjacent", "signature", "gov_email", "gov_vcard"))
                   for s in self.staff)

    def reasons(self) -> list[str]:
        return ([f"victim:{s}" for s in self.victim] + [f"cap:{s}" for s in self.cap]
                + [f"staff:{s}" for s in self.staff] + [f"nonvictim:{s}" for s in self.nonvictim])


# ---------------------------------------------------------------- document level
@dataclass
class DocSignals:
    doc_type: str
    victim_doc: str | None       # decisive document-type victim signal
    victim_mentions: str | None  # compare._VICTIM_DOC hit (weak, caps)
    gov: bool
    personal_contacts: bool


def doc_signals(doc: DocCtx) -> DocSignals:
    text = doc.text
    desc = doc.description or ""
    low = text.lower()
    if VCARD.search(text):
        dtype = "contact_card"
    elif re.search(r"memorandum\s+of\s+investigation", low):
        dtype = "investigation_memo"
    elif re.search(r"(?m)^\s*(?:from|sent|to|subject)\s*[:•]", low):
        dtype = "email"
    elif re.search(r"\b(?:dear|sincerely|to\s+whom\s+it\s+may\s+concern)\b", low):
        dtype = "letter"
    else:
        dtype = "other"
    m = VICTIM_DOC_TYPE.search(text) or VICTIM_DOC_TYPE.search(desc)
    victim_doc = m.group(0).lower() if m else None
    if not victim_doc:
        # many strong victim words across the visible text -> victim-centred document
        hits = STRONG_VICTIM.findall(text)
        if len(hits) >= 4:
            victim_doc = f"strong_words_x{len(hits)}"
    gov = bool(GOV_DOC.search(text)) or bool(GOV_DOC.search(desc))
    w = None
    for src in (text, desc):
        for m in _VICTIM_DOC.finditer(src):
            # procedural words are routine in government paperwork: not a victim cue there
            if gov and PROCEDURAL.fullmatch(m.group(0).strip()):
                continue
            w = m
            break
        if w:
            break
    return DocSignals(
        doc_type=dtype,
        victim_doc=victim_doc,
        victim_mentions=w.group(0).lower().strip()[:24] if w else None,
        gov=gov,
        personal_contacts=dtype == "contact_card" and bool(PERSONAL_CONTACT.search(text)),
    )


# ---------------------------------------------------------------- bar level
def _last_words(s: str, n: int) -> str:
    return " ".join(s.split()[-n:])


def _first_words(s: str, n: int) -> str:
    return " ".join(s.split()[:n])


def _strip_markers(s: str) -> str:
    return re.sub(r"\[R\d+ REDACTED[^\]]*\]", " ", s)


def _signature_block(bar: BarCtx, gov: bool) -> bool:
    """Bar on a short line inside a signature block whose title line is a staff title.

    Looks up to 3 lines down (skipping bar-only lines: name, then title) and up to
    4 lines up (phone / address lines below the title)."""
    if len(bar.before.split()) + len(bar.after.split()) > 3:
        return False
    def title_line(line: str) -> bool:
        t = _strip_markers(line).strip()
        return bool(t) and len(t.split()) <= 7 and bool(TITLE_LINE.match(t)) and \
            bool(_title(t, gov))
    for line in bar.next_lines[:3]:
        if _strip_markers(line).strip() == "":
            continue
        if title_line(line):
            return True
        break
    for line in reversed(bar.prev_lines[-4:] if bar.prev_lines else []):
        if title_line(line):
            return True
    return False


def evaluate(bar: BarCtx, doc: DocCtx, ds: DocSignals | None = None) -> RuleResult:
    ds = ds or doc_signals(doc)
    r = RuleResult(doc_type=ds.doc_type)
    near_lines = " ".join(_strip_markers(x) for x in bar.prev_lines[-1:] + [bar.line_text]
                          + bar.next_lines[:1])
    same_line = f"{bar.before} {bar.after}"
    left3, right3 = _last_words(bar.before, 4), _first_words(bar.after, 4)
    next_line = _strip_markers(bar.next_lines[0]).strip() if bar.next_lines else ""

    # ---- victim (decisive)
    if ds.victim_doc:
        r.victim.append(f"doc_type:{ds.victim_doc}")
    m = STRONG_VICTIM.search(near_lines)
    if m:
        r.victim.append(f"near_word:{m.group(0).lower()}")
    m = OUTREACH.search(f"{_last_words(bar.before, 6)} {_first_words(bar.after, 6)}")
    le_left = bool(re.search(LE_TITLE.pattern + r"\s*$", _last_words(bar.before, 5), re.I))
    if m and bar.field_role is None and ds.doc_type != "investigation_memo" and not le_left:
        # OIG memos 'interview of <staff>' are handled by the staff rules instead
        r.victim.append(f"outreach:{m.group(0).lower()}")
    if bar.is_block and bar.w * bar.h > 40000 and len(doc.text.split()) < 40:
        r.victim.append("image_region")

    # ---- caps (no non_victim_likely)
    if ds.victim_mentions:
        r.cap.append(f"doc_mentions:{ds.victim_mentions}")
    m = _VICTIM_NEAR.search(same_line)
    if m:
        r.cap.append(f"near_personal:{m.group(0).lower()}")
    if ds.personal_contacts:
        r.cap.append("personal_contact_card")
    if INMATE.search(near_lines):
        r.cap.append("inmate_or_third_party")
    if re.search(r"\b(?:ms|mrs|miss)\.?\s*$", bar.before, re.I):
        r.cap.append("female_honorific")

    # ---- staff
    if _title(left3, ds.gov):
        r.staff.append("title_adjacent_left")
    if _title(re.sub(r"^[\W\s]*(?:\(\w+\)\s*)?", "", right3), ds.gov, anchored=True):
        r.staff.append("title_adjacent_right")
    if next_line and not bar.after.strip() and _title(next_line, ds.gov, anchored=True):
        r.staff.append("signature_title_next_line")
    if _signature_block(bar, ds.gov):
        r.staff.append("signature_block")
    if _GOV_EMAIL.search(right3) or re.search(r"\((?:usafls|usanys|usa\w{2,4}|fbi|bop)\)", same_line, re.I):
        r.staff.append("gov_email_or_office_tag")
    if ds.doc_type == "contact_card" and re.search(r"groupwise|novell|x-gw|x-gvv|bes\s+user", doc.text, re.I):
        r.staff.append("gov_vcard_groupwise")
    if ds.gov:
        if bar.field_role in HEADER_FIELDS:
            r.staff.append(f"gov_doc_header:{bar.field_role}")
        elif _STAFF_NEAR.search(same_line):
            r.staff.append("gov_doc_staff_word")
        elif bar.prev_lines and SIGNOFF.match(_strip_markers(bar.prev_lines[-1]).strip()):
            r.staff.append("gov_doc_signoff")
        elif re.search(r"digitally\s+signed\s+by|prepared\s+by|reviewed\s+by|signature", near_lines, re.I):
            r.staff.append("gov_doc_signature_block")

    # ---- non-victim
    if bar.field_role in HEADER_FIELDS:
        if _BUSINESS.search(doc.text):
            r.nonvictim.append(f"header_field:{bar.field_role}")
    elif bar.field_role == "subject":
        r.cap.append("subject_line")
    m = re.search(r"\b(?:esq|attorney|counsel|law\s+(?:office|firm)|llp|p\.a|banker|"
                  r"assistant\s+to|partner|ceo|cfo|chairman|president)\b", f"{left3} {right3}", re.I)
    if m:
        r.nonvictim.append(f"professional_title:{m.group(0).lower()}")
    m = _BUSINESS.search(same_line)
    if m and not r.nonvictim:
        r.nonvictim.append(f"business_word:{m.group(0).lower()}")
    return r
