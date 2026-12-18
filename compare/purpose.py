"""Purpose classification for a redaction: what is it most likely protecting?

Project policy: we only recover redactions that do NOT protect victims. Every
recovered span (text-level here, image-level bars later in roadmap Phase 2.5) is
classified from the *visible* context and document type only:

  victim_likely      any victim signal in the document or near the span
  staff_privacy      names / addresses of law-enforcement or government staff
  non_victim_likely  header fields or surroundings of business, legal, financial,
                     political or scheduling correspondence, with no victim signal
  uncertain          everything else

Only staff_privacy and non_victim_likely may have their text stored. The rules are
deliberately aggressive about victim signals: a victim span slipping through costs far
more than a lost non-victim recovery. Any single victim signal wins over every
other signal.
"""

from __future__ import annotations

import re

VICTIM_LIKELY = "victim_likely"
NON_VICTIM_LIKELY = "non_victim_likely"
STAFF_PRIVACY = "staff_privacy"
UNCERTAIN = "uncertain"
STORABLE = {NON_VICTIM_LIKELY, STAFF_PRIVACY}
# Bump whenever the rules change; outputs carry it so the gate/ package can re-label.
GATE_VERSION = "purpose-rules-v2"

# --- victim signals ---------------------------------------------------------------
# Document-type signals (anywhere in the document text or description).
_VICTIM_DOC = re.compile(
    r"""
    \bvictims?\b | \bminors?\b | \bunderage\b | \bjane\s+does?\b | \bdoe\s*(?:no\.?\s*)?\d+\b
  | \bvictim[\s-]*\d+\b | \bv-\d+\b | \bfd-?302\b | \b302\b.{0,40}\binterview
  | \binterview(?:ed|s)?\s+(?:of|with)\b | \bwitness\s+statement | \bsworn\s+statement
  | \bpolice\s+report | \bincident\s+report | \boffense\s+report | \bcase\s+report
  | \bdeposition\b | \bgrand\s+jury\b | \btranscript\b
  | \bschool\b | \bhigh\s+school\b | \bstudent\b | \bclass\s+schedule | \bgrade\s+\d
  | \bmedical\b | \bhospital\b | \bpatient\b | \bdiagnos | \bprescription\b | \btherap
  | \bmassages?\b | \bmasseuse\b | \brecruit | \bsexual | \bsex\b | \babuse | \bassault
  | \bmolest | \brape\b | \bprostitut | \btrafficking\b | \bgirls?\b | \bteen
  | \byears?\s+old\b | \bage\s*\d{1,2}\b | \bdate\s+of\s+birth\b | \bd\.?o\.?b\b | \bbirth\s*date
  | \bnude | \bnaked\b | \bbikini\b | \bphotos?\s+of\s+(?:a\s+)?(?:young|person|woman|girl)
  | \bface\s+(?:obscured|blurred|redacted|covered) | \bperson\s+(?:in|wearing)\b
  | \bsocial\s+security | \bssn\b | \bdriver'?s?\s+licen[cs]e | \bpassport\s+(?:no|number|\#)
    """,
    re.IGNORECASE | re.VERBOSE,
)
# Words that, near the span, mark it as a victim reference.
_VICTIM_NEAR = re.compile(
    r"\b(?:victims?|minors?|girls?|jane|doe|age|aged|school|massages?|recruit\w*|"
    r"young|teen\w*|daughter|mother|father|parents?|family|her|she|friend|"
    r"model|modeling|apartment|phone\s+number|cell|home|address|dob|born)\b",
    re.IGNORECASE,
)

# --- staff signals ---------------------------------------------------------------
_STAFF_NEAR = re.compile(
    r"\b(?:special\s+agent|sa|ssa|asac|sac|fbi|usanys|usdoj|doj|ausa|assistant\s+united\s+states|"
    r"u\.?s\.?\s+attorney|detective|det|officer|sergeant|sgt|lieutenant|lt|task\s+force|"
    r"bop|warden|marshal|usms|analyst|paralegal|investigator|field\s+office|resident\s+agency|"
    r"fbi\.gov|usdoj\.gov|ic\.fbi\.gov|bop\.gov)\b",
    re.IGNORECASE,
)
_GOV_EMAIL = re.compile(r"@[\w.-]*\.(?:gov|mil)\b", re.IGNORECASE)

# --- non-victim signals ------------------------------------------------------------
_HEADER_FIELD = re.compile(r"(?:^|\s)(?:\*\*)?(?:from|to|cc|bcc|sent|subject|date)(?:\*\*)?\s*:\s*\**\s*$", re.I)
_BUSINESS = re.compile(
    r"\b(?:meeting|meet|invoice|wire|payment|transfer|account|bank|fund|investment|"
    r"portfolio|tax|trust|estate|foundation|board|company|corporation|llc|inc|ltd|"
    r"esq|attorney|counsel|law\s+office|lawyer|court|motion|filing|contract|agreement|"
    r"schedule|calendar|dinner|lunch|breakfast|conference|call|flight|travel|hotel|"
    r"senator|governor|president|minister|ambassador|ceo|cfo|chairman|director|"
    r"professor|dr|university|press|media|interview\s+request|journalist|reporter)\b",
    re.IGNORECASE,
)


_TITLE_ORG = re.compile(
    r"\b(?:esq|esquire|attorney|counsel|partner|president|ceo|cfo|coo|chairman|chair|director|"
    r"managing\s+director|vice\s+president|vp|professor|prof|dr|senator|governor|minister|ambassador|"
    r"secretary|congressman|congresswoman|judge|hon|llc|llp|l\.l\.p|inc|ltd|corp|corporation|p\.?c|"
    r"bank|capital|partners|group|holdings|foundation|university|institute|associates|"
    r"jpmorgan|morgan|goldman|deutsche)\b",
    re.IGNORECASE,
)
_COURT_ROLE = re.compile(
    r"\b(?:counsel\s+for|attorneys?\s+for|plaintiffs?|defendants?|respondent|petitioner|"
    r"intervenor|movant|esq|bar\s+no|appearing\s+for|on\s+behalf\s+of)\b",
    re.IGNORECASE,
)
_COURT_DOC = re.compile(r"\b(?:united\s+states\s+district\s+court|case\s+no|civil\s+action|docket|\bv\.\s)",
                        re.IGNORECASE)


def classify(
    span_text: str,
    before: str,
    after: str,
    doc_text: str = "",
    doc_description: str = "",
) -> tuple[str, str]:
    """Return (purpose, rule) for one redaction.

    span_text is used only for shape checks (gov e-mail domain); its content is never
    the reason for a non-victim label on its own. before/after are the visible words
    next to the span; doc_text / doc_description cover the whole document.
    """
    doc = f"{doc_description or ''}\n{doc_text or ''}"
    m = _VICTIM_DOC.search(doc)
    if m:
        return VICTIM_LIKELY, f"doc_victim_signal:{m.group(0).lower().strip()[:20]}"
    near = f"{before[-200:]} {after[:200]}"
    m = _VICTIM_NEAR.search(near)
    if m:
        return VICTIM_LIKELY, f"near_victim_word:{m.group(0).lower()}"
    if _GOV_EMAIL.search(span_text or ""):
        return STAFF_PRIVACY, "gov_email_domain"
    if _STAFF_NEAR.search(near):
        return STAFF_PRIVACY, "near_staff_word"
    # non_victim_likely needs >= 2 independent signals, at least one structural
    # (where the span sits: header role or court role). A nearby word alone is never enough.
    structural, lexical = [], []
    if _HEADER_FIELD.search(before[-40:]) and _BUSINESS.search(doc):
        structural.append("header_role_in_business_correspondence")
    if _COURT_ROLE.search(near) and _COURT_DOC.search(doc):
        structural.append("court_party_or_counsel_role")
    if _TITLE_ORG.search(near) or _TITLE_ORG.search(span_text or ""):
        lexical.append("title_or_organisation")
    if _BUSINESS.search(near):
        lexical.append("business_word_near")
    signals = structural + lexical
    if structural and len(signals) >= 2:
        return NON_VICTIM_LIKELY, "+".join(signals)
    return UNCERTAIN, ("single_signal:" + signals[0]) if signals else "no_signal"


# --- hard rule: Data Set 8 replacement ------------------------------------------------
# DOJ replaced Data Set 8 because the original release exposed victim information
# (DOJ letter of 5 Feb 2026 to the court, US v. Maxwell, Dkt 850). Redactions added in
# the replacement (VOL00008-OFFICIAL-DOJ-LATEST) are therefore victim-protective by
# definition, and anything an original Volume 8 copy (VOL00008, VOL00008-2) reveals
# must never be recovered. This rule is not configurable on purpose.
WITHDRAWN_ORIGINAL_BATCHES = frozenset({"VOL00008", "VOL00008-2"})
REPLACEMENT_BATCHES = frozenset({"VOL00008-OFFICIAL-DOJ-LATEST"})
VOL8_FAMILY = WITHDRAWN_ORIGINAL_BATCHES | REPLACEMENT_BATCHES


def excluded_pair(batch_a: str | None, batch_b: str | None) -> bool:
    """True if a pair must not be compared at all: an original Volume 8 copy against
    the replacement, or two Volume 8 copies against each other (both sides belong to a
    release that was withdrawn or re-redacted for victim protection)."""
    return (batch_a in VOL8_FAMILY) and (batch_b in VOL8_FAMILY)


def forced_victim(revealing_batch: str | None, redacted_batch: str | None = None) -> bool:
    """Always victim_likely: spans revealed by a withdrawn original Volume 8 copy, and
    spans redacted in the Volume 8 replacement (whatever copy reveals them)."""
    return revealing_batch in WITHDRAWN_ORIGINAL_BATCHES or redacted_batch in REPLACEMENT_BATCHES
