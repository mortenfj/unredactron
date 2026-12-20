"""What kind of text a cleared bar hides, from the gate's role guess and the visible neighbours.

Attempted slots: names, email addresses (whole, local part, domain), and, since the owner allowed
it on 2026-12-19, phone numbers and postal addresses. Numbers that work as credentials or
financial identifiers (account, routing, card, passcode, PIN, SSN, tax id, passport, licence) are
never attempted.
"""
from __future__ import annotations

import re

SECRET_RE = re.compile(r"account|routing|\baba\b|swift|iban|\bcard\b|credit|debit|passcode|pass code|"
                       r"\bpin\b|password|ssn|social security|tax id|\bein\b|\btin\b|license|passport|"
                       r"policy number|member id|customer id|confirmation", re.I)
EMAIL_RE = re.compile(r"e-?mail|@|mailto", re.I)
PHONE_LABELS = {"tel", "tel.", "telephone", "phone", "ph", "fax", "facsimile", "mobile", "cell", "direct", "main"}
EMAIL_LABELS = {"email", "e-mail", "mail"}
PHONE_RE = re.compile(r"phone|fax|facsimile|\btel\b|telephone|mobile|cell|dial|number|extension|\bext\b", re.I)
ADDRESS_RE = re.compile(r"address|street|\bzip\b|suite|\bapt\b|postal", re.I)
NAME_RE = re.compile(r"name|sender|recipient|signature|signatory|attendee|\bfrom\b|\bto\b|\bcc\b|contact|"
                     r"passenger|\bpax\b|agent|attorney|lawyer|counsel|staff|employee|person|assistant|"
                     r"author|participant|caller|guest|client|associate|partner|executive|banker", re.I)

CONTACT_RE = re.compile(r"contact\s+(info|information|details|data)", re.I)

ATTEMPTED = ("name", "email", "email_local", "email_domain", "phone", "address")


def slot_type(role: str | None, left_text: str | None, right_text: str | None) -> str:
    """Return one of ATTEMPTED, or 'skip:<reason>'."""
    r = (role or "").strip()
    lt = (left_text or "").strip()
    rt = (right_text or "").strip()
    # credentials / financial identifiers first: never attempted, whatever else the role says
    if SECRET_RE.search(r):
        return "skip:secret_number"
    # a visible label right before the bar beats the gate's role guess
    label = lt.lower().rstrip(":").strip("[( ")
    if lt.endswith(":") and label in PHONE_LABELS:
        return "phone"
    if lt.endswith(":") and label in EMAIL_LABELS:
        return "email"
    emailish = bool(EMAIL_RE.search(r)) or "@" in lt[-1:] or rt.startswith("@") or lt.lower().endswith("mailto:")
    if emailish:
        if rt.startswith("@"):
            return "email_local"
        if lt.endswith("@"):
            return "email_domain"
        return "email"
    if ADDRESS_RE.search(r):
        return "address"
    if PHONE_RE.search(r):
        return "phone"
    if CONTACT_RE.search(r):
        return "skip:contact_info"      # phone, email or address: unknown which, so not attempted as a name
    if NAME_RE.search(r):
        return "name"
    return "skip:other"
