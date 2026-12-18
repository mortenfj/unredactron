"""Simple, documented person-name normalization shared by all loaders.

Kept deliberately simple so that lexicon/ (the corpus person list) can align to it:

    name_key(raw)  ->  ASCII-folded, lower-cased "first middle last" string
      1. Unicode NFKD, drop combining marks (accents): "José" -> "jose".
      2. Strip surrounding quotes and whitespace.
      3. "Last, First Middle" (exactly one comma, no '@') -> "First Middle Last".
      4. Lower-case; keep only letters, digits, spaces, '-' and "'"; every other
         character (".", "(", ...) becomes a space; collapse whitespace.
      5. Empty or letter-less results, and redacted strings, give None.

    email_key(raw) ->  lower-cased address, or None.

A participant string like 'Harold Q. <hqtravel@example.com>' gives
name_key 'harold q' and email_key 'hqtravel@example.com'. No alias merging is
done here (e.g. 'jeffrey e' vs 'jeffrey epstein'); that belongs in lexicon/.

Redaction markers (any '█', '[redacted]', '(b)(6)', '(b)(7)(c)', 'xxxxx') mark the
name part as redacted; we keep a redacted flag so that redacted participants are
countable but never become a person key.
"""

from __future__ import annotations

import re
import unicodedata

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+'\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_ANGLE_RE = re.compile(r"^(?P<name>.*?)\s*<(?P<addr>[^>]*)>\s*$")
_REDACTED_RE = re.compile(r"█|\[\s*redacted\s*\]|\(b\)\s*\(\d\)|\bredacted\b|x{4,}", re.I)
_KEEP_RE = re.compile(r"[^a-z0-9 '\-]+")


def is_redacted(s: str | None) -> bool:
    return bool(s) and bool(_REDACTED_RE.search(s))


def name_key(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip().strip("\"'`").strip()
    if not s or is_redacted(s) or _EMAIL_RE.fullmatch(s):
        return None
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    if s.count(",") == 1 and "@" not in s:
        last, first = (p.strip() for p in s.split(","))
        if first and last:
            s = f"{first} {last}"
    s = _KEEP_RE.sub(" ", s.lower())
    s = re.sub(r"\s+", " ", s).strip(" -'")
    if not s or not re.search(r"[a-z]", s):
        return None
    return s


def email_key(raw: str | None) -> str | None:
    if not raw or is_redacted(raw):
        return None
    m = _EMAIL_RE.search(raw)
    return m.group(0).lower().strip(".") if m else None


def parse_participant(raw: str | None) -> tuple[str | None, str | None, bool]:
    """'Name <addr>' | 'addr' | 'Name' -> (name_key, email_key, name_or_addr_redacted)."""
    if raw is None:
        return None, None, False
    s = raw.strip()
    m = _ANGLE_RE.match(s)
    if m:
        name, addr = m.group("name"), m.group("addr")
    elif _EMAIL_RE.fullmatch(s):
        name, addr = "", s
    else:
        name, addr = s, ""
    red = is_redacted(name) or is_redacted(addr)
    return name_key(name), email_key(addr), red
