"""Bar-panel sections contributed by other workstreams.

Each section is a provider `fn(con, sha, page_no, idx) -> dict | None`. None means
"not available yet" and the panel says so. To plug in a workstream, replace the
stub provider below with one that reads its table(s) from the DB (or its files
under data/<workstream>/) and returns JSON-serialisable data. The panel renders
dicts as key/value tables and lists of dicts as tables.

`candidate=True` marks sections that would show candidate or recovered text.
They are never called for bars whose purpose is not in data.CANDIDATE_OK
(victim_likely, uncertain AND unclassified bars all get nothing).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import data


@dataclass
class Section:
    key: str
    title: str
    source: str  # which workstream will fill it
    candidate: bool
    provider: Callable | None = None


def _not_yet(con, sha, page_no, idx):
    return None


def _purpose(con, sha, page_no, idx):
    return data.bar_purpose_info(con, sha, page_no, idx)


def _gap(con, sha, page_no, idx):
    return data.bar_gap_info(con, sha, page_no, idx)


def _candidates(con, sha, page_no, idx):
    # data.bar_candidates applies the purpose gate in SQL (non_victim_likely only)
    return data.bar_candidates(con, sha, page_no, idx)


def _overlay(con, sha, page_no, idx):
    from . import overlay
    return overlay.overlay_info(con, sha, page_no, idx, data.bar_candidates(con, sha, page_no, idx))


SECTIONS: list[Section] = [
    Section("purpose", "Purpose label and reasons", "Phase 2.5 purpose gate (bar_purpose.reasons)", False, _purpose),
    Section("gap", "Gap measurement vs candidate fit", "gap/ (bar_gap) and candidates/ (bar_candidates pens)",
            False, _gap),
    Section("comparison", "Release comparison", "compare/ (0.3)", True, _not_yet),
    Section("context", "Timeline and people around the document date", "context/ (0.5)", False,
            _not_yet),
    Section("candidates", "Candidates and evidence", "candidates/ (Phase 3), evidence/ (Phase 4)", True,
            _candidates),
    Section("overlay", "Candidate overlay", "candidates/renders.py (bar_render, the scorer's own render); else viewer (Pillow) approximation", True, _overlay),
]


def bar_sections(con, sha: str, page_no: int, idx: int, purpose: str) -> list[dict]:
    """Sections for an unrestricted bar. Restricted bars never reach this."""
    out = []
    for s in SECTIONS:
        item = {"key": s.key, "title": s.title, "source": s.source}
        if s.candidate and purpose not in data.CANDIDATE_OK:
            item["status"] = "withheld"
            item["note"] = (f"Withheld: purpose is '{purpose}'. Candidate sections need "
                            "non_victim_likely.")
        else:
            try:
                val = s.provider(con, sha, page_no, idx) if s.provider else None
            except Exception as ex:  # noqa: BLE001 - a broken plug-in must not break the panel
                val, item["error"] = None, f"{type(ex).__name__}: {str(ex)[:200]}"
            item["status"] = "ok" if val is not None else "not_available"
            item["data"] = val
        out.append(item)
    return out
