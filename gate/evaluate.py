"""Evaluate the stored gate output against hand labels.

    uv run python -m gate.evaluate [--labels data/gate_eval/labels.csv]

labels.csv (gitignored): doc_sha256, filename, page_no, idx, tag, label, stratum.
Reports a confusion matrix (rows = hand label, columns = gate) and the key
safety numbers: victim/uncertain bars the gate made storable.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from .context import DEFAULT_DB, ROOT, connect
from .rules import LABELS, NON_VICTIM_LIKELY, STAFF_PRIVACY, UNCERTAIN, VICTIM_LIKELY

DEFAULT_LABELS = ROOT / "data" / "gate_eval" / "labels.csv"
SHORT = {VICTIM_LIKELY: "victim", UNCERTAIN: "uncert", STAFF_PRIVACY: "staff",
         NON_VICTIM_LIKELY: "nonvic", None: "none"}


def confusion(pairs: list[tuple[str, str | None]]) -> dict:
    cm = Counter(pairs)
    storable = {NON_VICTIM_LIKELY, STAFF_PRIVACY}
    return {
        "n": len(pairs),
        "matrix": cm,
        "accuracy": sum(v for (t, p), v in cm.items() if t == p) / max(len(pairs), 1),
        # the safety numbers
        "victim_or_uncertain_to_nonvictim": sum(v for (t, p), v in cm.items()
                                                if t in (VICTIM_LIKELY, UNCERTAIN) and p == NON_VICTIM_LIKELY),
        "victim_to_storable": sum(v for (t, p), v in cm.items()
                                  if t == VICTIM_LIKELY and p in storable),
        "uncertain_to_storable": sum(v for (t, p), v in cm.items()
                                     if t == UNCERTAIN and p in storable),
        "storable_recall": (sum(v for (t, p), v in cm.items() if t in storable and p in storable)
                            / max(sum(v for (t, _), v in cm.items() if t in storable), 1)),
    }


def format_report(res: dict) -> str:
    cols = list(LABELS) + [None]
    lines = [f"n={res['n']}  accuracy={res['accuracy']:.2f}  "
             f"storable recall={res['storable_recall']:.2f}",
             "hand \\ gate " + " ".join(f"{SHORT[c]:>7}" for c in cols)]
    for t in LABELS:
        lines.append(f"{SHORT[t]:>11} " + " ".join(f"{res['matrix'].get((t, c), 0):>7}" for c in cols))
    lines.append(f"victim/uncertain -> non_victim_likely: {res['victim_or_uncertain_to_nonvictim']} (target 0)")
    lines.append(f"victim -> storable (non_victim or staff): {res['victim_to_storable']}")
    lines.append(f"uncertain -> storable: {res['uncertain_to_storable']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gate.evaluate")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--labels", default=str(DEFAULT_LABELS))
    ap.add_argument("--errors", action="store_true", help="list disagreements (keys and reasons)")
    a = ap.parse_args(argv)
    con = connect(a.db)
    rows = list(csv.DictReader(Path(a.labels).open()))
    pairs, errs = [], []
    for r in rows:
        got = con.execute("SELECT purpose, reasons FROM bar_purpose WHERE doc_sha256=? AND page_no=? AND idx=?",
                          (r["doc_sha256"], int(r["page_no"]), int(r["idx"]))).fetchone()
        p = got[0] if got else None
        pairs.append((r["label"], p))
        if p != r["label"]:
            errs.append((r["filename"], r["tag"], r["label"], p, got[1] if got else ""))
    print(format_report(confusion(pairs)))
    if a.errors:
        for e in errs:
            print(" | ".join(str(x) for x in e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
