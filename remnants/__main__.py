"""CLI.

    uv run python -m remnants                # corpus run: bar_remnants + remnant_survey + data/remnants/survey.json
    uv run python -m remnants synth [-n N]   # synthetic validation + data/remnants/debug/*.png
"""
from __future__ import annotations

import argparse
import json

from .corpus import DEFAULT_DB, OUT_DIR, run


def _print_survey(s: dict) -> None:
    a = s["all_bars"]
    print("AA model:", json.dumps(s["aa_model"]))
    print("counts:", json.dumps(a["counts"]))
    print("share of analysable bars with glyph remnants:", json.dumps(a["share_ok_with_remnant"]))
    print("by bar_h / line_h:")
    for k, v in a["by_bar_h_over_line_h"].items():
        n = max(v.get("bars", 0), 1)
        print(f"  {k:>10}: n={v.get('bars', 0):4d} any={v.get('any', 0) / n:.1%} "
              + " ".join(f"{e}={v.get(e, 0) / n:.1%}" for e in ("top", "bottom", "left", "right"))
              + f" >=15px={v.get('ge15px', 0) / n:.1%} informative={v.get('informative', 0) / n:.1%}")
    print("kinds:", json.dumps(a["kinds"]))
    print("glyph px per bar:", json.dumps(a["glyph_px_per_bar_hist"]))
    print("coverage vs line:", json.dumps(a["coverage_vs_line"]))
    print("cleared bars:", json.dumps(s["cleared_bars"]["counts"]),
          json.dumps(s["cleared_bars"]["share_ok_with_remnant"]))
    r = s["ingest_rejected_candidates"]
    print("bar-like shapes ingest rejected:", json.dumps(r["counts"]),
          json.dumps(r["share_ok_with_remnant"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m remnants")
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--out", default=str(OUT_DIR))
    sp = sub.add_parser("synth", help="synthetic validation")
    sp.add_argument("-n", type=int, default=600)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--debug", type=int, default=12, help="number of debug PNGs")
    a = ap.parse_args(argv)
    if a.cmd == "synth":
        from .synth import validate
        r = validate(n=a.n, seed=a.seed, n_debug=a.debug, out_dir=a.out)
        print(json.dumps(r, indent=1))
        return 0
    _print_survey(run(a.db, a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
