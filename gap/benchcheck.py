"""Quick gap accuracy on the bench dev split, per bar, with truth columns for padding analysis.

    uv run python -m gap.benchcheck [--docs N]    # -> data/gap/bench_dev_bars.parquet

Uses only the dev split (never held-out docs). Truth is read only for scoring and for learning the
bar <-> hidden-text relation (padding, covered spaces), never inside gap.measure.estimate.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from bench.run import DEFAULT_DIR, load, match_detections
from gap.measure import estimate


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=0)
    a = ap.parse_args(argv)
    truth, _dic, bars = load(DEFAULT_DIR)
    truth = truth[~truth.held_out].reset_index(drop=True)
    if a.docs:
        keep = sorted(truth.doc.unique())[:a.docs]
        truth = truth[truth.doc.isin(keep)].reset_index(drop=True)
    det, _ = match_detections(truth, bars)
    from ingest.pdf import load_pdf
    rows, cache, t0 = [], {}, time.time()
    for i, (t, d) in enumerate(zip(truth.to_dict("records"), det)):
        if d is None:
            continue
        key = (t["doc"], t["page"])
        if key not in cache:
            cache.clear()
            for p in load_pdf(str(DEFAULT_DIR / "pdfs" / f"{t['doc']}.pdf")):
                cache[(t["doc"], p.page_no)] = p
        g = estimate(cache[key], d)
        if g is None:
            continue
        closed = bool(t["gap_closed_right"] and t["gap_left_is_text"])
        rows.append({"doc": t["doc"], "bar_id": t["bar_id"], "kind": t["kind"], "position": t["position"],
                     "field": t["field"], "closed": closed, "status": g["status"],
                     "bar_h": t["bar_h"], "bar_spaces": t["bar_spaces"], "bar_pad_l": t["bar_pad_l"],
                     "bar_pad_r": t["bar_pad_r"], "bar_snap": t["bar_snap"],
                     "gap_px": t["gap_px"], "width_px": g["width_px"], "sigma_px": g["sigma_px"],
                     "left_px": g["left_px"], "right_px": g["right_px"],
                     "true_left": t["gap_left_px"], "true_right": t["gap_right_px"],
                     "hidden_left": t["hidden_left_px"], "hidden_right": t["hidden_right_px"],
                     "bar_x0": t["x0"], "bar_x1": t["x1"], "bar_y0": t["y0"], "bar_y1": t["y1"],
                     "baseline": t["baseline"], "likely_spaces": g["likely_spaces"],
                     "err": g["width_px"] - t["gap_px"]})
        if len(rows) % 100 == 0:
            print(f"  {len(rows)} bars {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    out = Path("data/gap")
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "bench_dev_bars.parquet", index=False)
    e = df.err.abs()
    res = {"n": len(df)}
    for name, sub in (("all", df), ("closed", df[df.closed]), ("open", df[~df.closed])):
        ee = sub.err.abs()
        res[name] = {"n": len(sub), **{f"le_{t}": round(float((ee <= t).mean()), 4) for t in (0.25, 0.5, 1.0)},
                     "median_abs": round(float(ee.median()), 4) if len(sub) else None}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
