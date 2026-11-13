"""Find hallucinated fragments in the clean plate: bright pixels inside removed-text areas.

For every inventory event, over the frames where its mask was active, count clean-plate pixels inside the event
rect (+pad) that are clearly brighter than that rect's own dark floor (luma > floor + --delta). The background
behind text is dark and smooth, so specks there are LaMa copies of nearby dots, arrows or letters. Graphics that
legitimately pass through a rect (glows, icons) also count, so look at the worst frames before acting.

Usage: python ${CLAUDE_SKILL_DIR}/scripts/clean_check.py [--job <folder>] [--delta 28] [--top 12]
Writes work/qa/clean_check.json {event: {max_px, frame, t}} and prints the worst events.
"""
from __future__ import annotations

import argparse
import subprocess
from fractions import Fraction

from common import VISION_PY, ensure, job_paths, load_json, save_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--delta", type=float, default=28)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--flicker", type=float, default=3.0, help="flag events whose removed area flickers this much")
    a = ap.parse_args()
    ensure(VISION_PY)
    import numpy as np
    from inpaint import build_masker  # same masks as the inpaint run

    job = job_paths(a.job)
    W_ = job["work"]
    probe = load_json(W_ / "probe.json")
    W, H = probe["width"], probe["height"]
    fps = float(Fraction(probe["fps"]))
    inv = load_json(W_ / "inventory.json")
    tracks = load_json(W_ / "tracks.json")
    mask_for = build_masker(inv, tracks, W, H, fps, 0.04)
    ev = {e["id"]: e for e in inv["events"]}
    worst, flick, prev, prev_ids = {}, {}, None, set()
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(W_ / "clean.mp4"), "-vf", "format=gray", "-f", "rawvideo", "-"],
                         stdout=subprocess.PIPE)
    n = W * H
    f = 0
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        g = np.frombuffer(b, np.uint8).reshape(H, W)
        _, ids = mask_for(f)
        if prev is not None:  # temporal instability inside removed areas vs the whole frame (LaMa flicker)
            d_all = float(np.abs(g.astype(np.int16) - prev).mean()) + 0.5
            for i in set(ids) & prev_ids:
                if i == "captions":
                    continue
                x0, y0, x1, y1 = ev[i]["box"]
                sl = (slice(max(0, y0), y1), slice(max(0, x0), x1))
                d_in = float(np.abs(g[sl].astype(np.int16) - prev[sl]).mean())
                fl = flick.setdefault(i, [0.0, 0])
                fl[0] += d_in / d_all
                fl[1] += 1
        prev, prev_ids = g.astype(np.int16), set(ids)
        for i in ids:
            if i == "captions":
                continue
            x0, y0, x1, y1 = ev[i]["box"]
            pad = ev[i].get("pad", 8)
            r = g[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad].astype(np.int16)
            floor = np.percentile(r, 20)
            cnt = int((r > floor + a.delta).sum())
            if cnt > worst.get(i, {}).get("max_px", -1):
                worst[i] = {"max_px": cnt, "frame": f, "t": round(f / fps, 2)}
        f += 1
    p.wait()
    for i, (tot, n_) in flick.items():
        worst.setdefault(i, {})["flicker"] = round(tot / max(1, n_), 2)
    save_json(W_ / "qa" / "clean_check.json", worst)
    bad = sorted((i for i, w in worst.items() if w.get("flicker", 0) > a.flicker), key=lambda i: -worst[i]["flicker"])
    if bad:
        print(f"FLICKER (removed area changes > {a.flicker}x the frame average): {bad} -> re-mask, fill: flat, or "
              "a cover box (inventory `cover`)")
    for i, w in sorted(worst.items(), key=lambda kv: -kv[1].get("max_px", 0))[:a.top]:
        print(f"{i}: {w.get('max_px')} bright px at {w.get('t')}s (frame {w.get('frame')}), flicker {w.get('flicker')}")


if __name__ == "__main__":
    main()
