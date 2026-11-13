"""Group per-frame OCR detections into tracks (same text, same place, contiguous in time).

Usage:
  python ${CLAUDE_SKILL_DIR}/scripts/ocr_tracks.py --ocr work/ocr_src.json --out work/ocr_tracks.json
      [--ignore "Brand,Logo"] [--band 1330:1440]   # band = caption y-range (centre) -> kind "caption"
Prints a compact listing: id kind t_first-t_last n box text. Stdlib only.
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

from common import load_json, save_json


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def sim(a, b):
    return difflib.SequenceMatcher(None, a.lower(), b.lower()).ratio()


def build(ocr: dict, ignore: list[str], band: tuple[int, int] | None, gap: float) -> list[dict]:
    tracks, open_ = [], []
    for fr in ocr["frames"]:
        t = fr["t"]
        used = set()
        for d in fr["dets"]:
            if any(sim(d["text"], ig) > 0.75 for ig in ignore):
                continue
            best, bs = None, 0.0
            for tr in open_:
                if id(tr) in used or t - tr["t_last"] > gap:
                    continue
                last = tr["samples"][-1]
                s = iou(last["box"], d["box"]) * 0.6 + sim(last["text"], d["text"]) * 0.4
                if iou(last["box"], d["box"]) > 0.35 and sim(last["text"], d["text"]) > 0.5 and s > bs:
                    best, bs = tr, s
            if best is None:
                cy = (d["box"][1] + d["box"][3]) / 2
                kind = "caption" if band and band[0] <= cy <= band[1] else "text"
                best = {"id": len(tracks), "kind": kind, "t_first": t, "t_last": t, "samples": []}
                tracks.append(best)
                open_.append(best)
            best["samples"].append({"t": t, "box": d["box"], "text": d["text"], "conf": d["conf"]})
            best["t_last"] = t
            used.add(id(best))
        open_ = [tr for tr in open_ if t - tr["t_last"] <= gap]
    for tr in tracks:
        s = tr["samples"]
        tr["box"] = [min(x["box"][0] for x in s), min(x["box"][1] for x in s), max(x["box"][2] for x in s), max(x["box"][3] for x in s)]
        cnt = {}
        for x in s:
            cnt[x["text"]] = cnt.get(x["text"], 0) + x["conf"]
        tr["text"] = max(cnt, key=cnt.get)
        tr["conf"] = round(max(x["conf"] for x in s), 2)
        tr["n"] = len(s)
    return tracks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ocr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ignore", default="")
    ap.add_argument("--band", default="")
    ap.add_argument("--gap", type=float, default=0.55, help="max seconds between samples of one track")
    ap.add_argument("--min-n", type=int, default=1)
    a = ap.parse_args()
    band = tuple(int(x) for x in a.band.split(":")) if a.band else None
    tracks = build(load_json(a.ocr), [x for x in a.ignore.split(",") if x], band, a.gap)
    tracks = [t for t in tracks if t["n"] >= a.min_n]
    save_json(a.out, tracks)
    for t in sorted(tracks, key=lambda t: (t["t_first"], t["box"][1])):
        print(f"{t['id']:4d} {t['kind'][:3]} {t['t_first']:6.2f}-{t['t_last']:6.2f} n={t['n']:3d} c={t['conf']:.2f} "
              f"{t['box']} {t['text']}")


if __name__ == "__main__":
    main()
