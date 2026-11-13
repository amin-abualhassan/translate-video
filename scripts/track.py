"""Per-event motion + opacity tracks for on-screen text (source pre-pass, and refinement against a clean plate).

For every inventory event: decode its search region (gray) for [t0-1s, t1+1s]; peak frame = where its ink
energy peaks; template = peak patch; per frame: template match (dx, dy, score) inside the search window,
and alpha = projection of (frame - background) onto (template - background) over the text pixels.
Background = the patch's own dark floor (source pre-pass) or the clean plate (--clean, refinement).
Caption band events come from OCR caption tracks (band rect, time windows), no tracking.

Usage:
  python ${CLAUDE_SKILL_DIR}/scripts/track.py [--job <folder>] [--clean work/clean.mp4] [--only e27,e30]
Writes work/tracks.json (pre-pass) or work/tracks_clean.json (with --clean).
"""
from __future__ import annotations

import argparse
import subprocess
from fractions import Fraction

from common import hold_heavy, VISION_PY, ensure, job_paths, load_json, save_json, source_video


def decode_gray(path, W, H, f0, f1, fps):
    """Yield (frame_index, gray uint8 HxW) for frames f0..f1 inclusive."""
    import numpy as np
    t0 = f0 / fps
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(0.0, (f0 - 0.5) / fps):.6f}", "-i", str(path), "-frames:v", str(f1 - f0 + 1),
           "-fps_mode", "passthrough",
           "-vf", "scale=in_color_matrix=bt709:in_range=tv,format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H
    f = f0
    while f <= f1:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield f, np.frombuffer(b, np.uint8).reshape(H, W)
        f += 1
    p.stdout.close()
    p.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--clean", default=None, help="clean plate video for alpha refinement")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    ensure(VISION_PY)
    hold_heavy("track")
    import cv2
    import numpy as np

    job = job_paths(a.job)
    W_ = job["work"]
    inv = load_json(W_ / "inventory.json")
    probe = load_json(W_ / "probe.json")
    W, H = probe["width"], probe["height"]
    fps = float(Fraction(probe["fps"]))
    nfr = probe["nb_frames"]
    src = source_video(job)
    only = set(x for x in a.only.split(",") if x)
    pre = load_json(W_ / "tracks.json") if a.clean else None
    if pre:
        for k, v in pre.items():
            if k != "captions":
                v["_map"] = {f: (dx, dy, sc) for f, dx, dy, sc in zip(v["f"], v["dx"], v["dy"], v["score"])}
    out = {}
    evs = [e for e in inv["events"] if not only or e["id"] in only]
    # one sequential decode of the whole video; collect every event's search crop
    regions = {}
    for e in evs:
        sx, sy = (e.get("track") or {}).get("search", [14, 10])
        x0, y0, x1, y1 = e["box"]
        m = e.get("pad", 8) + 6
        R = [max(0, x0 - sx - m), max(0, y0 - sy - m), min(W, x1 + sx + m), min(H, y1 + sy + m)]
        f0 = max(0, int((e["t0"] - 1.0) * fps))
        f1 = min(nfr - 1, int((e["t1"] + 1.0) * fps))
        regions[e["id"]] = {"R": R, "f0": f0, "f1": f1, "src": {}, "cln": {}}
    lo = min(r["f0"] for r in regions.values())
    hi = max(r["f1"] for r in regions.values())
    def collect(path, key):
        for f, g in decode_gray(path, W, H, lo, hi, fps):
            for eid, r in regions.items():
                if r["f0"] <= f <= r["f1"]:
                    X0, Y0, X1, Y1 = r["R"]
                    r[key][f] = g[Y0:Y1, X0:X1].copy()
    collect(src, "src")
    if a.clean:
        collect(a.clean, "cln")

    for e in evs:
        r = regions[e["id"]]
        X0, Y0, X1, Y1 = r["R"]
        x0, y0, x1, y1 = e["box"]
        bx0, by0, bx1, by1 = x0 - X0, y0 - Y0, x1 - X0, y1 - Y0
        frames = sorted(r["src"])
        fa, fb = int(e["t0"] * fps), int(e["t1"] * fps)
        # peak: ink energy inside the static box (pre-pass), or reuse pre-pass peak/shift
        if pre and e["id"] in pre:
            fp = pre[e["id"]]["peak"]
        else:
            en = {f: float(np.clip(r["src"][f][by0:by1, bx0:bx1].astype(np.int16) - 45, 0, None).sum())
                  for f in frames if fa <= f <= fb}
            mx = max(en.values()) if en else 0
            fp = next((f for f in sorted(en) if en[f] >= 0.97 * mx), fa)
        T = r["src"][fp][by0:by1, bx0:bx1].astype(np.float32)
        if a.clean:
            Tb = r["cln"][fp][by0:by1, bx0:bx1].astype(np.float32)
        else:
            Tb = np.full_like(T, np.percentile(T, 8))
        D = T - Tb
        wmask = (np.abs(D) > 28).astype(np.float32)
        den = float((D * D * wmask).sum()) or 1.0
        ink = np.argwhere(D > 35)
        ink_box = None
        if len(ink):
            (iy0, ix0), (iy1, ix1) = ink.min(0), ink.max(0)
            ink_box = [int(ix0 + x0), int(iy0 + y0), int(ix1 + x0 + 1), int(iy1 + y0 + 1)]
        tr = {"peak": fp, "ink_box": ink_box, "f": [], "dx": [], "dy": [], "score": [], "alpha": []}
        for f in frames:
            P = r["src"][f].astype(np.float32)
            if pre and e["id"] in pre and f in pre[e["id"]]["_map"]:
                dx, dy, sc = pre[e["id"]]["_map"][f]
            else:
                res = cv2.matchTemplate(P, T, cv2.TM_CCOEFF_NORMED)
                _, sc, _, loc = cv2.minMaxLoc(res)
                dx, dy = loc[0] - bx0, loc[1] - by0
            px0, py0 = bx0 + dx, by0 + dy
            Pf = P[py0:py0 + T.shape[0], px0:px0 + T.shape[1]]
            if a.clean:
                Bf = r["cln"][f].astype(np.float32)[py0:py0 + T.shape[0], px0:px0 + T.shape[1]]
            else:
                Bf = np.full_like(Pf, np.percentile(Pf, 8))
            al = float(((Pf - Bf) * D * wmask).sum() / den)
            tr["f"].append(f); tr["dx"].append(int(dx)); tr["dy"].append(int(dy))
            tr["score"].append(round(float(sc), 3)); tr["alpha"].append(round(al, 3))
        out[e["id"]] = tr
        al = np.array(tr["alpha"])
        on = [tr["f"][i] for i in range(len(al)) if al[i] > 0.05]
        mv = sorted(set((tr["dx"][i], tr["dy"][i]) for i in range(len(al)) if al[i] > 0.3))
        print(f"{e['id']}: peak {fp} ({fp / fps:.2f}s) visible {on[0] / fps if on else -1:.2f}-{on[-1] / fps if on else -1:.2f}s "
              f"ink {ink_box} shifts {mv[:6]}{'...' if len(mv) > 6 else ''}")

    # caption band from OCR caption tracks
    oc = load_json(W_ / "ocr_tracks.json")
    caps = [t for t in oc if t["kind"] == "caption"]
    out["captions"] = {"windows": [[round(t["t_first"] - 0.27, 3), round(t["t_last"] + 0.3, 3),
                                    [t["box"][0], t["box"][1], t["box"][2], t["box"][3]]] for t in caps]}
    if pre:
        for k, v in out.items():
            if k != "captions":
                v.pop("_map", None)
    save_json(W_ / ("tracks_clean.json" if a.clean else "tracks.json"), out)


if __name__ == "__main__":
    main()
