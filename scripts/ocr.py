"""OCR a video at N fps with EasyOCR (GPU) and write every detection.

Used twice: inventory of the source's on-screen text (text_inventory.py) and the leftover check of the output (qa.py).
--langs takes ISO codes (de, ru, zh, zh-TW, ar, ...); they are mapped to EasyOCR codes and split into compatible
reader groups (one script family + English each); every group reads every frame and detections are merged.
Scripts EasyOCR can't read (Hebrew, Greek, Georgian, Armenian) are skipped with a note.

Usage:
  python ${CLAUDE_SKILL_DIR}/scripts/ocr.py --video <file> --out <json> [--fps 4] [--langs de,en] [--start 0 --end 0]
Writes {video, fps, langs, frames:[{t, frame, dets:[{box:[x0,y0,x1,y1], quad, text, conf}]}]}
Frame index = round(t * video_fps). Runs in the montage venv.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from fractions import Fraction
from pathlib import Path

from common import VISION_PY, ensure, ffprobe, save_json


EASY = {"zh": "ch_sim", "zh-cn": "ch_sim", "zh-tw": "ch_tra", "yue": "ch_tra", "sr": "rs_cyrillic", "no": "no",
        "nb": "no", "fil": "tl"}
LATIN = {'af', 'az', 'bs', 'cs', 'cy', 'da', 'de', 'en', 'es', 'et', 'fr', 'ga', 'hr', 'hu', 'id', 'is', 'it', 'ku',
         'la', 'lt', 'lv', 'mi', 'ms', 'mt', 'nl', 'no', 'oc', 'pi', 'pl', 'pt', 'ro', 'rs_latin', 'sk', 'sl', 'sq',
         'sv', 'sw', 'tl', 'tr', 'uz', 'vi'}
GROUPS = [{'ar', 'fa', 'ug', 'ur'}, {'bn', 'as'}, {'ru', 'rs_cyrillic', 'be', 'bg', 'uk', 'mn'}, {'hi', 'mr', 'ne'},
          {'th'}, {'ch_sim'}, {'ch_tra'}, {'ja'}, {'ko'}, {'ta'}, {'te'}, {'kn'}]


def reader_groups(codes: list[str]) -> tuple[list[list[str]], list[str]]:
    """ISO codes -> EasyOCR reader language lists (Latin together; each other script family + 'en')."""
    easy = []
    for c in codes:
        c = c.strip().lower()
        if not c:
            continue
        e = EASY.get(c) or EASY.get(c.split("-")[0]) or c.split("-")[0]
        easy.append(e)
    lat = sorted({e for e in easy if e in LATIN} | {"en"})
    out, skipped = [lat], []
    for g in GROUPS:
        sel = sorted({e for e in easy if e in g})
        if sel:
            out.append(sel + ["en"])
    known = set(LATIN).union(*GROUPS)
    skipped = sorted({e for e in easy if e not in known})
    if len(out) > 1 and lat == ["en"]:
        out = out[1:]  # every other group already reads English
    return out, skipped


def merge(dets: list[dict]) -> list[dict]:
    """Detections of several readers on one frame: overlapping boxes (IoU > 0.5) keep the more confident read."""
    out = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        b = d["box"]
        if any(_iou(b, o["box"]) > 0.5 for o in out):
            continue
        out.append(d)
    return out


def _iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--langs", default="en", help="ISO codes, comma list")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--min-conf", type=float, default=0.05)
    a = ap.parse_args()
    ensure(VISION_PY)
    import numpy as np
    import easyocr

    pr = ffprobe(a.video)
    v = next(s for s in pr["streams"] if s["codec_type"] == "video")
    W, H = v["width"], v["height"]
    vfps = Fraction(v["r_frame_rate"])
    groups, skipped = reader_groups(a.langs.split(","))
    if skipped:
        print(f"note: EasyOCR has no recogniser for {skipped}; those scripts are not read")
    readers = [easyocr.Reader(g, gpu=True, verbose=False) for g in groups]
    print(f"OCR reader groups: {groups}")
    vf = f"fps={a.fps}"
    cmd = ["ffmpeg", "-v", "error", "-ss", str(a.start)] + (["-to", str(a.end)] if a.end else []) + \
          ["-i", a.video, "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    frames, k, t0 = [], 0, time.time()
    n = W * H * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        img = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        t = a.start + k / a.fps
        dets = []
        for reader in readers:
            res = reader.readtext(img, paragraph=False, text_threshold=0.6, low_text=0.35, width_ths=0.5,
                                  mag_ratio=1.0)
            for quad, text, conf in res:
                if conf < a.min_conf or not text.strip():
                    continue
                xs = [q[0] for q in quad]; ys = [q[1] for q in quad]
                dets.append({"box": [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))], "text": text,
                             "conf": round(float(conf), 3)})
        if len(readers) > 1:
            dets = merge(dets)
        frames.append({"t": round(t, 3), "frame": int(round(t * vfps)), "dets": dets})
        k += 1
        if k % 50 == 0:
            print(f"{k} frames, {time.time() - t0:.0f}s", flush=True)
    p.wait()
    save_json(a.out, {"video": str(a.video), "fps": a.fps, "langs": a.langs, "groups": groups, "skipped": skipped, "W": W, "H": H,
                      "video_fps": f"{vfps.numerator}/{vfps.denominator}", "frames": frames})
    print(f"wrote {a.out}: {len(frames)} frames, {sum(len(f['dets']) for f in frames)} detections")


if __name__ == "__main__":
    main()
