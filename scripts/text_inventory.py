"""Text inventory, automatic part: OCR every on-screen text in the source, track it, find the karaoke caption band,
write contact sheets and a draft inventory for the model to confirm.

Steps (all cached; --force redoes them):
  1. contact sheets of the source at 2 fps with timestamps          -> work/contact/sheet_XX.jpg
  2. EasyOCR at --fps (source language + English, script groups)    -> work/ocr_src.json
  3. tracks: same text + same place + contiguous in time            -> work/ocr_tracks.json, work/ocr_tracks.txt
  4. caption band: the horizontal band where many short tracks carry words of the transcript in speech order
     (karaoke / burnt-in captions)                                  -> work/ocr_tracks.json "caption_band"
  5. draft events (one per non-caption track: t0/t1, frames, box, colour, size, motion, align guess)
                                                                    -> work/inventory_draft.json
The model then writes work/inventory.json from the draft + contact sheets (reference/pipeline.md#inventory).

Usage: python text_inventory.py --job <job> [--langs de,en] [--fps 4] [--band y0:y1] [--force]
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SCRIPTS, VISION_PY, heavy, job_paths, load_json, run, save_json,  # noqa: E402
                    source_video)
from common import contact_sheets as _sheets  # noqa: E402
from ocr_tracks import build  # noqa: E402


def contact_sheets(video: Path, out_dir: Path, W: int, H: int, fps: float = 2.0) -> None:
    if any(Path(out_dir).glob("sheet_*.jpg")):
        return
    _sheets(video, out_dir, W, H, fps)


def words_of(s: str) -> list[str]:
    return [w for w in re.findall(r"\w+", s.lower()) if len(w) >= 2]


def caption_band(tracks: list[dict], transcript_words: list[str], H: int) -> tuple[int, int] | None:
    """Rows (8 % of the height) where >= 8 short tracks whose words occur in the transcript live."""
    vocab = set(transcript_words)
    rows: dict[int, list[dict]] = {}
    for t in tracks:
        cy = (t["box"][1] + t["box"][3]) / 2
        ws = words_of(t["text"])
        if not ws or t["t_last"] - t["t_first"] > 4.0:
            continue
        hit = sum(1 for w in ws if w in vocab or difflib.get_close_matches(w, vocab, 1, 0.8)) / len(ws)
        if hit >= 0.6:
            rows.setdefault(int(cy // (H * 0.04)), []).append(t)
    if not rows:
        return None
    best = max(rows, key=lambda k: len(rows[k]) + len(rows.get(k - 1, [])) + len(rows.get(k + 1, [])))
    sel = rows.get(best - 1, []) + rows[best] + rows.get(best + 1, [])
    if len(sel) < 8:
        return None
    cys = sorted((t["box"][1] + t["box"][3]) / 2 for t in sel)
    lo, hi = cys[int(len(cys) * 0.05)], cys[int(len(cys) * 0.95) - 1 if len(cys) > 1 else 0]
    return int(lo - H * 0.01), int(hi + H * 0.01)


def style_hints(video: Path, tr: dict, W: int, H: int) -> dict:
    """Colour (median of the brightest third of the box at the middle sample), size (box height), motion."""
    import numpy as np
    mid = tr["samples"][len(tr["samples"]) // 2]
    x0, y0, x1, y1 = [int(v) for v in mid["box"]]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    r = run(["ffmpeg", "-v", "error", "-ss", f"{mid['t']:.3f}", "-i", video, "-frames:v", "1", "-vf",
             f"crop={max(2, x1 - x0)}:{max(2, y1 - y0)}:{x0}:{y0}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            capture_output=True)
    hint = {}
    if r.returncode == 0 and r.stdout:
        a = np.frombuffer(r.stdout, np.uint8).reshape(-1, 3).astype(float)
        lum = a @ [0.2126, 0.7152, 0.0722]
        top = a[lum >= np.quantile(lum, 0.67)]
        c = np.median(top, 0).astype(int)
        hint["color"] = "#%02X%02X%02X" % tuple(c)
        hint["dark_text"] = bool(np.median(lum) > 160)
    cx = [(s["box"][0] + s["box"][2]) / 2 for s in tr["samples"]]
    cy = [(s["box"][1] + s["box"][3]) / 2 for s in tr["samples"]]
    span = max(max(cx) - min(cx), max(cy) - min(cy))
    hint["motion"] = "moves" if span > 12 else "static"
    hint["box_h"] = tr["box"][3] - tr["box"][1]
    return hint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--langs", default=None, help="OCR languages (default: transcript language + en)")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--band", default="", help="caption band y0:y1 (default: auto)")
    ap.add_argument("--ignore", default="", help="comma list of texts to drop (e.g. a logo)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    job = job_paths(a.job)
    Wd = job["work"]
    probe = load_json(Wd / "probe.json")
    W, H = probe["width"], probe["height"]
    vfps = Fraction(probe["fps"])
    src = source_video(job)
    contact_sheets(src, Wd / "contact", W, H)
    asr = load_json(Wd / "asr_src" / "words.json") if (Wd / "asr_src" / "words.json").exists() else None
    lang = (asr or {}).get("meta", {}).get("language") or "en"
    langs = a.langs or ",".join(dict.fromkeys([lang, "en"]))
    ocr_json = Wd / "ocr_src.json"
    if a.force or not ocr_json.exists():
        with heavy("OCR source"):
            r = run([VISION_PY, SCRIPTS / "ocr.py", "--video", src, "--out", ocr_json, "--fps", a.fps, "--langs", langs])
        if r.returncode != 0:
            raise SystemExit("OCR failed")
    oc = load_json(ocr_json)
    tracks = build(oc, [x for x in a.ignore.split(",") if x], None, 0.55)
    tw = [w for wd in (asr or {}).get("words", []) for w in words_of(wd.get("word", wd.get("w", "")))]
    band = tuple(int(x) for x in a.band.split(":")) if a.band else caption_band(tracks, tw, H)
    for t in tracks:
        cy = (t["box"][1] + t["box"][3]) / 2
        t["kind"] = "caption" if band and band[0] <= cy <= band[1] else "text"
        t["f_first"], t["f_last"] = int(round(t["t_first"] * vfps)), int(round(t["t_last"] * vfps))
    save_json(Wd / "ocr_tracks.json", tracks)
    meta = {"caption_band": list(band) if band else None, "langs": langs, "W": W, "H": H}
    save_json(Wd / "ocr_meta.json", meta)
    lines = [f"# caption band: {band}  (y0:y1 of karaoke/burnt-in captions; None = none found)"]
    for t in sorted(tracks, key=lambda t: (t["t_first"], t["box"][1])):
        lines.append(f"{t['id']:4d} {t['kind'][:3]} {t['t_first']:6.2f}-{t['t_last']:6.2f} n={t['n']:3d} "
                     f"c={t['conf']:.2f} {t['box']} {t['text']}")
    (Wd / "ocr_tracks.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    events = []
    for t in sorted((t for t in tracks if t["kind"] == "text" and t["n"] >= 2), key=lambda t: (t["t_first"], t["box"][1])):
        cx = (t["box"][0] + t["box"][2]) / 2
        hint = style_hints(src, t, W, H)
        events.append({"id": f"e{len(events) + 1:02d}", "track": t["id"], "t0": t["t_first"], "t1": t["t_last"],
                       "frames": [t["f_first"], t["f_last"]], "box": t["box"], "pad": 12, "font": "sans",
                       "align": "center" if abs(cx - W / 2) < W * 0.05 else ("left" if cx < W / 2 else "right"),
                       "src": t["text"], "conf": t["conf"], **hint})
    caps = [t for t in tracks if t["kind"] == "caption"]
    draft = {"_doc": "DRAFT from OCR: merge lines into events, fix texts from the contact sheets, set font roles, "
                     "colours, keep/skip, then save as work/inventory.json (reference/pipeline.md#inventory)",
             "caption": {"band": list(band) if band else None, "tracks": len(caps),
                         "windows": [[round(t["t_first"] - 0.27, 3), round(t["t_last"] + 0.3, 3), t["box"]] for t in caps]},
             "events": events}
    save_json(Wd / "inventory_draft.json", draft)
    print(f"OCR: {sum(len(f['dets']) for f in oc['frames'])} detections, {len(tracks)} tracks "
          f"({len(caps)} caption, {len(events)} draft events); caption band {band}")
    print(f"look at: {Wd / 'contact'} ; read: {Wd / 'ocr_tracks.txt'} ; draft: {Wd / 'inventory_draft.json'}")


if __name__ == "__main__":
    main()
