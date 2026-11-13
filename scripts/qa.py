"""QA of a translated video.

Checks (hard = exit 1):
  video  : resolution / fps / frame count / duration equal the source; H.264 High yuv420p bt709; AAC >= 192k 48 kHz;
           +faststart
  audio  : integrated loudness -14 +-0.5 LUFS, true peak <= -1 dBTP
  voice  : no overlapping clips; the last clip ends before the video ends
  text   : OCR every 0.25 s (target + source language readers). Lines matching `keep` (inventory: patterns, regions,
           words) are skipped. Then:
             scripts differ  -> any source-script word that isn't an allowed name/brand is a leftover; target-script
                                lines must resemble our own text (Cyrillic look-alike reads mapped first)
             same script     -> each line must match our text (events, captions, sources); lines with source-only
                                letters/words, or that langdetect calls the source language, are flagged
           plus readability: each event is OCR-detected in place while fully visible (skipped for unreadable scripts)
  sheet  : contact sheets of the output at 2 fps -> work/<lang>/qa/sheet_XX.jpg (the model looks at them)

Usage: python qa.py --job <job> --lang es --video output/<name>_ES.mp4 [--skip-ocr] [--reuse-ocr]
Writes work/<lang>/qa/qa.json; prints a summary; exit 5 when a hard check fails (OCR flags are for review).
"""
from __future__ import annotations

import argparse
import difflib
import html
import json
import re
import subprocess
import sys
import unicodedata
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "render_text"))
from common import (SCRIPTS, VISION_PY, contact_sheets, base_lang, char_script, ensure, ffprobe, heavy, job_paths,  # noqa: E402
                    load_json, run, save_json, script_of_lang, source_text, target_text, text_script,
                    variant_paths)

UNREADABLE = {"hebrew", "greek", "georgian", "armenian", "ethiopic", "other"}  # no EasyOCR recogniser
LOOKALIKE = str.maketrans({"a": "а", "b": "ь", "c": "с", "e": "е", "k": "к", "m": "т", "n": "п", "o": "о", "p": "р",
                           "u": "и", "w": "ш", "x": "х", "y": "у", "r": "г", "h": "н", "A": "А", "B": "В", "C": "С",
                           "E": "Е", "H": "Н", "K": "К", "M": "М", "O": "О", "P": "Р", "T": "Т", "X": "Х", "Y": "У",
                           "0": "о", "2": "г", "8": "в", "6": "б", "3": "з", "#": "н", "*": "к", "&": "в"})


def to_cyr(s: str) -> str:
    """EasyOCR reads italic Cyrillic with Latin look-alikes: map them inside words that already have Cyrillic."""
    return " ".join(w.translate(LOOKALIKE) if re.search(r"[А-Яа-яЁё]", w) else w for w in s.split())


def norm(s: str) -> str:
    s = html.unescape(s).lower().replace("ё", "е")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fold(w: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", w.lower()) if c.isalpha() and ord(c) < 0x250)


def best_match(line: str, corpus: list[str]) -> tuple[float, str]:
    n = norm(line)
    best, bs = "", 0.0
    for c in corpus:
        if not c:
            continue
        if n and n in c:
            return 1.0, c
        cw, k = c.split(), max(1, len(n.split()))
        for i in range(0, max(1, len(cw) - k + 1)):
            r = difflib.SequenceMatcher(None, n, " ".join(cw[i:i + k])).ratio()
            if r > bs:
                best, bs = c, r
    return bs, best


def coverage(inv: dict, lay: dict, tracks: dict, oc: dict, fps: float, W: int) -> dict:
    """Readability over time: for every event, the share of OCR samples (while fully visible) with a detection
    centred inside the event's text area (original ink box widened to the allowed width)."""
    from overlay import curve
    samples = {round(f["t"], 2): f["dets"] for f in oc["frames"]}
    out = {}
    for e in inv["events"]:
        tr, lt = tracks.get(e["id"]), lay["events"].get(e["id"])
        if not tr or not lt or lt.get("mode") == "sources":
            continue
        x0, y0, x1, y1 = lt["ink"]
        w = max(x1 - x0, lt.get("maxw") or 0)
        if lt.get("mode") == "cite":
            xa, xb, y0, y1 = W * 0.09, W * 0.91, y0 - 40, y1 + 40
        elif e["align"] == "center":
            xa, xb = (x0 + x1) / 2 - w / 2, (x0 + x1) / 2 + w / 2
        elif e["align"] == "left":
            xa, xb = x0, x0 + w
        else:
            xa, xb = x1 - w, x1
        vis = [f / fps for f, al, _, _ in curve(tr, fps) if al >= 0.9]
        ts = sorted({round(round(t * 4) / 4, 2) for t in vis} & set(samples))
        if not ts:
            continue
        hit = sum(1 for t in ts if any(xa - 20 <= (d["box"][0] + d["box"][2]) / 2 <= xb + 20 and
                                       y0 - 25 <= (d["box"][1] + d["box"][3]) / 2 <= y1 + 25 for d in samples[t]))
        out[e["id"]] = {"samples": len(ts), "hits": hit, "share": round(hit / len(ts), 2)}
    return out


def sheets(video: str, qd: Path, W: int, H: int) -> None:
    contact_sheets(video, qd, W, H)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--job", default=None)
    ap.add_argument("--lang", "--variant", dest="variant", default="en", help="target language tag (work/<lang>/)")
    ap.add_argument("--skip-ocr", action="store_true")
    ap.add_argument("--reuse-ocr", action="store_true", help="re-score qa/ocr_out.json instead of re-running OCR")
    ap.add_argument("--match", type=float, default=0.72)
    a = ap.parse_args()
    ensure(VISION_PY)
    job = job_paths(a.job)
    Wd = job["work"]
    vp = variant_paths(job, a.variant)
    tl = vp["base"]
    qd = vp["qa"]
    qd.mkdir(exist_ok=True)
    probe = load_json(Wd / "probe.json")
    W, H = probe["width"], probe["height"]
    rep, fails = {}, []

    # ---- container
    d = ffprobe(a.video)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    au = next(s for s in d["streams"] if s["codec_type"] == "audio")
    rep["video"] = {k: v.get(k) for k in ("codec_name", "profile", "pix_fmt", "width", "height", "r_frame_rate",
                                         "avg_frame_rate", "nb_frames", "color_space", "color_primaries", "color_transfer")}
    rep["audio"] = {k: au.get(k) for k in ("codec_name", "sample_rate", "channels", "bit_rate")}
    vdur = int(v["nb_frames"]) / Fraction(v["r_frame_rate"])
    sdur = probe["nb_frames"] / Fraction(probe["fps"])
    checks = {
        "resolution": (v["width"], v["height"]) == (W, H),
        "fps": v["r_frame_rate"] == probe["fps"] and v["avg_frame_rate"] == probe["fps"],
        "frames": int(v["nb_frames"]) == probe["nb_frames"],
        "duration": abs(float(vdur - sdur)) < 1e-6,
        "h264_high": v["codec_name"] == "h264" and v.get("profile") == "High" and v["pix_fmt"] == "yuv420p",
        "bt709": v.get("color_space") == "bt709" and v.get("color_primaries") == "bt709" and v.get("color_transfer") == "bt709",
        "aac_192k_48k": au["codec_name"] == "aac" and int(au["sample_rate"]) == 48000 and int(au.get("bit_rate") or 0) >= 180000,
        "faststart": open(a.video, "rb").read(64 * 1024).find(b"moov") >= 0,
    }
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", a.video, "-map", "0:a", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    s = r.stderr[r.stderr.rfind("Summary:"):]
    lufs = float(s.split("I:")[1].split("LUFS")[0]); tp = float(s.split("Peak:")[1].split("dBFS")[0])
    rep["loudness"] = {"lufs": lufs, "true_peak": tp}
    checks["lufs"] = abs(lufs + 14) <= 0.5
    checks["true_peak"] = tp <= -1.0
    man = load_json(vp["tts"] / "manifest.json")["clips"]
    ov = [(x["id"], y["id"]) for x, y in zip(man, man[1:]) if x["end"] > y["start"] + 1e-3]
    checks["voice_no_overlap"] = not ov
    checks["voice_ends_before_video"] = man[-1]["end"] < float(sdur) - 0.1
    rep["voice"] = {"overlaps": ov, "last_end": man[-1]["end"], "video_dur": float(sdur),
                    "over_slot": [c["id"] for c in man if c.get("over", 0) > 0.04]}
    rep["checks"] = checks
    fails += [k for k, ok in checks.items() if not ok]
    sheets(a.video, qd, W, H)

    # ---- OCR text check
    if not a.skip_ocr:
        inv = load_json(vp["inventory"])
        lay = load_json(vp["layout"])
        from overlay import text_of
        asr = load_json(Wd / "asr_src" / "words.json") if (Wd / "asr_src" / "words.json").exists() else {}
        stj = load_json(job["state"]) if job["state"].exists() else {}
        sl = base_lang(stj.get("source_lang") or asr.get("meta", {}).get("language") or "en")
        src_txt = " ".join(s["text"] for s in asr.get("segments", [])) + " " + \
            " ".join(text_of(source_text(e)) for e in inv["events"])
        s_script, t_script = text_script(src_txt), script_of_lang(tl)
        ocr_json = qd / "ocr_out.json"
        if not (a.reuse_ocr and ocr_json.exists()):
            with heavy("OCR QA"):
                run([VISION_PY, SCRIPTS / "ocr.py", "--video", a.video, "--out", ocr_json, "--fps", "4",
                     "--langs", ",".join(dict.fromkeys([vp["lang"], sl, "en"]))], check=True)
        oc = load_json(ocr_json)

        def tgt(e):
            t = target_text(e)
            return inv.get("sources_html", "") if t == "SOURCES_HTML" else t
        corpus = [norm(text_of(tgt(e))) for e in inv["events"]] + [norm(c["text"]) for c in lay["captions"]]
        corpus = [c for c in corpus if c]
        keep = inv.get("keep") or {}
        kpat = [re.compile(p, re.I) for p in keep.get("patterns", [])] + [re.compile(r"^[\d\s.,:+\-–·=%/]+$")]
        kreg = keep.get("regions", [])
        allowed = {fold(w) for w in keep.get("words", [])}
        # names/brands/transliterations in the source script that our own target text contains are fine
        for e in inv["events"]:
            allowed |= {fold(w) for w in re.findall(r"\w{2,}", text_of(tgt(e))) if char_script(w[0]) == s_script}
        allowed.discard("")
        tgt_words = set(" ".join(corpus).split())
        src_words = {w for w in norm(src_txt).split() if len(w) >= 3 and w not in tgt_words and fold(w) not in allowed}
        src_letters = {c for c in norm(src_txt) if c.isalpha()} - set(" ".join(corpus)) - {c for w in allowed for c in w}
        try:
            from langdetect import DetectorFactory, detect_langs
            DetectorFactory.seed = 0
        except Exception:
            detect_langs = None

        def ok_share(words):
            toks = [fold(w) for w in words]
            toks = [w for w in toks if w]
            return (sum(1 for w in toks if w in allowed or any(difflib.SequenceMatcher(None, w, x).ratio() >= 0.75
                                                               for x in allowed)) / len(toks)) if toks else 1.0
        flagged = []
        for fr in oc["frames"]:
            t = fr["t"]
            for det in fr["dets"]:
                txt = det["text"].strip()
                x0, y0, x1, y1 = det["box"]
                if any(p.search(norm(txt) or txt) for p in kpat):
                    continue
                if any(rg["t0"] <= t <= rg["t1"] and rg["box"][0] <= (x0 + x1) / 2 <= rg["box"][2]
                       and rg["box"][1] <= (y0 + y1) / 2 <= rg["box"][3] for rg in kreg):
                    continue
                letters = [c for c in txt if c.isalpha()]
                if len(letters) < 3:
                    continue
                hint = bool(src_letters & set(txt.lower())) or any(w in src_words for w in norm(txt).split())
                rec = {"t": t, "text": txt, "box": det["box"], "conf": det["conf"], "source_hint": hint}
                if s_script != t_script:
                    src_tok = [w for w in re.findall(r"\w{3,}", txt) if char_script(w[0]) == s_script
                               and not (t_script == "cyrillic" and re.search(r"[А-Яа-яЁё]", w))]
                    share = ok_share(src_tok) if src_tok else 1.0
                    tpart = " ".join(x for x in txt.split() if any(char_script(c) == t_script for c in x))
                    if t_script == "cyrillic":
                        tpart = to_cyr(tpart)
                        if max(best_match(txt, corpus)[0], best_match(to_cyr(txt), corpus)[0]) >= a.match:
                            continue
                    c_score = best_match(tpart, corpus)[0] if len(re.sub(r"\W", "", tpart)) >= 4 \
                        and t_script not in ("arabic", "devanagari", "bengali", "tamil", "thai") else 1.0
                    if share < 0.6 or c_score < 0.5:
                        flagged.append({**rec, "allowed_share": round(share, 2), "match": round(c_score, 2)})
                    continue
                toks = [fold(w) for w in re.findall(r"\w{2,}", txt)]
                if toks and all(w in allowed for w in toks if w):
                    continue  # only kept names / transliterations
                score, _ = best_match(txt, corpus)
                lang = None
                if detect_langs and len(txt) >= 12:
                    try:
                        lang = max(detect_langs(txt), key=lambda z: z.prob).lang
                    except Exception:
                        pass
                foreign = {sl} | ({"en"} if tl != "en" else set())
                if score < a.match or (hint and score < 0.9) or (lang in foreign and score < 0.9):
                    flagged.append({**rec, "match": round(score, 2), "lang": lang})
        rep["ocr"] = {"source_lang": sl, "source_script": s_script, "target_script": t_script,
                      "groups": oc.get("groups"), "skipped": oc.get("skipped"),
                      "detections": sum(len(f["dets"]) for f in oc["frames"])}
        rep["ocr_flags"] = flagged
        print(f"OCR: {rep['ocr']['detections']} detections, {len(flagged)} flagged "
              f"(source {sl}/{s_script} -> target {tl}/{t_script})")
        for fl in flagged[:250]:
            extra = " ".join(f"{k}={fl[k]}" for k in ("match", "allowed_share", "source_hint", "lang") if k in fl)
            print(f"  FLAG {fl['t']:6.2f} {fl['box']} {extra} | {fl['text']}")
        if t_script in UNREADABLE:
            rep["coverage"] = {}
            print(f"readability: skipped (no OCR for {t_script}); check the contact sheets")
        else:
            rep["coverage"] = coverage(inv, lay, load_json(Wd / "tracks.json"), oc, float(Fraction(probe["fps"])), W)
            low = {k: v for k, v in rep["coverage"].items() if v["share"] < 0.6}
            print(f"readability: {len(rep['coverage'])} events checked; found in place < 60% of visible samples: {low}")
    save_json(qd / "qa.json", rep)
    print(json.dumps({"checks": checks, "loudness": rep["loudness"], "voice": rep["voice"]}, indent=1))
    if fails:
        print("FAILED:", fails)
        raise SystemExit(5)  # 5 = hard checks failed (a crash exits 1)


if __name__ == "__main__":
    main()
