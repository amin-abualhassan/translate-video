"""Validate a translation before any credits are spent: work/<lang>/script.json + work/<lang>/inventory.json.

Checks:
  schema   every segment of work/segments.json has a non-empty `tx` (same ids, same order, same starts); accent
           markers {x} only at a token start; every inventory event (not skip/keep) has a `tx`
  timing   estimated spoken length of each line (characters per second of the target language, or --cps) vs its
           slot (next segment start - start - 0.06 s): > 1.12x = rephrase (atempo can't fix it), 1.0-1.12x = tight
  boxes    builds the overlay without rendering (render_text/overlay.py --only-build): font coverage + swaps,
           texts that would need > 10 % shrink
  credits  characters x model multiplier (+ the model shoot-out on two lines)

Usage: python check_script.py --job <job> --lang es [--model eleven_v4] [--cps 15] [--no-boxes]
Writes work/<lang>/check.json. Exit 1 on schema errors.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (SCRIPTS, VISION_PY, base_lang, job_paths, load_json, run, save_json, target_text,  # noqa: E402
                    variant_paths)

GAP = 0.06
# measured / typical TTS speaking rates in characters per second (letters + spaces) for natural narration
CPS = {"en": 15.5, "de": 15.0, "fr": 15.5, "es": 16.0, "it": 15.5, "pt": 15.5, "nl": 15.0, "pl": 14.5, "ru": 14.0,
       "uk": 14.0, "tr": 14.5, "ar": 13.0, "he": 13.5, "fa": 13.0, "ur": 13.0, "hi": 13.5, "el": 14.5, "ja": 7.5,
       "zh": 5.5, "ko": 7.5, "th": 11.0, "vi": 14.0, "id": 15.0}
# credits per character by model (GET /v1/models model_rates.character_cost_multiplier; 1.0 when unknown)
COST = {"eleven_turbo_v2_5": 0.5, "eleven_flash_v2_5": 0.5, "eleven_turbo_v2": 0.5, "eleven_flash_v2": 0.5,
        "eleven_v4_turbo": 0.5, "eleven_v3_conversational": 0.5}
MARK = re.compile(r"\{[a-z]\}")


def spoken(seg: dict) -> str:
    return MARK.sub("", seg.get("tts") or target_text(seg)).replace(" ", "").strip()


def estimate(job: dict, lang: str, model: str | None, shootout_models: int = 4) -> dict:
    """Credit estimate for a language: from its script when written, else from the source transcript."""
    vp = variant_paths(job, lang, create=False)
    mult = COST.get(model or "", 1.0)
    if vp["script"].exists():
        segs = load_json(vp["script"])["segments"]
        chars = sum(len(spoken(s)) for s in segs)
        basis = "script"
    else:
        W = job["work"]
        src = load_json(W / "segments.json")["segments"] if (W / "segments.json").exists() else \
            (load_json(W / "asr_src" / "words.json")["segments"] if (W / "asr_src" / "words.json").exists() else [])
        chars = int(sum(len((s.get("src") or s.get("text") or "")) for s in src) * 1.15)  # +15 % expansion
        segs = src
        basis = "source transcript x 1.15" if src else "unknown (no transcript yet)"
    first2 = sum(len(spoken(s)) if "tx" in s else len(s.get("src") or s.get("text") or "") for s in segs[:2])
    test = first2 * shootout_models if model in (None, "auto") else 0
    return {"chars": chars, "multiplier": mult, "credits": round(chars * mult), "shootout": test,
            "total": round(chars * mult + test), "basis": basis}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--cps", type=float, default=None, help="speaking rate (chars/s) override")
    ap.add_argument("--no-boxes", action="store_true")
    a = ap.parse_args()
    job = job_paths(a.job)
    W = job["work"]
    vp = variant_paths(job, a.lang)
    errs, rep = [], {"lang": vp["lang"]}
    sc = load_json(vp["script"])
    segs = sc["segments"]
    shared = load_json(W / "segments.json")["segments"] if (W / "segments.json").exists() else segs
    if [s["id"] for s in segs] != [s["id"] for s in shared]:
        errs.append("segment ids/order differ from work/segments.json")
    for s, o in zip(segs, shared):
        if abs(float(s["start"]) - float(o["start"])) > 1e-6:
            errs.append(f"{s['id']}: start {s['start']} != {o['start']}")
        if not target_text(s).strip():
            errs.append(f"{s['id']}: empty tx")
        if re.search(r"\w\{[a-z]\}", target_text(s)):
            errs.append(f"{s['id']}: accent marker inside a word (put {{x}} at the token start)")
    probe = load_json(W / "probe.json")
    cps = a.cps or CPS.get(base_lang(vp["lang"]), 14.5)
    timing = []
    for i, s in enumerate(segs):
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else probe["duration_s"] - 0.25
        slot = nxt - s["start"] - GAP
        est = len(spoken(s)) / cps / float(s.get("speed") or 1.0)
        r = est / slot if slot > 0 else 9.9
        if r > 1.0:
            timing.append({"id": s["id"], "est_s": round(est, 2), "slot_s": round(slot, 2), "ratio": round(r, 2),
                           "action": "rephrase" if r > 1.12 else "tight (atempo <= 1.12 may fit)"})
    rep["timing"] = timing
    inv = load_json(vp["inventory"])
    for e in inv["events"]:
        if not e.get("skip") and not target_text(e).strip():
            errs.append(f"inventory {e['id']}: empty tx")
    rep["credits"] = estimate(job, vp["lang"], a.model)
    if not a.no_boxes and not errs:
        r = run([VISION_PY, SCRIPTS / "render_text" / "overlay.py", "--job", job["job"], "--lang", vp["lang"],
                 "--only-build"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = (r.stdout + r.stderr).strip()
        rep["boxes"] = [ln for ln in out.splitlines() if ln.startswith(("WARN", "font swap", "built", "note"))]
        if r.returncode != 0:
            errs.append("overlay build failed: " + out[-800:])
    rep["errors"] = errs
    save_json(vp["dir"] / "check.json", rep)
    print(f"[{vp['tag']}] {len(segs)} lines, {rep['credits']['chars']} chars -> ~{rep['credits']['total']} credits "
          f"({a.model or 'model auto'}); speaking rate {cps} chars/s")
    for t in timing:
        print(f"  TIMING {t['id']}: ~{t['est_s']}s for a {t['slot_s']}s slot ({t['ratio']}x) -> {t['action']}")
    for ln in rep.get("boxes", []):
        print("  " + ln)
    for e in errs:
        print("  ERROR", e)
    if errs:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
