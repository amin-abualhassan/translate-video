"""Step 4: generate the dubbed voice with ElevenLabs, one clip per speech segment.

- Request stitching: previous_text / next_text = neighbouring segments' TTS text.
- /with-timestamps gives character timings -> per-word timings (for synced captions).
- Leading silence is trimmed (clip starts on the voice), trailing kept to 80 ms.
- Fit: each clip starts at its segment's original start and must end before the next one starts
  (and before the video ends). Overflow is reported; rephrase first. A per-segment "speed"
  (<= 1.12, ElevenLabs voice_settings.speed) is applied only when set in script_en.json or with
  --auto-speed for overflows <= 12 %.
- Cached by request hash in work/tts/cache, so re-runs spend no credits for unchanged lines.

Usage:
  python ${CLAUDE_SKILL_DIR}/scripts/tts.py --job <job> --lang <lang> [--voice JBFqnCBsd6RMkjVDRZzb] [--model eleven_multilingual_v2]
                                [--only s05,s07] [--auto-speed] [--dry-run]
Writes work/<lang>/tts/<id>.wav (44.1 kHz mono s16) and manifest.json; appends credit use to credits.json.
Segments with `speaker` use --voices[speaker]; stitching only joins lines of the same speaker.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import json
import re
import wave
from array import array
from pathlib import Path

from eleven import ElevenError, call, tts_with_timestamps
from common import decide, job_paths, load_json, mask_secret, save_json, target_text, variant_paths

SR = 44100
GAP = 0.06  # minimum silence between consecutive clips (s)
SETTINGS = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True, "speed": 1.0}
MARK = re.compile(r"\{[a-z]\}")
WORD_SEP = " \t\n\r"


def plain(s: str) -> str:
    return MARK.sub("", s).strip()


def tts_text(seg: dict) -> str:
    # French narrow no-break spaces are typography only: "dire :" is sent as "dire:" so the spoken word count
    # matches the caption tokens (which keep the space inside the word)
    return plain(seg.get("tts") or target_text(seg)).replace(" ", "")


# ElevenLabs bills characters x the model's cost multiplier (GET /v1/models: model_rates.character_cost_multiplier)
COST = {"eleven_turbo_v2_5": 0.5, "eleven_flash_v2_5": 0.5, "eleven_turbo_v2": 0.5, "eleven_flash_v2": 0.5,
        "eleven_v4_turbo": 0.5, "eleven_v3_conversational": 0.5}


CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af\u0e00-\u0e7f]")


def words_from_alignment(al: dict, offset: float) -> list[dict]:
    chars = al.get("characters") or []
    st = al.get("character_start_times_seconds") or []
    en = al.get("character_end_times_seconds") or []
    out, cur = [], None
    no_space = sum(1 for c in chars if CJK.match(c)) > len(chars) / 3  # CJK/Thai: one word per character
    for c, s, e in zip(chars, st, en):
        if no_space and (CJK.match(c) or c.isalnum()):
            if cur:
                out.append(cur)
            cur = {"w": c, "s": s, "e": e}
            continue
        if c in WORD_SEP:  # no-break spaces (French ' ?') stay inside the word
            if cur:
                out.append(cur)
                cur = None
            continue
        if cur is None:
            cur = {"w": "", "s": s, "e": e}
        cur["w"] += c
        cur["e"] = e
    if cur:
        out.append(cur)
    for w in out:
        w["s"] = round(max(0.0, w["s"] - offset), 3)
        w["e"] = round(max(0.0, w["e"] - offset), 3)
    return out


def trim(pcm: array, thr_db: float = -45.0, pre: float = 0.015, post: float = 0.08) -> tuple[array, float]:
    thr = 32768 * 10 ** (thr_db / 20)
    win = int(SR * 0.005)
    n = len(pcm)
    first = next((i for i in range(0, n, win) if max(abs(x) for x in pcm[i:i + win]) > thr), 0)
    last = next((i for i in range(n - win, 0, -win) if max(abs(x) for x in pcm[i:i + win]) > thr), n)
    a = max(0, first - int(pre * SR))
    b = min(n, last + win + int(post * SR))
    return pcm[a:b], a / SR


def decode(audio: bytes, fmt: str) -> bytes:
    """ElevenLabs bytes -> raw s16le mono 44.1 kHz (pcm_* passes through, mp3 is decoded with ffmpeg)."""
    if fmt == f"pcm_{SR}":
        return audio
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                       input=audio, capture_output=True, check=True)
    return r.stdout


def write_wav(path: Path, pcm: array) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--lang", "--variant", dest="variant", default="en", help="target language tag (work/<lang>/)")
    ap.add_argument("--script", default=None, help="default: the variant's script (work/script_en.json for English)")
    ap.add_argument("--out-dir", default=None, help="default: the variant's tts dir")
    ap.add_argument("--language-code", default=None, help="ISO 639-1 sent as language_code (not for multilingual_v2)")
    ap.add_argument("--no-stitch", action="store_true", help="don't send previous_text/next_text")
    ap.add_argument("--tempo-fallback", action="store_true",
                    help="fit residual overflow (<= 12%%) with ffmpeg atempo instead of the API speed setting "
                         "(for models whose speed setting has no reliable effect, e.g. eleven_v4)")
    ap.add_argument("--reuse-unchanged", action="store_true",
                    help="keep a clip whose own text is unchanged even if its stitching neighbours changed")
    ap.add_argument("--voice", default="JBFqnCBsd6RMkjVDRZzb")
    ap.add_argument("--voices", default="", help='per-speaker voices as JSON {"S1": id, "S2": id} (segment `speaker`)')
    ap.add_argument("--model", default="eleven_multilingual_v2")
    ap.add_argument("--only", default="", help="comma list of segment ids to (re)generate")
    ap.add_argument("--auto-speed", action="store_true")
    ap.add_argument("--format", default="mp3_44100_192", help="ElevenLabs output_format (pcm_44100 needs Pro tier)")
    ap.add_argument("--dry-run", action="store_true", help="print texts and char count only")
    ap.add_argument("--video-dur", type=float, default=None)
    a = ap.parse_args()
    job = job_paths(a.job)
    vp = variant_paths(job, a.variant)
    sc = load_json(a.script or vp["script"])
    segs = sc["segments"]
    vdur = a.video_dur or load_json(job["work"] / "probe.json")["duration_s"]
    out = Path(a.out_dir) if a.out_dir else vp["tts"]
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    only = set(x for x in a.only.split(",") if x)
    man_path = out / "manifest.json"
    manifest = {m["id"]: m for m in (load_json(man_path)["clips"] if man_path.exists() else [])}
    spent = 0
    texts = [tts_text(s) for s in segs]
    vmap = json.loads(a.voices) if a.voices else {}

    def voice_of(seg: dict) -> str:
        return vmap.get(seg.get("speaker") or "", a.voice)

    def same_spk(j: int, i: int) -> bool:
        return (segs[j].get("speaker") or "") == (segs[i].get("speaker") or "")
    if a.dry_run:
        print(f"{sum(len(t) for t in texts)} chars in {len(texts)} segments")
        return

    for i, s in enumerate(segs):
        if only and s["id"] not in only:
            continue
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else vdur - 0.25
        avail = round(nxt - s["start"] - GAP, 3)
        settings = dict(SETTINGS)
        if s.get("speed"):
            settings["speed"] = min(1.12, float(s["speed"]))
        prev_t = None if a.no_stitch else (" ".join(texts[j] for j in range(max(0, i - 2), i) if same_spk(j, i)) or None)
        next_t = None if a.no_stitch else (texts[i + 1] if i + 1 < len(segs) and same_spk(i + 1, i) else None)
        voice = voice_of(s)
        stitched = bool(prev_t or next_t)
        for attempt in range(3):
            kparts = [texts[i], prev_t, next_t, a.model, voice, settings, s.get("seed"), a.format]
            if a.language_code:
                kparts.append(a.language_code)
            key = hashlib.sha256(json.dumps(kparts, ensure_ascii=False).encode()).hexdigest()[:16]
            old = manifest.get(s["id"])
            if (a.reuse_unchanged and old and old.get("text") == texts[i] and not s.get("seed")
                    and (cache / f"{old.get('gen_key', old['key'])}.pcm").exists()):
                key = old.get("gen_key", old["key"])
            cw, cj = cache / f"{key}.pcm", cache / f"{key}.json"
            if not (cw.exists() and cj.exists()):
                try:
                    audio, al = tts_with_timestamps(job, voice, texts[i], a.model, settings, prev_t, next_t,
                                                    output_format=a.format, seed=s.get("seed"),
                                                    language_code=a.language_code)
                except ElevenError as e:
                    if e.status == 401 or "quota" in e.body.lower() or "credit" in e.body.lower() or "invalid_api_key" in e.body:
                        raise SystemExit(f"BLOCKER ElevenLabs: {mask_secret(e)}")
                    if e.status in (400, 422) and stitched and ("previous" in e.body.lower() or "next_text" in e.body.lower()
                                                                or "stitch" in e.body.lower()):
                        # this model refuses request stitching: generate this line without it
                        decide(job, f"tts {s['id']}: {a.model} refused previous/next_text ({e.status}); generated without stitching")
                        prev_t = next_t = None
                        stitched = False
                        continue
                    raise
                cw.write_bytes(decode(audio, a.format))
                save_json(cj, al)
                spent += len(texts[i]) * COST.get(a.model, 1.0)
            pcm = array("h")
            pcm.frombytes(cw.read_bytes())
            al = load_json(cj)
            pcm, off = trim(pcm)
            dur = round(len(pcm) / SR, 3)
            over = dur - avail
            tempo = 1.0
            if over > 0.04 and a.tempo_fallback and dur / 1.12 <= avail + 0.04:  # 1.12x max; <=40 ms of the 60 ms gap
                tempo = round(min(1.12, dur / avail * 1.01), 4)
                r = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0",
                                    "-af", f"atempo={tempo}", "-f", "s16le", "-ar", str(SR), "-ac", "1", "pipe:1"],
                                   input=pcm.tobytes(), capture_output=True, check=True)
                pcm = array("h")
                pcm.frombytes(r.stdout)
                dur = round(len(pcm) / SR, 3)
                decide(job, f"tts {s['id']}: atempo {tempo} (overflow after rephrase; API speed not used)")
                break
            if over > 0 and a.auto_speed and not a.tempo_fallback and settings["speed"] == SETTINGS["speed"] and settings["speed"] < 1.12:
                need = (dur / avail) * settings["speed"] * 1.02
                if need <= 1.12:
                    settings["speed"] = round(need, 3)
                    decide(job, f"tts {s['id']}: {dur:.2f}s > slot {avail:.2f}s after rephrase; speed {settings['speed']}")
                    continue
            break
        write_wav(out / f"{s['id']}.wav", pcm)
        words = words_from_alignment(al, off)
        if tempo != 1.0:
            for w in words:
                w["s"] = round(w["s"] / tempo, 3)
                w["e"] = round(w["e"] / tempo, 3)
        manifest[s["id"]] = {"id": s["id"], "start": s["start"], "dur": dur, "avail": avail,
                             "end": round(s["start"] + dur, 3), "over": round(max(0.0, dur - avail), 3),
                             "speed": settings["speed"], "text": texts[i], "words": words,
                             "file": f"{s['id']}.wav", "chars": len(texts[i]), "key": key, "gen_key": key,
                             "stitched": stitched, "tempo": tempo, "voice": voice,
                             "speaker": s.get("speaker")}
        flag = "  OVER" if dur > avail else ""
        print(f"{s['id']:4} {dur:5.2f}s / slot {avail:5.2f}s  speed {settings['speed']:.2f}{flag}  {texts[i]}")

    clips = [manifest[s["id"]] for s in segs if s["id"] in manifest]
    save_json(man_path, {"voice": a.voice, "voices": vmap, "model": a.model, "language_code": a.language_code, "settings": SETTINGS,
                         "clips": clips})
    cred = out / "credits.json"
    log = load_json(cred) if cred.exists() else {"calls_chars": 0}
    log["calls_chars"] = round(log["calls_chars"] + spent, 1)  # credits = chars x model multiplier
    try:
        sub = call(job, "GET", "/v1/user/subscription")
        log["account_character_count"] = sub.get("character_count")
        log["account_character_limit"] = sub.get("character_limit")
    except Exception:
        pass
    save_json(cred, log)
    overs = [c for c in clips if c["over"] > 0]
    print(f"credits this run: {spent:g}; total via this dir: {log['calls_chars']:g}; overflows: {[c['id'] for c in overs]}")


if __name__ == "__main__":
    main()
