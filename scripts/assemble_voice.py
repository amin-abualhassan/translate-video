"""Place the TTS clips on the timeline at their segment starts -> one voice track, plus word timings.

Checks: no overlaps (voice of clip i ends before clip i+1 starts), last clip ends before the video ends.

Usage: python ${CLAUDE_SKILL_DIR}/scripts/assemble_voice.py --job <job> --lang <lang>
Writes work/<lang>/voice.wav (48 kHz mono float32 WAV via ffmpeg) and work/<lang>/words.json
  {segments:[{id, start, end, caption, words:[{w (caption form), s, e, accent}]}]}
"""
from __future__ import annotations

import argparse
import re
import wave
from array import array

from common import NO_SPACE_LANGS, job_paths, load_json, run, save_json, target_text, variant_paths

SR = 44100
TOK = re.compile(r"(\{[a-z]\})?([^ \t\n\r]+)")  # no-break spaces stay inside a caption word


CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uac00-\ud7af\u0e00-\u0e7f]")


def caption_words(en: str, no_space: bool = False) -> list[tuple[str, str | None]]:
    """Caption tokens with {x} accent markers. Languages written without spaces: one token per character
    (punctuation stays on the character before it), matching the character timings of the TTS alignment."""
    out = []
    if no_space:
        acc = None
        for m in re.finditer(r"\{([a-z])\}|(\S)", en):
            if m.group(1):
                acc = m.group(1)
                continue
            c = m.group(2)
            if out and not (CJK.match(c) or c.isalnum()):
                out[-1] = (out[-1][0] + c, out[-1][1])
            else:
                out.append((c, acc))
                acc = None
        return out
    for m in TOK.finditer(en):
        acc = m.group(1)[1] if m.group(1) else None
        out.append((m.group(2), acc))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--lang", "--variant", dest="variant", default="en", help="target language tag (work/<lang>/)")
    a = ap.parse_args()
    job = job_paths(a.job)
    vp = variant_paths(job, a.variant)
    probe = load_json(job["work"] / "probe.json")
    vdur = probe["duration_s"]
    man = load_json(vp["tts"] / "manifest.json")
    segs = {s["id"]: s for s in load_json(vp["script"])["segments"]}
    n = int(round(vdur * SR))
    track = array("h", bytes(2 * n))
    out, problems = [], []
    prev_end = -1.0
    for c in man["clips"]:
        pcm = array("h")
        with wave.open(str(vp["tts"] / c["file"]), "rb") as w:
            pcm.frombytes(w.readframes(w.getnframes()))
        i0 = int(round(c["start"] * SR))
        for k, v in enumerate(pcm):
            if i0 + k < n:
                track[i0 + k] = v
        end = c["start"] + len(pcm) / SR
        if c["start"] < prev_end - 0.001:
            problems.append(f"overlap {c['id']} starts {c['start']:.3f} < prev end {prev_end:.3f}")
        if end > vdur - 0.05:
            problems.append(f"{c['id']} ends {end:.3f} after video end {vdur:.3f}")
        prev_end = end
        s = segs[c["id"]]
        cw = caption_words(target_text(s), vp["base"] in NO_SPACE_LANGS)
        tw = c["words"]
        words = []
        if len(cw) == len(tw):
            for (w, acc), t in zip(cw, tw):
                words.append({"w": w, "s": round(c["start"] + t["s"], 3), "e": round(c["start"] + t["e"], 3), "accent": acc})
        else:  # caption and tts tokenisation differ: spread caption words over the clip by character share
            tot = sum(len(w) for w, _ in cw)
            t = c["start"] + (tw[0]["s"] if tw else 0)
            span = (c["start"] + (tw[-1]["e"] if tw else c["dur"])) - t
            for w, acc in cw:
                d = span * len(w) / tot
                words.append({"w": w, "s": round(t, 3), "e": round(t + d, 3), "accent": acc})
                t += d
            problems.append(f"{c['id']}: caption/tts word count differ ({len(cw)} vs {len(tw)}); timings spread")
        out.append({"id": c["id"], "start": c["start"], "end": round(end, 3), "caption": s.get("caption", True),
                    "words": words})
    tmp = vp["dir"] / "_voice_44k.wav"
    with wave.open(str(tmp), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(track.tobytes())
    run(["ffmpeg", "-v", "error", "-y", "-i", tmp, "-ar", "48000", "-c:a", "pcm_f32le", vp["voice"]], check=True)
    tmp.unlink()
    save_json(vp["words"], {"segments": out})
    last = out[-1]["end"]
    print(f"{vp['voice'].name}: {len(out)} clips, last ends {last:.3f}s (video {vdur:.3f}s)")
    for p in problems:
        print("PROBLEM", p)


if __name__ == "__main__":
    main()
