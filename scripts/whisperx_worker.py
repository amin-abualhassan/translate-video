"""WhisperX worker. Runs inside the asr venv (setup.py) (Python 3.11).
Do not call directly; use tools/transcribe.py, which sets PATH/PYTHONUTF8 and handles caching.

Writes into --out:
  words.json        {meta, segments, words[{i,w,s,e,p,interp}]}
  energy_10ms.f32   float32 little-endian dBFS, one value per 10 ms hop (16 kHz mono)
  energy.json       {file, hop_s, sr, n, unit}
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
import traceback
import warnings

os.environ.setdefault("PYTHONUTF8", "1")
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
warnings.filterwarnings("ignore")

try:
    import numpy as np  # noqa: E402  (asr venv; --help works without it)
except ImportError:
    np = None

SR = 16000
WIN = 30 * SR  # whisper window
VERBATIM_PROMPT_EN = "Umm, so, uh, I was like, you know, thinking... Hmm. Okay, yeah, so basically, um, here's the thing."


def log(msg: str) -> None:
    print(f"[whisperx] {msg}", flush=True)


def energy(audio: np.ndarray, out_dir: str) -> None:
    hop = SR // 100
    n = len(audio) // hop
    fr = audio[: n * hop].astype(np.float64).reshape(n, hop)
    rms = np.sqrt(np.mean(fr * fr, axis=1))
    db = (20 * np.log10(np.maximum(rms, 1e-10))).astype("<f4")
    db.tofile(os.path.join(out_dir, "energy_10ms.f32"))
    with open(os.path.join(out_dir, "energy.json"), "w", encoding="utf-8") as f:
        json.dump({"file": "energy_10ms.f32", "hop_s": 0.01, "sr": SR, "n": int(n), "unit": "dBFS"}, f, indent=2)


def detect(pipe, audio: np.ndarray) -> tuple[str, float]:
    from whisperx.audio import log_mel_spectrogram
    n_mels = pipe.model.feat_kwargs.get("feature_size") or 80
    seg = audio[:WIN]
    mel = log_mel_spectrogram(seg, n_mels=n_mels, padding=max(0, WIN - seg.shape[0]))
    enc = pipe.model.encode(mel)
    tok, prob = pipe.model.model.detect_language(enc)[0][0]
    return tok[2:-2], float(prob)


def language_probe(pipe, audio: np.ndarray, every_s: int) -> dict:
    dur = len(audio) / SR
    first = []
    for t0 in (0, 30):
        if t0 == 0 or dur >= t0 + 10:
            lang, p = detect(pipe, audio[t0 * SR : (t0 + 30) * SR])
            first.append({"t": t0, "lang": lang, "p": round(p, 3)})
    votes: dict[str, float] = {}
    for w in first:
        votes[w["lang"]] = votes.get(w["lang"], 0) + w["p"]
    main = max(votes, key=votes.get)
    later = []
    t = 60
    while t + 10 < dur:
        lang, p = detect(pipe, audio[t * SR : (t + 30) * SR])
        later.append({"t": t, "lang": lang, "p": round(p, 3)})
        t += every_s
    switches = [w for w in first + later if w["lang"] != main and w["p"] >= 0.7]
    return {"main": main, "first_minute": first, "sampled": later, "switches": switches}


def run(args, device: str, compute_type: str) -> dict:
    import torch
    import whisperx

    audio = whisperx.load_audio(args.audio)
    dur = len(audio) / SR
    log(f"audio {dur:.1f}s; device={device} compute={compute_type}")

    pipe = whisperx.load_model(args.model, device, compute_type=compute_type, vad_method=args.vad)
    probe = language_probe(pipe, audio, args.lang_probe_every)
    log(f"language probe: main={probe['main']} first-minute={probe['first_minute']} switches={probe['switches']}")

    # regions: [(start_s, end_s, lang)]
    if args.regions:
        regions = []
        for part in args.regions.split(","):
            span, lang = part.strip().rsplit(":", 1)
            a, b = span.split("-")
            regions.append((float(a), float(b) if b else dur, lang))
    else:
        regions = [(0.0, dur, args.language or probe["main"])]

    all_segments = []
    align_cache = {}
    for (a, b, lang) in regions:
        chunk = audio[int(a * SR): int(b * SR)]
        # faster-whisper TranscriptionOptions is a dataclass; the prompt nudges Whisper to keep fillers
        prompt = VERBATIM_PROMPT_EN if (lang == "en" and args.verbatim) else None
        pipe.options = dataclasses.replace(pipe.options, initial_prompt=prompt)
        t0 = time.time()
        res = pipe.transcribe(chunk, batch_size=args.batch_size if device == "cuda" else 4, language=lang)
        log(f"transcribed {a:.0f}-{b:.0f}s ({lang}) in {time.time() - t0:.1f}s: {len(res['segments'])} segments")
        if lang not in align_cache:
            align_cache[lang] = whisperx.load_align_model(language_code=lang, device=device)
        am, meta = align_cache[lang]
        t0 = time.time()
        al = whisperx.align(res["segments"], am, meta, chunk, device, return_char_alignments=False)
        log(f"aligned in {time.time() - t0:.1f}s")
        for sgm in al["segments"]:
            sgm["start"] = sgm.get("start", 0) + a if sgm.get("start") is not None else None
            sgm["end"] = sgm.get("end", 0) + a if sgm.get("end") is not None else None
            for w in sgm.get("words", []):
                if w.get("start") is not None:
                    w["start"] += a
                if w.get("end") is not None:
                    w["end"] += a
            sgm["language"] = lang
            all_segments.append(sgm)

    del pipe
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"segments": all_segments, "language_probe": probe, "regions": regions, "duration_s": dur, "audio": audio}


def flatten(segments: list, dur: float) -> list[dict]:
    words = []
    for si, sgm in enumerate(segments):
        for w in sgm.get("words", []):
            txt = (w.get("word") or "").strip()
            if not txt:
                continue
            words.append({"i": len(words), "w": txt, "s": w.get("start"), "e": w.get("end"),
                          "p": round(float(w["score"]), 3) if w.get("score") is not None else None,
                          "seg": si, "interp": False})
    # fill missing timings (numbers/symbols the aligner could not place)
    for k, w in enumerate(words):
        if w["s"] is None or w["e"] is None:
            prev_e = next((words[j]["e"] for j in range(k - 1, -1, -1) if words[j]["e"] is not None), 0.0)
            next_s = next((words[j]["s"] for j in range(k + 1, len(words)) if words[j]["s"] is not None), dur)
            w["s"] = prev_e if w["s"] is None else w["s"]
            w["e"] = max(w["s"] + 0.05, next_s if w["e"] is None else w["e"]) if next_s > w["s"] else w["s"] + 0.05
            w["interp"] = True
        w["s"] = round(float(w["s"]), 3)
        w["e"] = round(float(w["e"]), 3)
    return words


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--language", default=None)
    ap.add_argument("--regions", default=None, help="'0-300:en,300-:es' explicit per-region languages")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--vad", default="pyannote", choices=["pyannote", "silero"])
    ap.add_argument("--lang-probe-every", type=int, default=120)
    ap.add_argument("--no-verbatim", dest="verbatim", action="store_false")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    attempts = []
    if args.device in ("auto", "cuda"):
        attempts.append(("cuda", "float16"))
    attempts.append(("cpu", "int8"))
    result, fallback = None, None
    for device, ct in attempts:
        try:
            if device == "cuda":
                import torch
                if not torch.cuda.is_available():
                    raise RuntimeError("torch.cuda.is_available() is False")
            result = run(args, device, ct)
            used = (device, ct)
            break
        except Exception as e:  # CUDA failure at load or mid-run -> CPU int8
            fallback = f"{device}/{ct} failed: {type(e).__name__}: {e}"
            log("FALLBACK " + fallback)
            traceback.print_exc()
            gc.collect()
    if result is None:
        raise SystemExit("transcription failed on every device")

    energy(result["audio"], args.out)
    import whisperx, torch  # noqa: E401
    try:
        from importlib.metadata import version
        wx_ver = version("whisperx")
    except Exception:
        wx_ver = None
    words = flatten(result["segments"], result["duration_s"])
    meta = {
        "model": args.model, "device": used[0], "compute_type": used[1],
        "fallback": fallback if used[0] == "cpu" and args.device != "cpu" else None,
        "whisperx": wx_ver, "torch": torch.__version__, "vad": args.vad, "verbatim_prompt": args.verbatim,
        "duration_s": round(result["duration_s"], 3), "language_probe": result["language_probe"],
        "regions": result["regions"], "language": result["regions"][0][2] if len(result["regions"]) == 1 else "mixed",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    segs = [{k: v for k, v in s.items() if k != "chars"} for s in result["segments"]]
    with open(os.path.join(args.out, "words.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "segments": segs, "words": words}, f, ensure_ascii=False)
    log(f"done: {len(words)} words, device={used[0]}")


if __name__ == "__main__":
    main()
