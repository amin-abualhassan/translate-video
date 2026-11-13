"""Split the source audio with Demucs htdemucs (GPU, CPU fallback) into vocals / background (music + sfx +
ambience), then count speakers and estimate each one's gender from pitch on the vocal stem.

Speakers: median F0 (librosa pyin) per transcript segment; segments cluster into voices where the medians form
groups more than 45 Hz apart; gender from the group median (< 160 Hz male, > 175 Hz female, between: unclear).
This is a heuristic: the model confirms it (contact sheets: who is on screen) and sets `speaker` per segment.

Usage: python ${CLAUDE_SKILL_DIR}/scripts/separate.py --job <job> [--model htdemucs] [--speakers-only]
Writes work/stems/vocals.wav, work/stems/background.wav (44.1 kHz stereo float), work/speakers.json.
"""
from __future__ import annotations

import argparse
import shutil

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VISION_PY, decide, ensure, heavy, job_paths, load_json, run, save_json, source_video  # noqa: E402


def speakers(job: dict) -> dict:
    import librosa
    import numpy as np
    asr = load_json(job["work"] / "asr_src" / "words.json")
    y, sr = librosa.load(str(job["work"] / "stems" / "vocals.wav"), sr=16000, mono=True)
    per = []
    for i, s in enumerate(asr["segments"]):
        a, b = int(s["start"] * sr), int(s["end"] * sr)
        if b - a < sr * 0.4:
            continue
        f0, vflag, _ = librosa.pyin(y[a:b], fmin=60, fmax=400, sr=sr, frame_length=1024)
        f0 = f0[vflag & ~np.isnan(f0)]
        if len(f0) >= 10:
            per.append({"seg": i, "start": s["start"], "end": s["end"], "f0": round(float(np.median(f0)), 1)})
    groups = []
    for p in sorted(per, key=lambda p: p["f0"]):
        if groups and p["f0"] - groups[-1][-1]["f0"] <= 45:
            groups[-1].append(p)
        else:
            groups.append([p])
    total = sum(x["end"] - x["start"] for x in per) or 1
    spk = []
    for g in groups:
        dur = sum(x["end"] - x["start"] for x in g)
        if dur / total < 0.08 and len(groups) > 1:
            continue  # stray pitch outliers (laughs, shouts) are not a speaker
        med = float(np.median([x["f0"] for x in g]))
        spk.append({"id": f"S{len(spk) + 1}", "f0_median": round(med, 1), "speech_s": round(dur, 1),
                    "gender": "male" if med < 160 else ("female" if med > 175 else "unclear"),
                    "segments": [x["seg"] for x in g]})
    out = {"method": "pyin median F0 per transcript segment on the Demucs vocal stem (heuristic)",
           "speakers": spk, "segments": per}
    save_json(job["work"] / "speakers.json", out)
    decide(job, f"speakers: {len(spk)} voice(s) by pitch: " + "; ".join(
        f"{x['id']} {x['gender']} (median F0 {x['f0_median']} Hz, {x['speech_s']} s)" for x in spk))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--model", default="htdemucs")
    ap.add_argument("--speakers-only", action="store_true")
    a = ap.parse_args()
    ensure(VISION_PY)
    job = job_paths(a.job)
    if a.speakers_only:
        print(json.dumps(speakers(job)["speakers"], indent=1))
        return
    wav = job["work"] / "audio_src.wav"
    if not wav.exists():
        run(["ffmpeg", "-v", "error", "-y", "-i", source_video(job), "-map", "0:a:0", "-ac", "2", "-ar", "44100",
             "-c:a", "pcm_s16le", wav], check=True)
    st = job["work"] / "stems"
    tmp = st / "_demucs"
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    with heavy("demucs"):
        r = run([VISION_PY, "-m", "demucs", "-n", a.model, "--two-stems", "vocals", "-d", dev, "--float32",
                 "-o", tmp, wav])
        if r.returncode != 0 and dev == "cuda":
            print("demucs on CUDA failed -> CPU")
            r = run([VISION_PY, "-m", "demucs", "-n", a.model, "--two-stems", "vocals", "-d", "cpu", "--float32",
                     "-o", tmp, wav])
    if r.returncode != 0:
        raise SystemExit("demucs failed")
    d = tmp / a.model / wav.stem
    shutil.move(str(d / "vocals.wav"), str(st / "vocals.wav"))
    shutil.move(str(d / "no_vocals.wav"), str(st / "background.wav"))
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"stems -> {st.as_posix()} ({dev})")
    if (job["work"] / "asr_src" / "words.json").exists():
        speakers(job)


if __name__ == "__main__":
    main()
