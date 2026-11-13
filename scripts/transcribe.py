"""Step 2: transcribe audio with WhisperX large-v3 (CUDA, word timestamps) via tools/_whisperx_worker.py.

Language is auto-detected (first minute + sampled windows) unless --language is given; the detected
code is then passed explicitly to transcription and alignment by the worker.

Usage:
  python ${CLAUDE_SKILL_DIR}/scripts/transcribe.py --audio <wav> --out <dir> [--language de] [--job <folder>]
  python ${CLAUDE_SKILL_DIR}/scripts/transcribe.py --source [--job <folder>]   # extracts work/audio_src.wav first, out work/asr_src/
Writes <out>/words.json (+ energy). Prints detected language and a line summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import hold_heavy, SCRIPTS, ASR_PY, job_paths, load_json, run, source_video, whisperx_env

WORKER = SCRIPTS / "whisperx_worker.py"


def extract_audio(src: Path, wav: Path, sr: int = 44100) -> Path:
    if not wav.exists():
        run(["ffmpeg", "-v", "error", "-y", "-i", src, "-map", "0:a:0", "-ac", "2", "-ar", str(sr), "-c:a", "pcm_s16le", wav],
            check=True)
    return wav


def transcribe(audio: Path, out: Path, language: str | None = None, vad: str = "pyannote", verbatim: bool = True) -> dict:
    cmd = [ASR_PY, WORKER, "--audio", audio, "--out", out, "--model", "large-v3", "--vad", vad]
    if language:
        cmd += ["--language", language]
    if not verbatim:
        cmd += ["--no-verbatim"]
    r = run(cmd, env=whisperx_env())
    if r.returncode != 0:
        raise SystemExit(f"whisperx failed ({r.returncode})")
    return load_json(out / "words.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--source", action="store_true", help="transcribe the source reel's audio")
    ap.add_argument("--audio")
    ap.add_argument("--out")
    ap.add_argument("--language")
    a = ap.parse_args()
    job = job_paths(a.job)
    hold_heavy("transcribe")
    if a.source:
        audio = extract_audio(source_video(job), job["work"] / "audio_src.wav")
        out = job["work"] / "asr_src"
    else:
        audio, out = Path(a.audio), Path(a.out)
    d = transcribe(audio, out, a.language)
    m = d["meta"]
    print(f"language={m['language']} probe={m['language_probe']['first_minute']} device={m['device']} words={len(d['words'])}")
    for s in d["segments"]:
        print(f"{s['start']:7.2f} {s['end']:7.2f}  {s['text'].strip()}")


if __name__ == "__main__":
    main()
