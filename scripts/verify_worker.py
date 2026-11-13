"""WhisperX verification worker (runs in the asr venv (setup.py)). Loads large-v3 once and
transcribes many short clips. Called by ${CLAUDE_SKILL_DIR}/scripts/verify_tts.py; do not call directly.

  python _verify_worker.py --list clips.json --out result.json --language en
clips.json: [{"id":..., "path":...}] -> result.json: {id: text}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

os.environ.setdefault("PYTHONUTF8", "1")
warnings.filterwarnings("ignore")
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default="en")
    a = ap.parse_args()
    import torch
    import whisperx
    clips = json.load(open(a.list, encoding="utf-8"))
    res = {}
    for device, ct in (("cuda", "float16"), ("cpu", "int8")):
        try:
            if device == "cuda" and not torch.cuda.is_available():
                continue
            pipe = whisperx.load_model("large-v3", device, compute_type=ct, language=a.language, vad_method="silero")
            for c in clips:
                if c["id"] in res:
                    continue
                audio = whisperx.load_audio(c["path"])
                r = pipe.transcribe(audio, batch_size=8, language=a.language)
                res[c["id"]] = " ".join(s["text"].strip() for s in r["segments"])
                print(f"[verify] {c['id']}: {res[c['id']]}", flush=True)
            break
        except Exception as e:  # CUDA failure -> CPU int8
            print(f"[verify] FALLBACK {device}: {type(e).__name__}: {e}", flush=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
