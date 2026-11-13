"""Mix the dubbed voice over the original background (Demucs no_vocals) and master.

- Background stays at its original level.
- The new voice is matched to the original voice stem's integrated loudness.
- Background ducking (3-6 dB, smooth) only where the voice-to-background ratio over 400 ms windows is
  below --clarity-db (default 12 dB) while the new voice is speaking.
- Master: --lufs (-14) integrated, true peak <= --tp (-1 dBTP) via a 4x-oversampled limiter, 48 kHz stereo.

Usage: python ${CLAUDE_SKILL_DIR}/scripts/mix.py --job <job> --lang <lang> [--clarity-db 12] [--duck-db 4.5]
Writes work/<lang>/mix.wav (48 kHz stereo float) and work/<lang>/mix.json (measurements).
"""
from __future__ import annotations

import argparse
import json
import subprocess

from common import VISION_PY, decide, ensure, job_paths, load_json, run, save_json, variant_paths


def true_peak_and_lufs(path) -> tuple[float, float]:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f", "null", "-"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    txt = r.stderr
    i = txt.rfind("Summary:")
    s = txt[i:]
    lufs = float(s.split("I:")[1].split("LUFS")[0])
    tp = float(s.split("Peak:")[1].split("dBFS")[0])
    return lufs, tp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--lang", "--variant", dest="variant", default="en", help="target language tag (work/<lang>/)")
    ap.add_argument("--clarity-db", type=float, default=12.0)
    ap.add_argument("--duck-db", type=float, default=4.5)
    ap.add_argument("--lufs", type=float, default=-14.0)
    ap.add_argument("--tp", type=float, default=-1.0)
    a = ap.parse_args()
    ensure(VISION_PY)
    import numpy as np
    import pyloudnorm as pyln
    import soundfile as sf
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import resample_poly

    job = job_paths(a.job)
    W = job["work"]
    vp = variant_paths(job, a.variant)
    SR = 48000
    bg, sr_b = sf.read(W / "stems" / "background.wav", always_2d=True)
    voc, sr_v = sf.read(W / "stems" / "vocals.wav", always_2d=True)
    en, sr_e = sf.read(vp["voice"], always_2d=True)
    if sr_b != SR:
        from math import gcd
        g = gcd(SR, sr_b)
        bg = resample_poly(bg, SR // g, sr_b // g, axis=0)
    n = int(round(load_json(W / "probe.json")["duration_s"] * SR))
    bg = np.pad(bg, ((0, max(0, n - len(bg))), (0, 0)))[:n]
    en = np.pad(en, ((0, max(0, n - len(en))), (0, 0)))[:n]
    en = np.repeat(en[:, :1], 2, axis=1)

    l_voc = pyln.Meter(sr_v).integrated_loudness(voc)
    l_en = pyln.Meter(SR).integrated_loudness(en)
    g_en = 10 ** ((l_voc - l_en) / 20)
    en = en * g_en

    # ducking where clarity needs it
    hop = int(0.4 * SR)
    def env_db(x):
        p = uniform_filter1d((x.mean(1)) ** 2, hop)
        return 10 * np.log10(p + 1e-12)
    e_en, e_bg = env_db(en), env_db(bg)
    speaking = e_en > (e_en.max() - 40)
    need = speaking & ((e_en - e_bg) < a.clarity_db)
    duck = np.where(need, -abs(a.duck_db), 0.0)
    duck = uniform_filter1d(duck, int(0.25 * SR))  # 250 ms smooth attack/release
    gain_bg = 10 ** (duck / 20)
    ducked_s = float(need.sum() / SR)
    mix = en + bg * gain_bg[:, None]

    meter = pyln.Meter(SR)
    l_mix = meter.integrated_loudness(mix)
    mix = mix * 10 ** ((a.lufs - l_mix) / 20)
    pre = vp["dir"] / "_mix_pre.wav"
    sf.write(pre, mix.astype("float32"), SR, subtype="FLOAT")
    out = vp["mix"]
    # ceiling 1.2 dB under the spec: the AAC encode adds up to ~0.7 dB true peak (RU: -1.6 -> -0.9 dBTP)
    lim = 10 ** ((a.tp - 1.2) / 20)
    run(["ffmpeg", "-v", "error", "-y", "-i", pre, "-af",
         f"aresample=192000,alimiter=limit={lim:.4f}:attack=1:release=60:level=false,aresample=48000",
         "-c:a", "pcm_f32le", out], check=True)
    pre.unlink()
    lufs, tp = true_peak_and_lufs(out)
    for _ in range(3):  # the limiter lowers loudness: gain correction + re-limit until within 0.15 LU
        if abs(lufs - a.lufs) <= 0.15:
            break
        y, _ = sf.read(out, always_2d=True)
        y = y * 10 ** ((a.lufs - lufs) / 20)
        sf.write(pre, y.astype("float32"), SR, subtype="FLOAT")
        run(["ffmpeg", "-v", "error", "-y", "-i", pre, "-af",
             f"aresample=192000,alimiter=limit={lim:.4f}:attack=1:release=60:level=false,aresample=48000",
             "-c:a", "pcm_f32le", out], check=True)
        pre.unlink()
        lufs, tp = true_peak_and_lufs(out)
    rep = {"voice_stem_lufs_src": round(l_voc, 2), "en_voice_gain_db": round(20 * np.log10(g_en), 2),
           "ducked_seconds": round(ducked_s, 2), "duck_db": a.duck_db, "clarity_db": a.clarity_db,
           "bg_stem_lufs": round(pyln.Meter(SR).integrated_loudness(bg), 2), "final_lufs": lufs, "final_true_peak_dbtp": tp,
           "sr": SR}
    save_json(out.with_suffix(".json"), rep)
    print(json.dumps(rep))
    ok = abs(lufs - a.lufs) <= 0.5 and tp <= a.tp
    if not ok:
        raise SystemExit(f"mix out of spec: {lufs} LUFS, {tp} dBTP")


if __name__ == "__main__":
    main()
