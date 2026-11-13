"""Ingest: get the source into <job>/source/ (read-only copy, sha256), probe it, register it in the content-hash cache.

Links: yt-dlp best quality (tools venv). If it fails (login wall), retry once with --cookies-from-browser firefox,
only if Firefox is installed. Chrome cookies are never tried (unreadable on Windows). Exit 2 = can't get the video.
Local files are copied, never read in place by later stages. VFR sources get a CFR working copy (work/source_cfr.mp4)
that every later stage uses; the original stays untouched.

Usage (normally called by run.py):
  python ingest.py --job <job> --input <url|file>
  python ingest.py --meta <url>        # print id/title without downloading
Writes source/<file>, source/<file>.sha256, work/probe.json, state.json "source".
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (TOOLS_PY, decide, ffprobe, index_put, job_paths, load_state, run, save_json,  # noqa: E402
                    save_state, sha256_file)

VIDEO_EXT = (".mp4", ".mov", ".webm", ".mkv", ".m4v")


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", str(s)))


def slug(s: str, n: int = 48) -> str:
    s = re.sub(r"[^\w\s-]", "", str(s).lower(), flags=re.UNICODE)
    s = re.sub(r"[\s_-]+", "-", s).strip("-")
    return (s[:n].rstrip("-") or "video")


def ytdlp() -> list:
    exe = TOOLS_PY.parent / ("yt-dlp.exe" if os.name == "nt" else "yt-dlp")
    return [exe] if exe.exists() else [TOOLS_PY, "-m", "yt_dlp"]


def firefox_installed() -> bool:
    cands = [Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Mozilla Firefox" / "firefox.exe",
             Path(os.environ.get("ProgramFiles(x86)", "C:/Program Files (x86)")) / "Mozilla Firefox" / "firefox.exe"]
    return any(c.exists() for c in cands) or (Path(os.environ.get("APPDATA", "")) / "Mozilla" / "Firefox" / "Profiles").exists()


def url_meta(url: str) -> dict:
    """id + title without downloading (one metadata request)."""
    for cookies in ([], ["--cookies-from-browser", "firefox"] if firefox_installed() else None):
        if cookies is None:
            break
        r = run([*ytdlp(), *cookies, "--skip-download", "--no-warnings", "--print", "%(id)s\t%(title)s\t%(duration)s",
                 url], capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0 and r.stdout.strip():
            vid, title, dur = (r.stdout.strip().splitlines()[0].split("\t") + ["", "", ""])[:3]
            return {"id": vid, "title": title, "duration": float(dur) if re.match(r"^[\d.]+$", dur or "") else None,
                    "cookies": bool(cookies)}
    return {}


def download(url: str, job: dict) -> Path:
    base = [*ytdlp(), "--no-progress", "-f", "bv*+ba/b", "--merge-output-format", "mp4", "--write-info-json",
            "--no-mtime", "-P", job["source"], "-o", "%(id)s.%(ext)s", url]
    r = run(base)
    if r.returncode != 0:
        if firefox_installed():
            decide(job, "yt-dlp failed without login; retrying with --cookies-from-browser firefox")
            r = run(base[:len(ytdlp())] + ["--cookies-from-browser", "firefox"] + base[len(ytdlp()):])
        else:
            decide(job, "yt-dlp failed and Firefox is not installed: no cookie retry (Chrome cookies are unreadable "
                        "on Windows). Save the video locally and pass the file instead")
    if r.returncode != 0:
        raise SystemExit(2)
    vids = [p for p in job["source"].iterdir() if p.suffix.lower() in VIDEO_EXT]
    return sorted(vids, key=lambda p: p.stat().st_size)[-1]


def probe(src: Path) -> dict:
    d = ffprobe(src)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    aud = [s for s in d["streams"] if s["codec_type"] == "audio"]
    r, avg = Fraction(v["r_frame_rate"]), Fraction(v["avg_frame_rate"])
    rot = int((v.get("tags") or {}).get("rotate", 0) or 0)
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    nb = int(v.get("nb_frames") or 0)
    if not nb:  # webm/mkv: count frames
        c = run(["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0", "-show_entries",
                 "stream=nb_read_packets", "-of", "csv=p=0", src], capture_output=True, text=True)
        nb = int((c.stdout or "0").strip().split(",")[0] or 0)
    return {"file": src.as_posix(), "sha256": sha256_file(src), "width": v["width"], "height": v["height"],
            "rotation": rot, "fps": f"{r.numerator}/{r.denominator}", "avg_fps": f"{avg.numerator}/{avg.denominator}",
            "vfr": r != avg, "nb_frames": nb, "duration_s": float(d["format"]["duration"]),
            "video": {k: v.get(k) for k in ("codec_name", "profile", "pix_fmt", "color_space", "color_transfer",
                                            "color_primaries", "bit_rate", "duration")},
            "audio": [{k: a.get(k) for k in ("index", "codec_name", "profile", "sample_rate", "channels", "bit_rate",
                                             "duration")} for a in aud]}


def conform_cfr(job: dict, src: Path, p: dict) -> tuple[Path, dict]:
    """VFR -> CFR working copy at the nearest standard rate (x264 CRF 12, audio copied)."""
    avg = float(Fraction(p["avg_fps"]))
    std = min([Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30), Fraction(50),
               Fraction(60000, 1001), Fraction(60)], key=lambda f: abs(float(f) - avg))
    out = job["work"] / "source_cfr.mp4"
    if not out.exists():
        run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", f"fps={std.numerator}/{std.denominator}", "-c:v", "libx264",
             "-crf", "12", "-preset", "slow", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
             "-color_trc", "bt709", "-c:a", "copy", "-movflags", "+faststart", out], check=True)
    decide(job, f"source is VFR (r {p['fps']} vs avg {p['avg_fps']}) -> CFR working copy {std} fps: work/source_cfr.mp4 "
                "(original untouched)")
    q = probe(out)
    q["original"] = p
    return out, q


def ingest(job: dict, inp: str) -> dict:
    st = load_state(job)
    vids = [p for p in job["source"].iterdir() if p.suffix.lower() in VIDEO_EXT]
    if vids:
        src = sorted(vids, key=lambda p: p.stat().st_size)[-1]
        print(f"already in source/: {src.name}")
    elif is_url(inp):
        src = download(inp, job)
    else:
        f = Path(inp)
        src = job["source"] / f.name
        shutil.copy2(f, src)
    p = probe(src)
    shf = src.with_name(src.name + ".sha256")
    if not shf.exists():
        shf.write_text(f"{p['sha256']} *{src.name}\n", encoding="utf-8")
    os.chmod(src, stat.S_IREAD)
    work_video = src
    if p["vfr"] or p.get("rotation"):
        if p.get("rotation"):
            decide(job, f"source has rotation metadata {p['rotation']}: the working copy is rendered upright")
        work_video, p = conform_cfr(job, src, p)
        p["sha256"] = p["original"]["sha256"]
    p["input"] = inp
    save_json(job["work"] / "probe.json", p)
    st["source"] = {"input": inp, "file": src.as_posix(), "video": work_video.as_posix(), "sha256": p["sha256"]}
    save_state(job, st)
    index_put(p["sha256"], job["job"], st.get("name") or job["job"].name.removesuffix("_translation"),
              inp if is_url(inp) else None)
    print(f"{src.name}: {p['width']}x{p['height']} @ {p['fps']} ({'VFR->CFR' if 'original' in p else 'CFR'}), "
          f"{p['nb_frames']} frames, {p['duration_s']:.3f}s, audio "
          f"{[(x['codec_name'], x['sample_rate'], x['channels']) for x in p['audio']]}")
    if not p["audio"]:
        raise SystemExit("source has no audio stream: nothing to dub")
    return p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--input")
    ap.add_argument("--meta", help="print yt-dlp id/title of a link (no download)")
    a = ap.parse_args()
    if a.meta:
        print(json.dumps(url_meta(a.meta), ensure_ascii=False))
        return
    ingest(job_paths(a.job), a.input)


if __name__ == "__main__":
    main()
