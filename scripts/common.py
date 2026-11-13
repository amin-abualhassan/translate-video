"""Shared helpers for the translate-video scripts (paths, venvs, job layout, state, secrets, guards, languages).

Job folder (one per source video, any number of target languages):
  <job>/state.json        stages done (shared + per language), input, .env path (never the key), voice/model
  <job>/decisions.md      one line per decision
  <job>/source/           copy of the original (read-only) + .sha256 (+ yt-dlp info.json)
  <job>/work/             shared: probe, transcript, stems, OCR, segments.json, inventory.json, tracks, clean plate
  <job>/work/<lang>/      per language: script.json, inventory.json, choice.json, tts/, voice, mix, overlay, qa/
  <job>/output/           <name>_<LANG>.mp4

Venvs are resolved by setup.py into ~/.cache/translate-video/envs.json ({"vision", "asr", "tools"} -> python.exe).
"""
from __future__ import annotations

import contextlib
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPTS = Path(__file__).resolve().parent
SKILL = SCRIPTS.parent
HOME = Path(os.environ.get("USERPROFILE") or Path.home())
CACHE = Path(os.environ.get("TRANSLATE_VIDEO_CACHE") or HOME / ".cache" / "translate-video")
CONFIG_ENV = HOME / ".config" / "translate-video" / ".env"
VERSIONS = json.loads((SKILL / "requirements" / "versions.json").read_text(encoding="utf-8"))
HF_PIN = VERSIONS["hyperframes"]
HF = ["npx.cmd" if os.name == "nt" else "npx", "-y", f"hyperframes@{HF_PIN}"]
FONTS_DIR = SCRIPTS / "render_text" / "fonts"
FONT_CACHE = CACHE / "fonts"
ENVS_FILE = CACHE / "envs.json"
INDEX_FILE = CACHE / "index.json"
HEAVY_LOCK = CACHE / "heavy.lock"


def _envs() -> dict:
    try:
        return json.loads(ENVS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def venv_python(name: str) -> Path:
    """Interpreter of a venv role: vision (torch, demucs, easyocr, LaMa, opencv), asr (whisperx), tools (yt-dlp)."""
    p = _envs().get(name)
    return Path(p) if p else CACHE / f"{name}-venv" / "Scripts" / "python.exe"


VISION_PY = venv_python("vision")
ASR_PY = venv_python("asr")
TOOLS_PY = venv_python("tools")


# ---------------------------------------------------------------- job layout
def job_paths(job: str | Path | None = None, create: bool = True) -> dict:
    j = Path(job or os.environ.get("TRANSLATE_VIDEO_JOB") or Path.cwd()).resolve()
    if job is None and not (j / "state.json").exists():
        raise SystemExit("no job: pass --job <folder> (the <name>_translation folder)")
    p = {"job": j, "source": j / "source", "work": j / "work", "output": j / "output", "state": j / "state.json",
         "decisions": j / "decisions.md"}
    if create:
        for k in ("source", "work", "output"):
            p[k].mkdir(parents=True, exist_ok=True)
    return p


def variant_paths(job: dict, lang: str | None = None, create: bool = True) -> dict:
    """Per-language files under work/<lang>/ (lang = folder tag, e.g. es, ar-jo)."""
    lang = (lang or "en").lower()
    d = job["work"] / lang
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return {"tag": lang.upper(), "lang": lang, "base": base_lang(lang), "dir": d, "script": d / "script.json",
            "tts": d / "tts", "voice": d / "voice.wav", "words": d / "words.json", "mix": d / "mix.wav",
            "inventory": d / "inventory.json", "hf": d / "hf_overlay", "overlay": d / "overlay.mov",
            "layout": d / "overlay_layout.json", "qa": d / "qa", "md": d / "script.md", "choice": d / "choice.json"}


def target_text(seg: dict) -> str:
    """Target-language text of a segment/event (`tx`; legacy English jobs used `en`)."""
    return seg.get("tx") or seg.get("en") or ""


def source_text(seg: dict) -> str:
    """Original-language text (`src`; legacy jobs used `de`)."""
    return seg.get("src") or seg.get("de") or ""


def source_end(seg: dict) -> float:
    return float(seg.get("end_src", seg.get("end_de", seg.get("start", 0))))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)  # never writes through a hard link to an imported asset


def decide(job: dict, line: str) -> None:
    """Append one decision line to <job>/decisions.md."""
    f = job["job"] / "decisions.md"
    new = not f.exists()
    with open(f, "a", encoding="utf-8", newline="\n") as fh:
        if new:
            fh.write("# Decisions\n\n")
        fh.write(f"- {dt.datetime.now():%Y-%m-%d %H:%M} {mask_secret(line)}\n")
    print("DECISION:", mask_secret(line))


def source_video(job: dict) -> Path:
    """The video every stage reads: the CFR working copy for VFR sources, else the copy in source/."""
    if job["state"].exists():
        v = (load_json(job["state"]).get("source") or {}).get("video")
        if v and Path(v).exists():
            return Path(v)
    vids =[p for p in job["source"].iterdir() if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv", ".m4v")]
    if not vids:
        raise SystemExit(f"no video in {job['source']}")
    return sorted(vids, key=lambda p: p.stat().st_size)[-1]


def drawtext_font() -> str:
    """fontfile= option for ffmpeg drawtext (bundled font; Windows builds lack a fontconfig default)."""
    f = (FONTS_DIR / "Anton-Regular.ttf").as_posix().replace(":", "\\:")
    return f"fontfile='{f}':"


def contact_sheets(video, out_dir, W: int, H: int, fps: float = 2.0) -> None:
    """Timestamped contact sheets (portrait 8x4 tiles of 180 px, landscape 5x6 of 320 px)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tw, cols, rows = (180, 8, 4) if H >= W else (320, 5, 6)
    run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf",
         f"fps={fps},scale={tw}:-2,drawtext={drawtext_font()}text='%{{eif\\:t\\:d}}.%{{eif\\:mod(t*10\\,10)\\:d}}':"
         f"x=4:y=4:fontsize=22:fontcolor=yellow:box=1:boxcolor=black@0.6,tile={cols}x{rows}", "-q:v", "3",
         out_dir / "sheet_%02d.jpg"], check=True)


def ffprobe(path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True, encoding="utf-8").stdout
    return json.loads(out)


def run(cmd: list, **kw) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.update(kw.pop("env", {}) or {})
    return subprocess.run([str(c) for c in cmd], env=env, **kw)


def _same(a, b) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except Exception:
        return False


def ensure(py: Path) -> None:
    """Re-run the calling script inside the given venv interpreter (no-op if already there)."""
    if not _same(sys.executable, py):
        if not Path(py).exists():
            raise SystemExit(f"venv missing: {py}  -> run: python \"{SCRIPTS / 'setup.py'}\"")
        r = run([py, Path(sys.argv[0]).resolve(), *sys.argv[1:]])
        sys.exit(r.returncode)


def asr_env() -> dict:
    """PATH additions so the whisperx venv finds its CUDA DLLs (nvidia/*/bin, torch/lib)."""
    env = {"HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    site = ASR_PY.parent.parent / "Lib" / "site-packages"
    extra = [str(p) for p in (site / "nvidia").glob("*/bin")] if (site / "nvidia").exists() else []
    if (site / "torch" / "lib").exists():
        extra.append(str(site / "torch" / "lib"))
    env["PATH"] = os.pathsep.join(extra + [os.environ.get("PATH", "")])
    return env


whisperx_env = asr_env  # old name


# ---------------------------------------------------------------- state.json
def load_state(job: dict) -> dict:
    st = load_json(job["state"]) if job["state"].exists() else {}
    st.setdefault("version", 1)
    st.setdefault("stages", {})
    st.setdefault("langs", {})
    return st


def save_state(job: dict, st: dict) -> None:
    st["updated"] = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}"
    save_json(job["state"], st)


def stage_rec(st: dict, stage: str, lang: str | None = None) -> dict | None:
    if lang:
        return st["langs"].get(lang, {}).get("stages", {}).get(stage)
    return st["stages"].get(stage)


def mark(job: dict, stage: str, lang: str | None = None, **info) -> None:
    st = load_state(job)
    rec = {"done": f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}", **info}
    if lang:
        st["langs"].setdefault(lang, {}).setdefault("stages", {})[stage] = rec
    else:
        st["stages"][stage] = rec
    save_state(job, st)


def unmark(job: dict, stage: str, lang: str | None = None) -> None:
    st = load_state(job)
    (st["langs"].get(lang, {}).get("stages", {}) if lang else st["stages"]).pop(stage, None)
    save_state(job, st)


# ---------------------------------------------------------------- content-hash index (cache)
def index_load() -> dict:
    try:
        d = load_json(INDEX_FILE)
    except Exception:
        d = {}
    d.setdefault("sha", {})
    d.setdefault("url", {})
    return d


def index_put(sha: str, job: Path, name: str, url: str | None = None) -> None:
    d = index_load()
    d["sha"][sha] = {"job": str(Path(job).resolve()), "name": name}
    if url:
        d["url"][norm_url(url)] = sha
    save_json(INDEX_FILE, d)


def norm_url(url: str) -> str:
    u = re.sub(r"^https?://(www\.|m\.)?", "", url.strip()).split("#")[0]
    u = re.sub(r"[?&](igsh|utm_[a-z]+|si|feature)=[^&]*", "", u)
    u = u.replace("/reels/", "/reel/")
    return u.rstrip("/?&").lower()


def index_lookup(sha: str | None = None, url: str | None = None) -> dict | None:
    """-> {"sha", "job", "name"} for a known source whose job folder still exists."""
    d = index_load()
    if url and not sha:
        sha = d["url"].get(norm_url(url))
    rec = d["sha"].get(sha or "")
    if rec and (Path(rec["job"]) / "state.json").exists():
        return {"sha": sha, **rec}
    return None


def sha256_file(p: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- secrets
KEY_NAMES = ("elevenlabs", "elevenlabs_api_key", "xi_api_key")


def find_env(explicit: str | None = None, video: str | Path | None = None) -> tuple[Path | None, list[Path]]:
    """The .env to use: env=<path>, else next to the input video, the current folder, ~/.config/translate-video."""
    if explicit:
        p = Path(explicit).expanduser()
        return (p if p.exists() else None), [p]
    cands = []
    if video and not re.match(r"^https?://", str(video)):
        cands.append(Path(video).resolve().parent / ".env")
    cands += [Path.cwd() / ".env", CONFIG_ENV]
    for c in cands:
        if c.exists() and _read_key(c, quiet=True):
            return c, cands
    return None, cands


def _read_key(env: Path, quiet: bool = False) -> str | None:
    for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip().removeprefix("export ").strip().lower()
        if k in KEY_NAMES:
            v = v.strip().strip('"').strip("'")
            if v:
                return v
    if quiet:
        return None
    raise SystemExit(f"no `elevenlabs=` or `ELEVENLABS_API_KEY=` line in {env}")


_KEY_CACHE: dict[str, str] = {}


def elevenlabs_key(job: dict | None = None, env_path: str | Path | None = None) -> str:
    """Read the key inside the process only (never printed, logged or passed on a command line).
    Source: env_path, else state.json's `env`, else TRANSLATE_VIDEO_ENV, else the default search."""
    p = env_path
    if not p and job and job.get("state") and Path(job["state"]).exists():
        p = load_state(job).get("env")
    p = p or os.environ.get("TRANSLATE_VIDEO_ENV")
    if not p:
        p, searched = find_env()
        if not p:
            raise SystemExit("BLOCKER no .env with elevenlabs= found (searched: " + ", ".join(map(str, searched)) + ")")
    key = _read_key(Path(p))
    _KEY_CACHE["k"] = key
    return key


def mask_secret(text: str) -> str:
    text = str(text)
    k = _KEY_CACHE.get("k")
    if k:
        text = text.replace(k, "sk_***")
    return re.sub(r"\bsk_[A-Za-z0-9]{8,}", "sk_***", text)


# ---------------------------------------------------------------- guards
def free_ram_gb() -> float:
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 30
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 2 ** 20
    except Exception:
        pass
    return 99.0


def wait_ram(min_gb: float = 4.0, label: str = "", max_wait_s: int = 3600) -> None:
    """Pause while free RAM is under min_gb (heavy steps call this before starting and between chunks)."""
    t0 = time.time()
    while (f := free_ram_gb()) < min_gb:
        if time.time() - t0 > max_wait_s:
            raise SystemExit(f"BLOCKER free RAM {f:.1f} GB < {min_gb} GB for {max_wait_s // 60} min ({label})")
        print(f"waiting: free RAM {f:.1f} GB < {min_gb} GB ({label})", flush=True)
        time.sleep(20)


def free_disk_gb(path: str | Path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 2 ** 30


def disk_guard(path: str | Path, need_gb: float, keep_gb: float = 15.0, label: str = "") -> None:
    free = free_disk_gb(path)
    if free - need_gb < keep_gb:
        raise SystemExit(f"BLOCKER disk: {label} needs ~{need_gb:.1f} GB on {Path(path).anchor or path}; "
                         f"{free:.1f} GB free would leave {free - need_gb:.1f} GB (< {keep_gb} GB). Free space and resume.")


def pid_alive(pid: int) -> bool:
    if os.name == "nt":  # os.kill on Windows terminates the process: never use it as a probe
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


@contextlib.contextmanager
def heavy(label: str, min_ram_gb: float = 4.0):
    """One heavy process at a time (machine-wide lock file) + free-RAM gate. Re-entrant: a child process of the
    holder (TV_HEAVY_HELD in its environment) runs without waiting for its own parent."""
    if os.environ.get("TV_HEAVY_HELD"):
        wait_ram(min_ram_gb, label)
        yield
        return
    HEAVY_LOCK.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            fd = os.open(HEAVY_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {label}".encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                pid, other = HEAVY_LOCK.read_text().split(" ", 1)
                if not pid_alive(int(pid)):
                    HEAVY_LOCK.unlink(missing_ok=True)
                    continue
            except Exception:
                HEAVY_LOCK.unlink(missing_ok=True)
                continue
            print(f"waiting: heavy step running ({other}, pid {pid})", flush=True)
            time.sleep(15)
    os.environ["TV_HEAVY_HELD"] = str(os.getpid())
    try:
        wait_ram(min_ram_gb, label)
        yield
    finally:
        os.environ.pop("TV_HEAVY_HELD", None)
        HEAVY_LOCK.unlink(missing_ok=True)


def hold_heavy(label: str, min_ram_gb: float = 4.0) -> None:
    """Take the heavy lock for the rest of this process (released at exit)."""
    import atexit
    h = heavy(label, min_ram_gb)
    h.__enter__()
    atexit.register(h.__exit__, None, None, None)


# ---------------------------------------------------------------- languages
LANG_NAMES = {
    "english": "en", "german": "de", "french": "fr", "spanish": "es", "castilian": "es", "mexican spanish": "es-MX",
    "italian": "it", "portuguese": "pt", "brazilian portuguese": "pt-BR", "european portuguese": "pt-PT",
    "dutch": "nl", "flemish": "nl-BE", "polish": "pl", "russian": "ru", "ukrainian": "uk", "belarusian": "be",
    "bulgarian": "bg", "serbian": "sr", "croatian": "hr", "bosnian": "bs", "macedonian": "mk", "czech": "cs",
    "slovak": "sk", "slovenian": "sl", "romanian": "ro", "hungarian": "hu", "greek": "el", "turkish": "tr",
    "azerbaijani": "az", "kazakh": "kk", "uzbek": "uz", "georgian": "ka", "armenian": "hy",
    "arabic": "ar", "modern standard arabic": "ar", "jordanian arabic": "ar-JO", "levantine arabic": "ar-LB",
    "lebanese arabic": "ar-LB", "syrian arabic": "ar-SY", "palestinian arabic": "ar-PS", "egyptian arabic": "ar-EG",
    "gulf arabic": "ar-AE", "saudi arabic": "ar-SA", "iraqi arabic": "ar-IQ", "moroccan arabic": "ar-MA",
    "hebrew": "he", "persian": "fa", "farsi": "fa", "dari": "fa-AF", "urdu": "ur", "pashto": "ps", "kurdish": "ku",
    "hindi": "hi", "bengali": "bn", "bangla": "bn", "punjabi": "pa", "marathi": "mr", "gujarati": "gu",
    "tamil": "ta", "telugu": "te", "kannada": "kn", "malayalam": "ml", "nepali": "ne", "sinhala": "si",
    "chinese": "zh", "mandarin": "zh", "simplified chinese": "zh-CN", "traditional chinese": "zh-TW",
    "cantonese": "yue", "japanese": "ja", "korean": "ko", "thai": "th", "vietnamese": "vi", "indonesian": "id",
    "malay": "ms", "filipino": "fil", "tagalog": "tl", "swahili": "sw", "amharic": "am", "swedish": "sv",
    "norwegian": "no", "danish": "da", "finnish": "fi", "icelandic": "is", "estonian": "et", "latvian": "lv",
    "lithuanian": "lt", "catalan": "ca", "basque": "eu", "galician": "gl", "welsh": "cy", "irish": "ga",
    "afrikaans": "af", "albanian": "sq", "maltese": "mt",
}
RTL_LANGS = {"ar", "he", "fa", "ur", "ps", "yi", "dv", "ku", "sd", "ug"}
SCRIPT_OF_LANG = {
    "ar": "arabic", "fa": "arabic", "ur": "arabic", "ps": "arabic", "ku": "arabic", "he": "hebrew", "yi": "hebrew",
    "ru": "cyrillic", "uk": "cyrillic", "be": "cyrillic", "bg": "cyrillic", "sr": "cyrillic", "mk": "cyrillic",
    "kk": "cyrillic", "el": "greek", "hi": "devanagari", "mr": "devanagari", "ne": "devanagari", "bn": "bengali",
    "pa": "gurmukhi", "gu": "gujarati", "ta": "tamil", "te": "telugu", "kn": "kannada", "ml": "malayalam",
    "si": "sinhala", "zh": "han", "yue": "han", "ja": "japanese", "ko": "hangul", "th": "thai", "ka": "georgian",
    "hy": "armenian", "am": "ethiopic",
}
NO_SPACE_LANGS = {"zh", "yue", "ja", "th"}  # no spaces between words (CJK, Thai)


def parse_lang(s: str) -> tuple[str, str]:
    """'French' | 'fr' | 'Jordanian Arabic' | 'ar-JO' -> (tag, note). tag = BCP-47-ish code; note = the user's words."""
    raw = s.strip().strip('"').strip("'")
    low = raw.lower().replace("_", "-")
    if low in LANG_NAMES:
        return LANG_NAMES[low], raw
    if re.fullmatch(r"[a-z]{2,3}(-[a-z0-9]{2,4})?", low):
        base, _, reg = low.partition("-")
        return (base + ("-" + reg.upper() if reg else "")), raw
    words = low.split()
    for n in range(len(words), 0, -1):  # "arabic (jordanian)", "french canadian"
        for i in range(0, len(words) - n + 1):
            k = " ".join(words[i:i + n]).strip("()")
            if k in LANG_NAMES:
                return LANG_NAMES[k], raw
    raise SystemExit(f"unknown language '{raw}': give an ISO 639-1 code (e.g. fr, ar-JO)")


def base_lang(tag: str) -> str:
    return tag.split("-")[0].lower()


def script_of_lang(tag: str) -> str:
    return SCRIPT_OF_LANG.get(base_lang(tag), "latin")


def is_rtl(tag: str) -> bool:
    return base_lang(tag) in RTL_LANGS


def char_script(c: str) -> str | None:
    if not c.isalpha():
        return None
    n = unicodedata.name(c, "")
    for key, val in (("LATIN", "latin"), ("CYRILLIC", "cyrillic"), ("ARABIC", "arabic"), ("HEBREW", "hebrew"),
                     ("GREEK", "greek"), ("DEVANAGARI", "devanagari"), ("CJK", "han"), ("HIRAGANA", "japanese"),
                     ("KATAKANA", "japanese"), ("HANGUL", "hangul"), ("THAI", "thai"), ("BENGALI", "bengali"),
                     ("TAMIL", "tamil"), ("GEORGIAN", "georgian"), ("ARMENIAN", "armenian")):
        if n.startswith(key):
            return val
    return "other"


def text_script(s: str) -> str:
    """Dominant script of a text ('latin', 'cyrillic', 'arabic', ...)."""
    counts: dict[str, int] = {}
    for c in s:
        k = char_script(c)
        if k:
            counts[k] = counts.get(k, 0) + 1
    return max(counts, key=counts.get) if counts else "latin"
