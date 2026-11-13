"""Idempotent environment setup + self-check for translate-video.

  python setup.py            reuse or build the venvs, download the models, run the self-check
  python setup.py --check    read-only: confirm tools, venvs, GPU, HyperFrames, models and fonts; downloads nothing
                             large (writes only ~/.cache/translate-video/envs.json); exit 1 if anything is missing
  python setup.py --rebuild vision|asr|tools    build that venv fresh under ~/.cache/translate-video/

System tools (ffmpeg/ffprobe, Python, uv, Node >= 22, git) are never installed here: missing ones are listed with the
exact winget command. Venvs (Python 3.11 via uv) live in ~/.cache/translate-video/<role>-venv:
  vision  torch (CUDA build for the GPU; cu128+ for RTX 50-series), Demucs, EasyOCR, LaMa, OpenCV, loudness, fonts
  asr     WhisperX large-v3 (+ alignment models on demand)
  tools   yt-dlp
Existing venvs that already satisfy the pins (e.g. ~/.cache/video-editor/montage-venv, whisperx-venv, tools-venv) are
reused in place instead of rebuilt. torch is verified with a real GPU operation; without a usable GPU everything runs
on CPU (slower).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CACHE, ENVS_FILE, FONTS_DIR, HF, HF_PIN, HOME, SKILL, VERSIONS  # noqa: E402

REQ = SKILL / "requirements"
WINGET = {"ffmpeg": "winget install --id Gyan.FFmpeg -e", "ffprobe": "winget install --id Gyan.FFmpeg -e",
          "uv": "winget install --id astral-sh.uv -e", "node": "winget install --id OpenJS.NodeJS.LTS -e",
          "git": "winget install --id Git.Git -e", "python": "winget install --id Python.Python.3.12 -e"}
ROLES = {
    "vision": {"pins": {"torch": VERSIONS["torch"], "demucs": VERSIONS["demucs"], "easyocr": VERSIONS["easyocr"],
                        "simple-lama-inpainting": VERSIONS["simple-lama-inpainting"], "opencv-python": None,
                        "pyloudnorm": None, "langdetect": None, "fonttools": None, "librosa": None, "scipy": None,
                        "pillow": None, "soundfile": None},
               "reuse": [HOME / ".cache" / "video-editor" / "montage-venv"]},
    "asr": {"pins": {"torch": VERSIONS["torch"], "whisperx": VERSIONS["whisperx"]},
            "reuse": [HOME / ".cache" / "video-editor" / "whisperx-venv"]},
    "tools": {"pins": {"yt-dlp": None}, "reuse": [HOME / ".cache" / "video-editor" / "tools-venv"]},
}
HFHUB = Path(os.environ.get("HF_HOME", HOME / ".cache" / "huggingface")) / "hub"
TORCH_HUB = Path(os.environ.get("TORCH_HOME", HOME / ".cache" / "torch")) / "hub"
MODELS = {
    "whisper large-v3": [HFHUB / "models--Systran--faster-whisper-large-v3"],
    "demucs htdemucs": [HFHUB / "models--adefossez--HTDemucs", TORCH_HUB / "checkpoints" / "955717e8-8726e21a.th"],
    "LaMa big-lama": [TORCH_HUB / "checkpoints" / "big-lama.pt"],
    "EasyOCR detector": [HOME / ".EasyOCR" / "model" / "craft_mlt_25k.pth"],
    "EasyOCR latin": [HOME / ".EasyOCR" / "model" / "latin_g2.pth"],
    "EasyOCR english": [HOME / ".EasyOCR" / "model" / "english_g2.pth"],
}
LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def sh(cmd: list, **kw) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, **kw)


def which(name: str) -> str | None:
    p = shutil.which(name)
    if not p and name == "uv":
        g = list((HOME / "AppData/Local/Microsoft/WinGet/Packages").glob("astral-sh.uv_*/uv.exe"))
        p = str(g[0]) if g else None
    return p


def system_tools() -> tuple[dict, list[str]]:
    found, missing = {}, []
    for name, args in (("ffmpeg", ["-version"]), ("ffprobe", ["-version"]), ("git", ["--version"]),
                       ("node", ["--version"]), ("uv", ["--version"])):
        p = which(name)
        if not p:
            missing.append(name)
            continue
        out = (sh([p, *args]).stdout or "").splitlines()
        found[name] = out[0][:80] if out else p
    if "node" in found:
        m = re.search(r"v(\d+)", found["node"])
        if not m or int(m.group(1)) < VERSIONS["node_min"]:
            missing.append("node")
            found["node"] += f" (< {VERSIONS['node_min']})"
    found["python"] = sys.version.split()[0]
    if sys.version_info < (3, 10):
        missing.append("python")
    return found, missing


def gpu() -> dict:
    p = shutil.which("nvidia-smi")
    if not p:
        return {}
    r = sh([p, "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"])
    if r.returncode != 0 or not r.stdout.strip():
        return {}
    name, cc, drv, mem = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    return {"name": name, "compute_cap": float(cc), "driver": drv, "memory": mem}


def torch_index(g: dict) -> str:
    """CUDA wheel channel for torch 2.8: cu128 (needed for Blackwell sm_120; driver >= 570), else cu126, else cpu."""
    if not g:
        return "cpu"
    major = int(g["driver"].split(".")[0])
    if major >= 570:
        return "cu128"
    if g["compute_cap"] >= 12.0:
        return "cpu"  # RTX 50-series on an old driver: torch cu126 can't run it -> update the driver for GPU speed
    return "cu126" if major >= 560 else "cpu"


def venv_py(d: Path) -> Path:
    return d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


PROBE = r"""
import json, importlib.metadata as m, sys
names = json.loads(sys.argv[1]); out = {}
for n in names:
    try: out[n] = m.version(n)
    except Exception: out[n] = None
print(json.dumps(out))
"""


def satisfies(py: Path, pins: dict) -> tuple[bool, dict]:
    if not py.exists():
        return False, {}
    r = sh([py, "-c", PROBE, json.dumps(list(pins))])
    try:
        have = json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return False, {}
    ok = all(have.get(n) and (v is None or have[n].split("+")[0] == v) for n, v in pins.items())
    return ok, have


GPU_TEST = r"""
import json, torch
r = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda": torch.cuda.is_available()}
if r["cuda"]:
    try:
        a = torch.randn(512, 512, device="cuda"); b = (a @ a).sum().item(); torch.cuda.synchronize()
        r["gpu_op"] = "ok"; r["device"] = torch.cuda.get_device_name(0)
    except Exception as e:
        r["gpu_op"] = f"FAILED {type(e).__name__}: {e}"[:200]
print(json.dumps(r))
"""


def gpu_check(py: Path) -> dict:
    r = sh([py, "-c", GPU_TEST], timeout=300)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"error": (r.stderr or r.stdout)[-300:]}


def build_venv(role: str, uv: str | None, index: str) -> Path:
    d = CACHE / f"{role}-venv"
    py = venv_py(d)
    print(f"building {d} ...", flush=True)
    if uv:
        r = sh([uv, "venv", "--python", "3.11" if role != "tools" else "3.12", str(d)])
        if r.returncode != 0:
            raise SystemExit(f"uv venv failed: {r.stderr[-500:]}")
        pip = [uv, "pip", "install", "--python", str(py)]
    else:
        r = sh([sys.executable, "-m", "venv", str(d)])
        if r.returncode != 0:
            raise SystemExit(f"venv failed: {r.stderr[-500:]}")
        pip = [str(py), "-m", "pip", "install"]
    if role in ("vision", "asr"):
        tv = {"torch": VERSIONS["torch"], "torchaudio": VERSIONS["torch"], "torchvision": "0.23.0"}
        r = sh([*pip, *[f"{k}=={v}" for k, v in tv.items()], "--index-url", f"https://download.pytorch.org/whl/{index}"])
        if r.returncode != 0:
            raise SystemExit(f"torch install failed: {r.stderr[-800:]}")
    r = sh([*pip, "-r", str(REQ / f"{role}.txt")])
    if r.returncode != 0:
        raise SystemExit(f"{role} requirements failed: {r.stderr[-800:]}")
    if role == "vision":
        r = sh([*pip, "--no-deps", "-r", str(REQ / "vision-nodeps.txt")])
        if r.returncode != 0:
            raise SystemExit(f"vision no-deps install failed: {r.stderr[-800:]}")
    return py


def models_present() -> dict:
    return {k: any(Path(p).exists() for p in ps) for k, ps in MODELS.items()}


def download_models(envs: dict) -> None:
    v, a = envs["vision"], envs["asr"]
    steps = [
        ("LaMa", v, f"from torch.hub import download_url_to_file, get_dir; import os; p=os.path.join(get_dir(),'checkpoints','big-lama.pt'); os.makedirs(os.path.dirname(p), exist_ok=True); os.path.exists(p) or download_url_to_file('{LAMA_URL}', p)"),
        ("EasyOCR", v, "import easyocr; easyocr.Reader(['de','en'], gpu=False, verbose=False)"),
        ("Demucs", v, "from demucs.pretrained import get_model; get_model('htdemucs')"),
        ("WhisperX large-v3", a, "import whisperx; whisperx.load_model('large-v3', 'cpu', compute_type='int8')"),
    ]
    for name, py, code in steps:
        print(f"model: {name} ...", flush=True)
        r = sh([py, "-c", code], timeout=3600)
        print("  ok" if r.returncode == 0 else f"  FAILED: {(r.stderr or r.stdout)[-400:]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="read-only check, downloads nothing")
    ap.add_argument("--rebuild", choices=list(ROLES), action="append", default=[])
    a = ap.parse_args()
    problems = []
    found, missing = system_tools()
    print("system tools:", json.dumps(found))
    for m in missing:
        problems.append(f"missing {m}: {WINGET[m]}")
    g = gpu()
    index = torch_index(g)
    print(f"GPU: {g.get('name', 'none')} (compute {g.get('compute_cap')}, driver {g.get('driver')}) -> torch channel {index}")
    envs, reused = {}, {}
    for role, spec in ROLES.items():
        own = venv_py(CACHE / f"{role}-venv")
        cands = [own] + [venv_py(d) for d in spec["reuse"]]
        chosen = None
        if role not in a.rebuild:
            for py in cands:
                ok, have = satisfies(py, spec["pins"])
                if ok:
                    chosen = py
                    reused[role] = str(py) if py != own else "own"
                    break
        if not chosen:
            if a.check:
                problems.append(f"venv {role}: none satisfies {spec['pins']} -> run setup.py (no --check)")
                continue
            uv = which("uv")
            chosen = build_venv(role, uv, index)
            reused[role] = "built"
        envs[role] = str(chosen)
        print(f"venv {role}: {chosen} ({reused[role]})")
    for role in ("vision", "asr"):
        if role in envs:
            gc = gpu_check(Path(envs[role]))
            print(f"torch [{role}]: {json.dumps(gc)}")
            if g and gc.get("gpu_op") != "ok":
                problems.append(f"GPU op failed in {role} venv (falls back to CPU): {gc}")
    r = sh([*HF, "--version"], timeout=600)
    hfv = (r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr).strip() else ""
    print(f"HyperFrames: pinned {HF_PIN}, npx reports {hfv!r}")
    if HF_PIN not in hfv:
        problems.append(f"HyperFrames {HF_PIN} not runnable via npx ({hfv!r})")
    if not a.check and envs.get("vision") and envs.get("asr"):
        missing_models = [k for k, ok in models_present().items() if not ok]
        if missing_models:
            download_models(envs)
    mp = models_present()
    print("models:", json.dumps(mp))
    problems += [f"model missing: {k} -> run setup.py (no --check)" for k, ok in mp.items() if not ok]
    fonts = sorted(p.name for p in FONTS_DIR.glob("*.ttf"))
    print(f"bundled fonts: {fonts}")
    gsap = (SKILL / "scripts" / "render_text" / "gsap.min.js").exists()
    if not gsap or len(fonts) < 5:
        problems.append("bundled fonts / gsap.min.js missing from scripts/render_text")
    r = sh(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x240:d=1:r=30", "-c:v", "libx264", "-f", "null", "-"])
    if r.returncode != 0:
        problems.append("ffmpeg can't encode H.264 (libx264)")
    if envs:
        CACHE.mkdir(parents=True, exist_ok=True)
        ENVS_FILE.write_text(json.dumps({**envs, "reused": reused, "torch_channel": index, "gpu": g,
                                         "checked": f"{dt.datetime.now():%Y-%m-%d %H:%M}"}, indent=1), encoding="utf-8")
        print(f"wrote {ENVS_FILE}")
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  -", p)
        return 1
    print("self-check OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
