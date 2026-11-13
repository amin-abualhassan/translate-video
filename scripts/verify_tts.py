"""Step 4 verify: re-transcribe every generated clip with WhisperX and compare it to the English script.

Normalises case, punctuation, hyphens and a few number/letter forms, then diffs word sequences.
A clip is flagged when words are missing/extra (or a known-transliteration was heard badly).

Usage: python ${CLAUDE_SKILL_DIR}/scripts/verify_tts.py [--job <folder>] [--only t2,s51]
Writes work/tts/verify.json {id: {expected, heard, ok, diff}} and prints the flagged clips.
"""
from __future__ import annotations

import argparse
import difflib
import re
from pathlib import Path

from common import (hold_heavy, ASR_PY, NO_SPACE_LANGS, SCRIPTS, job_paths, load_json, run, save_json, script_of_lang,
                    variant_paths, whisperx_env)

AR_DIACRITICS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭـ]")


def norm_ar(s: str) -> str:
    s = AR_DIACRITICS.sub("", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ة", "ه").replace("ى", "ي").replace("ؤ", "و").replace("ئ", "ي")
    s = s.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_ltr(s: str) -> str:
    """Russian/French: ё = е (Whisper writes either), typographic apostrophes and no-break spaces unified,
    hyphens split (quatre-vingt-quatorze, во-первых)."""
    s = s.lower().replace("ё", "е").replace("’", "'").replace(" ", " ").replace(" ", " ").replace("́", "")
    return re.sub(r"[-–—«»…]", " ", s)


def cer(exp: str, got: str) -> float:
    """character error rate (Levenshtein / len(expected)) on normalised text without spaces"""
    a, b = exp.replace(" ", ""), got.replace(" ", "")
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)

EQUIV: dict[str, str] = {}  # per job: script.json "verify_equiv" {"spoken form": "canonical"}


def norm(s: str) -> list[str]:
    s = s.lower().replace("’", "'")
    s = re.sub(r"\{[a-z]\}", "", s)
    for k, v in EQUIV.items():
        s = re.sub(rf"(?<![\w-]){re.escape(k)}(?![\w-])", v, s)
    s = re.sub(r"[^\w' ]+", " ", s)
    toks = s.split()
    out = []
    for t in toks:
        out.append(EQUIV.get(t, t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--lang", "--variant", dest="variant", default="en", help="target language tag (work/<lang>/)")
    ap.add_argument("--dir", default=None, help="tts dir with manifest.json (default: the variant's)")
    ap.add_argument("--language", default=None, help="WhisperX language (default: the variant's, en)")
    a = ap.parse_args()
    job = job_paths(a.job)
    hold_heavy("verify_tts")
    vp = variant_paths(job, a.variant)
    tdir = Path(a.dir) if a.dir else vp["tts"]
    lang = a.language or vp["base"]
    sc = load_json(vp["script"]) if vp["script"].exists() else {}
    EQUIV.update({k.lower(): v.lower() for k, v in (sc.get("verify_equiv") or {}).items()})
    man = load_json(tdir / "manifest.json")
    only = set(x for x in a.only.split(",") if x)
    clips = [c for c in man["clips"] if not only or c["id"] in only]
    lst = tdir / "_verify_list.json"
    save_json(lst, [{"id": c["id"], "path": str(tdir / c["file"])} for c in clips])
    outp = tdir / "_verify_out.json"
    r = run([ASR_PY, SCRIPTS / "verify_worker.py", "--list", lst, "--out", outp, "--language", lang],
            env=whisperx_env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit("verify worker failed")
    heard = load_json(outp)
    vpath = tdir / "verify.json"
    ver = load_json(vpath) if vpath.exists() else {}
    bad = []
    for c in clips:
        if script_of_lang(lang) == "arabic":
            exp, got = norm_ar(c["text"]).split(), norm_ar(heard.get(c["id"], "")).split()
        elif lang in NO_SPACE_LANGS:  # compare characters
            exp = [ch for tok in norm(c["text"]) for ch in tok]
            got = [ch for tok in norm(heard.get(c["id"], "")) for ch in tok]
        else:
            exp, got = norm(norm_ltr(c["text"])), norm(norm_ltr(heard.get(c["id"], "")))
        sm = difflib.SequenceMatcher(None, exp, got)
        diff = [f"{op}: {' '.join(exp[i1:i2])} -> {' '.join(got[j1:j2])}" for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal"]
        ok = not diff
        c_er = round(cer(" ".join(exp), " ".join(got)), 3)
        ver[c["id"]] = {"expected": c["text"], "heard": heard.get(c["id"], ""), "ok": ok, "diff": diff, "cer": c_er,
                        "key": c["key"]}
        if not ok:
            bad.append(c["id"])
            print(f"FLAG {c['id']}: cer {c_er} expected '{c['text']}' | heard '{heard.get(c['id'], '')}' | {diff}")
    save_json(vpath, ver)
    mean_cer = sum(ver[c["id"]]["cer"] for c in clips) / max(1, len(clips))
    print(f"verified {len(clips)} clips; flagged {len(bad)}: {bad}; mean CER {mean_cer:.3f}")


if __name__ == "__main__":
    main()
