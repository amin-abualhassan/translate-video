"""translate-video orchestrator: stages, state.json, resume, guards, dry run.

  start  <video-file-or-url> <language> [env=<.env>] [voice=<id|auto>] [model=<id|auto>] [out=<folder>]
         [name=<short-name>] [cap=<credits>] [notes="dialect / style"] [--dry-run]
  resume [--job J] [--lang L] [--dry-run]   continue from state.json (skips finished stages)
  status [--job J]                          one line per stage
  lines  [--job J]                          the source transcript, one timed line per segment (compact)
  redo   <stage> --job J [--lang L] [-- extra args for the stage script]   re-run one stage
  done   <inventory|review_voice|review_qa> --job J [--lang L]             the model marks its step finished
  rename --job J --name <short-name>        rename the job folder (updates the cache index)
  import-legacy --from <old job> --to <new job> --lang en[,ar,...] --name <name>   link a tools/translate job

Stages. Shared per source (cached by content hash, reused by every language):
  ingest transcribe separate ocr [inventory]* track clean clean_check
Per language:
  [translate]* check budget pick voice [review_voice]* mix overlay composite qa [review_qa]* docs report
* = done by the model in-session; resume stops there with instructions (exit 3) and continues once the files are
valid (translate, inventory) or `done` is called (reviews). Exit codes: 0 finished, 2 blocker, 3 waiting for the
model, 4 needs the user's decision (credit cap).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CONFIG_ENV, INDEX_FILE, SCRIPTS, SKILL, base_lang, decide, find_env, free_disk_gb,  # noqa: E402
                    index_lookup, index_put, is_rtl, job_paths, load_json, load_state, mark, parse_lang, save_json,
                    save_state, script_of_lang, sha256_file, stage_rec, unmark, variant_paths)

SHARED = ["ingest", "transcribe", "separate", "ocr", "inventory", "track", "clean", "clean_check"]
LANG = ["translate", "check", "budget", "pick", "voice", "review_voice", "mix", "overlay", "composite", "qa",
        "review_qa", "docs", "report"]
MODEL_STAGES = {"inventory", "translate", "review_voice", "review_qa"}
HEAVY = {"transcribe", "separate", "ocr", "track", "clean", "overlay", "qa"}
PAID = {"pick", "voice"}
SHOOTOUT = ["eleven_v4", "eleven_v3", "eleven_multilingual_v2", "eleven_turbo_v2_5"]  # quality rank (tie-break)
NO_LANGUAGE_CODE = {"eleven_multilingual_v2"}
FALLBACK_MODEL = "eleven_multilingual_v2"
DEFAULT_CAP = 10000
REF = SKILL / "reference"


# files each stage writes (used to drop links to an imported job's files before a stage is re-run)
OUTPUTS = {"ingest": ["source", "work/probe.json"], "transcribe": ["work/asr_src", "work/audio_src.wav"],
           "separate": ["work/stems"], "ocr": ["work/ocr_src.json", "work/ocr_tracks.json", "work/ocr_tracks.txt",
                                               "work/contact"],
           "track": ["work/tracks.json"], "clean": ["work/clean.mp4", "work/clean_chunks", "work/clean_masks.json",
                                                    "work/tracks_clean.json"],
           "pick": ["choice.json", "modeltest"], "voice": ["tts", "voice.wav", "words.json"],
           "mix": ["mix.wav", "mix.json"], "overlay": ["hf_overlay", "overlay.mov", "overlay_layout.json"]}


def py(script: str, *args, check: bool = True) -> int:
    r = subprocess.run([sys.executable, str(SCRIPTS / script), *[str(x) for x in args]],
                       env=dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
    if check and r.returncode != 0:
        raise SystemExit(f"stage failed ({r.returncode}): {script} {' '.join(map(str, args))}")
    return r.returncode


# ---------------------------------------------------------------- argument parsing
def parse_start(tokens: list[str]) -> dict:
    """$ARGUMENTS -> {input, lang, note, env, voice, model, out, name, cap, notes}."""
    if len(tokens) == 1 and " " in tokens[0]:
        tokens = shlex.split(tokens[0], posix=os.name != "nt")
    kv, pos = {}, []
    for t in tokens:
        m = re.match(r"^(env|voice|model|out|name|cap|notes|language|lang)=(.*)$", t, re.I)
        if m:
            kv[m.group(1).lower()] = m.group(2).strip('"').strip("'")
        else:
            pos.append(t.strip('"').strip("'"))
    if not pos:
        raise SystemExit("usage: run.py start <video-file-or-url> <language> [env=...] [voice=...] [out=...]")
    inp = pos[0]
    lang_words = kv.get("language") or kv.get("lang") or " ".join(pos[1:])
    if not lang_words:
        raise SystemExit("no target language given")
    tag, note = parse_lang(lang_words)
    return {"input": inp, "lang": tag.lower(), "lang_tag": tag, "note": note, "env": kv.get("env"),
            "voice": kv.get("voice") or "auto", "model": kv.get("model") or "auto", "out": kv.get("out"),
            "name": kv.get("name"), "cap": int(kv.get("cap") or DEFAULT_CAP), "notes": kv.get("notes", "")}


def is_url(s: str) -> bool:
    return bool(re.match(r"^https?://", s))


def locate_job(p: dict, dry: bool) -> tuple[Path, dict | None, str | None]:
    """-> (job folder, cache hit, sha). Cache: content hash of a local file, or the link seen before."""
    sha = None
    if is_url(p["input"]):
        hit = index_lookup(url=p["input"])
    else:
        f = Path(p["input"])
        if not f.exists():
            raise SystemExit(f"input not found: {f}")
        sha = sha256_file(f)
        hit = index_lookup(sha=sha)
    if hit:
        return Path(hit["job"]), hit, sha
    if p["name"]:
        name = p["name"]
    elif is_url(p["input"]):
        from ingest import slug, url_meta
        meta = url_meta(p["input"]) if not dry else {}
        name = slug(meta.get("title") or meta.get("id") or re.sub(r"\W+", "-", p["input"].rstrip("/").split("/")[-1]))
    else:
        from ingest import slug
        name = slug(Path(p["input"]).stem)
    base = Path(p["out"]) if p["out"] else (Path.cwd() if is_url(p["input"]) else Path(p["input"]).resolve().parent)
    job = base / f"{name}_translation"
    k = 2
    while (job / "state.json").exists():  # same name, different content
        job = base / f"{name}-{k}_translation"
        k += 1
    return job, None, sha


# ---------------------------------------------------------------- language prep / validation
def prep_lang(job: dict, lang: str) -> None:
    """Skeletons for the model: work/<lang>/script.json (tx per segment) and inventory.json (tx per event)."""
    vp = variant_paths(job, lang)
    W = job["work"]
    if not vp["script"].exists():
        segs = load_json(W / "segments.json")["segments"]
        save_json(vp["script"], {"lang": lang, "segments": [{**s, "tx": ""} for s in segs], "verify_equiv": {}})
    if not vp["inventory"].exists():
        inv = load_json(W / "inventory.json")
        inv = {**inv, "events": [{**e, "tx": ""} for e in inv["events"]]}
        save_json(vp["inventory"], inv)


def translate_ready(job: dict, lang: str) -> list[str]:
    vp = variant_paths(job, lang)
    probs = []
    for s in load_json(vp["script"])["segments"]:
        if not (s.get("tx") or "").strip():
            probs.append(s["id"])
    for e in load_json(vp["inventory"])["events"]:
        if not e.get("skip") and not (e.get("tx") or "").strip():
            probs.append(e["id"])
    return probs


def inventory_ready(job: dict) -> list[str]:
    W = job["work"]
    probs = []
    for f in ("segments.json", "inventory.json"):
        if not (W / f).exists():
            probs.append(f"missing work/{f}")
    if probs:
        return probs
    for s in load_json(W / "segments.json")["segments"]:
        for k in ("id", "start", "end_src", "src"):
            if k not in s:
                probs.append(f"segment {s.get('id')}: no {k}")
    inv = load_json(W / "inventory.json")
    for e in inv["events"]:
        for k in ("id", "t0", "t1", "box", "font", "align", "src"):
            if k not in e:
                probs.append(f"event {e.get('id')}: no {k}")
        if e.get("font") not in (inv.get("roles") or {"anton": 1, "it": 1, "serif": 1}):
            probs.append(f"event {e.get('id')}: font role {e.get('font')} not in roles")
    return probs


# ---------------------------------------------------------------- voice + model pick
def speakers_needed(job: dict, lang: str) -> dict:
    """speaker id -> {gender, age}; from the script's `speaker` fields and work/speakers.json."""
    W = job["work"]
    sp = load_json(W / "speakers.json") if (W / "speakers.json").exists() else {"speakers": []}
    info = {s["id"]: {"gender": s.get("gender"), "age": s.get("age")} for s in sp["speakers"]}
    ids = []
    for s in load_json(variant_paths(job, lang)["script"])["segments"]:
        if s.get("speaker") and s["speaker"] not in ids:
            ids.append(s["speaker"])
    if not ids:
        ids = [sp["speakers"][0]["id"]] if sp["speakers"] else ["S1"]
    out = {}
    for i in ids:
        g = (info.get(i) or {}).get("gender")
        out[i] = {"gender": g if g in ("male", "female") else None, "age": (info.get(i) or {}).get("age")}
    return out


def pick(job: dict, lang: str, voice: str, model: str) -> dict:
    """Voice(s) + model -> work/<lang>/choice.json. voice=auto: per speaker, the best native Voice Library voice of
    the speaker's gender/age (narration/conversational, no credit multiplier), each speaker a different voice;
    fallback: a stock voice on a multilingual model. model=auto: every account model that supports the language
    voices the first two lines; lowest WhisperX CER wins (ties: stitching accepted, then quality rank)."""
    from eleven import add_library_voice, call, library_search, native_voice_score
    vp = variant_paths(job, lang)
    bl = base_lang(lang)
    ch = load_json(vp["choice"]) if vp["choice"].exists() else {}
    mine = call(job, "GET", "/v1/voices").get("voices", [])
    spk = speakers_needed(job, lang)
    voices, names, used = {}, {}, set()
    for i, (sid, info) in enumerate(spk.items()):
        if voice not in (None, "", "auto") and i == 0:
            known = {v["voice_id"]: v for v in mine}
            rec = known.get(voice) or add_library_voice(job, voice)
            voices[sid], names[sid] = voice, rec["name"]
            used.add(voice)
            decide(job, f"[{lang.upper()}] {sid} voice given: {rec['name']} ({voice})")
            continue
        g = info["gender"]
        cands = library_search(job, language=bl, gender=g)
        cands = sorted((v for v in cands if v["voice_id"] not in used and native_voice_score(v, lang, g, info["age"]) > 0),
                       key=lambda v: -native_voice_score(v, lang, g, info["age"]))
        if cands:
            v = cands[0]
            add_library_voice(job, v["voice_id"])
            voices[sid], names[sid] = v["voice_id"], v["name"]
            decide(job, f"[{lang.upper()}] {sid} ({g or 'gender unclear'}) voice auto: {v['name']} ({v['voice_id']}; "
                        f"{v.get('language')}/{v.get('accent')}, {v.get('age')}, {v.get('use_case')}, rate {v.get('rate')}); "
                        "runners-up: " + ", ".join(f"{x['name']} ({x['voice_id']})" for x in cands[1:4]))
        else:
            stock = [v for v in mine if v.get("category") == "premade" and v["voice_id"] not in used
                     and (not g or (v.get("labels") or {}).get("gender") == g)]
            if not stock:
                raise SystemExit(f"BLOCKER no voice for {sid} ({g}) in {lang}: give voice=<id>")
            v = stock[0]
            voices[sid], names[sid] = v["voice_id"], v["name"] + " (stock)"
            ch["force_model"] = FALLBACK_MODEL
            decide(job, f"[{lang.upper()}] {sid}: no native library voice -> stock {v['name']} ({v['voice_id']}) on "
                        f"{FALLBACK_MODEL}")
        used.add(voices[sid])
    first = next(iter(voices))
    ch.update(voice=voices[first], voice_name=names[first], voices=voices, voice_names=names)
    if ch.get("force_model") and model in (None, "", "auto"):
        model = ch["force_model"]
    if model in (None, "", "auto"):
        sup = {m["model_id"] for m in call(job, "GET", "/v1/models")
               if m.get("can_do_text_to_speech") and bl in [x.get("language_id") for x in m.get("languages", [])]}
        cands = [m for m in SHOOTOUT if m in sup]
        if not cands:
            raise SystemExit(f"BLOCKER no ElevenLabs model on this account supports '{bl}'")
        ids = [s["id"] for s in load_json(vp["script"])["segments"][:2]]
        res = {}
        if len(cands) == 1:
            best = cands[0]
        else:
            for m in cands:
                d = vp["dir"] / "modeltest" / m
                lc = [] if m in NO_LANGUAGE_CODE else ["--language-code", bl]
                py("tts.py", "--job", job["job"], "--lang", lang, "--only", ",".join(ids), "--out-dir", d,
                   "--voice", ch["voice"], "--voices", json.dumps(voices), "--model", m, *lc)
                py("verify_tts.py", "--job", job["job"], "--lang", lang, "--dir", d, "--language", bl)
                ver = load_json(d / "verify.json")
                man = load_json(d / "manifest.json")["clips"]
                res[m] = {"cer": round(sum(ver[i]["cer"] for i in ids) / len(ids), 3),
                          "stitched": all(c.get("stitched", True) for c in man), "dur": round(sum(c["dur"] for c in man), 2)}
            best = min(res, key=lambda m: (res[m]["cer"], not res[m]["stitched"], SHOOTOUT.index(m)))
            decide(job, f"[{lang.upper()}] model auto ({','.join(ids)}, WhisperX round trip): "
                        + "; ".join(f"{m} CER {r['cer']} stitched={r['stitched']} {r['dur']}s" for m, r in res.items())
                        + f" -> {best}")
        ch.update(model=best, language_code=None if best in NO_LANGUAGE_CODE else bl, shootout=res)
    else:
        ch.update(model=model, language_code=None if model in NO_LANGUAGE_CODE else bl)
    save_json(vp["choice"], ch)
    return ch


# ---------------------------------------------------------------- stages
def instructions(stage: str, job: dict, lang: str | None) -> str:
    J = job["job"]
    if stage == "inventory":
        return (f"MODEL STEP inventory: look at {J / 'work/contact'} (sheet_*.jpg), read {J / 'work/ocr_tracks.txt'}, "
                f"{J / 'work/inventory_draft.json'} and the transcript (run.py lines --job \"{J}\"). Write work/segments.json "
                f"and work/inventory.json as in {REF / 'pipeline.md'} (#inventory). Then: run.py resume --job \"{J}\"")
    if stage == "translate":
        st = load_state(job)
        others = [x for x in st["langs"] if x != lang and variant_paths(job, x)["script"].exists()]
        note = st["langs"].get(lang, {}).get("note", "")
        return (f"MODEL STEP translate [{lang}] ({note}): fill `tx` in work/{lang}/script.json (every segment) and "
                f"work/{lang}/inventory.json (every event) from the source text; rules in {REF / 'languages.md'}, "
                f"formats in {REF / 'pipeline.md'} (#translate)."
                + (f" Cross-check existing translations: {', '.join(others)}." if others else "")
                + f" Then: run.py resume --job \"{J}\" --lang {lang}")
    if stage == "review_voice":
        return (f"MODEL STEP review_voice [{lang}]: read the FLAG lines above / work/{lang}/tts/verify.json. Real "
                f"errors: fix the line (or `seed`) in work/{lang}/script.json and run.py redo voice --job \"{J}\" --lang "
                f"{lang} -- --only <ids> (max 2 retries per line). Spelling variants are fine. Then: run.py done "
                f"review_voice --job \"{J}\" --lang {lang}")
    if stage == "review_qa":
        return (f"MODEL STEP review_qa [{lang}]: look at work/{lang}/qa/sheet_*.jpg next to work/contact/, review every "
                f"OCR flag and readability < 60 % in work/{lang}/qa/qa.json. Fix (max 2 passes: edit inventory/script, "
                f"run.py redo overlay|composite|qa ...), then: run.py done review_qa --job \"{J}\" --lang {lang}")
    return ""


def run_shared(job: dict, stage: str, st: dict) -> bool:
    """Run one shared stage. Returns False when the model must act."""
    J = ["--job", job["job"]]
    if stage == "ingest":
        from ingest import ingest
        p = ingest(job, st["source"]["input"])
        mark(job, "ingest", sha256=p["sha256"])
    elif stage == "transcribe":
        py("transcribe.py", "--source", *J)
        asr = load_json(job["work"] / "asr_src" / "words.json")
        lang = asr["meta"]["language"]
        s2 = load_state(job)
        s2["source_lang"] = lang
        save_state(job, s2)
        probe = asr["meta"].get("language_probe", {})
        decide(job, f"source language: {lang} (probe {json.dumps(probe)[:200]}); passed explicitly to alignment")
        mark(job, "transcribe", language=lang)
    elif stage == "separate":
        py("separate.py", *J)
        mark(job, "separate")
    elif stage == "ocr":
        py("text_inventory.py", *J)
        mark(job, "ocr")
    elif stage == "inventory":
        probs = inventory_ready(job)
        if probs:
            print(instructions("inventory", job, None))
            if (job["work"] / "inventory.json").exists() or (job["work"] / "segments.json").exists():
                print("not valid yet: " + "; ".join(probs[:12]))
            return False
        mark(job, "inventory")
    elif stage == "track":
        py("track.py", *J)
        mark(job, "track")
    elif stage == "clean":
        py("inpaint.py", *J)
        if not (job["work"] / "tracks_clean.json").exists():
            py("track.py", *J, "--clean", job["work"] / "clean.mp4")
        mark(job, "clean")
    elif stage == "clean_check":
        py("clean_check.py", *J)
        mark(job, "clean_check")
    return True


def run_lang(job: dict, lang: str, stage: str, st: dict) -> bool:
    J = ["--job", job["job"], "--lang", lang]
    L = st["langs"].setdefault(lang, {})
    vp = variant_paths(job, lang)
    if stage == "translate":
        prep_lang(job, lang)
        probs = translate_ready(job, lang)
        if probs:
            print(instructions("translate", job, lang))
            print(f"missing tx: {', '.join(probs[:20])}{' ...' if len(probs) > 20 else ''}")
            return False
        mark(job, "translate", lang)
    elif stage == "check":
        model = L.get("model") if L.get("model") not in (None, "auto") else None
        rc = py("check_script.py", *J, *(["--model", model] if model else []), check=False)
        if rc != 0:
            print(f"fix work/{lang}/script.json / inventory.json, then resume")
            return False
        chk = load_json(vp["dir"] / "check.json")
        if any(t["action"] == "rephrase" for t in chk["timing"]):
            print(f"MODEL STEP: lines estimated > 1.12x their slot -> rephrase shorter first (see TIMING above), then "
                  f"resume. To voice them anyway: run.py done check --job \"{job['job']}\" --lang {lang}")
            return False
        warn = [b for b in chk.get("boxes", []) if b.startswith("WARN")]
        if warn:
            print("MODEL STEP: on-screen texts need > 10 % shrink: reword or rebalance lines (languages.md#length), "
                  f"then resume. To accept: run.py done check --job \"{job['job']}\" --lang {lang}")
            return False
        mark(job, "check", lang)
    elif stage == "budget":
        from check_script import estimate
        from eleven import ElevenError, call
        model = L.get("model") if L.get("model") not in (None, "auto") else None
        est = estimate(job, lang, model)
        try:
            sub = call(job, "GET", "/v1/user/subscription")
        except ElevenError as e:
            raise SystemExit(f"BLOCKER ElevenLabs key rejected ({e.status}): check the .env")
        left = (sub.get("character_limit") or 0) - (sub.get("character_count") or 0)
        cap = int(L.get("cap") or DEFAULT_CAP)
        print(f"credit estimate [{lang}]: ~{est['total']} ({est['chars']} chars x {est['multiplier']} + shoot-out "
              f"{est['shootout']}); account has {left} left; cap {cap}")
        if est["total"] > cap:
            print(f"NEEDS USER: estimate {est['total']} > cap {cap} credits. Ask; to approve: run.py resume --job "
                  f"\"{job['job']}\" --lang {lang} --cap {est['total'] + 500}")
            raise SystemExit(4)
        if est["total"] > left:
            raise SystemExit(f"BLOCKER ElevenLabs: ~{est['total']} credits needed, {left} left on the account")
        decide(job, f"[{lang.upper()}] credit estimate ~{est['total']} (cap {cap}, account left {left})")
        mark(job, "budget", lang, **est, account_left=left)
    elif stage == "pick":
        ch = pick(job, lang, L.get("voice", "auto"), L.get("model", "auto"))
        print(f"voice {ch.get('voice_names') or ch.get('voice_name')}, model {ch.get('model')}")
        mark(job, "pick", lang, voice=ch["voice"], model=ch["model"])
    elif stage == "voice":
        ch = load_json(vp["choice"])
        lc = ["--language-code", ch["language_code"]] if ch.get("language_code") else []
        py("tts.py", *J, "--voice", ch["voice"], "--voices", json.dumps(ch.get("voices") or {}), "--model", ch["model"],
           *lc, "--tempo-fallback", "--reuse-unchanged")
        py("verify_tts.py", *J)
        py("assemble_voice.py", *J)
        mark(job, "voice", lang)
    elif stage == "review_voice":
        ver = load_json(vp["tts"] / "verify.json") if (vp["tts"] / "verify.json").exists() else {}
        bad = [k for k, v in ver.items() if not v.get("ok")]
        man = load_json(vp["tts"] / "manifest.json")["clips"]
        over = [c["id"] for c in man if c.get("over", 0) > 0.04]
        if not bad and not over:
            mark(job, "review_voice", lang, auto=True)
            return True
        print(f"voice flags [{lang}]: round-trip diffs {bad}; still over their slot {over}")
        print(instructions("review_voice", job, lang))
        return False
    elif stage == "mix":
        py("mix.py", *J)
        mark(job, "mix", lang)
    elif stage == "overlay":
        if not (job["work"] / "tracks_clean.json").exists() and (job["work"] / "clean.mp4").exists():
            py("track.py", "--job", job["job"], "--clean", job["work"] / "clean.mp4")
        py("render_text/overlay.py", *J, "--render")
        mark(job, "overlay", lang)
    elif stage == "composite":
        name = load_state(job).get("name") or job["job"].name.removesuffix("_translation")
        py("composite.py", *J, "--name", name, "--force")  # state says not done: (re)render
        mark(job, "composite", lang, output=str(job["output"] / f"{name}_{vp['tag']}.mp4"))
    elif stage == "qa":
        out = stage_rec(load_state(job), "composite", lang)["output"]
        rc = py("qa.py", *J, "--video", out, check=False)
        if rc not in (0, 5):
            raise SystemExit(f"stage failed ({rc}): qa.py")
        mark(job, "qa", lang, hard_checks_passed=rc == 0)
        if rc == 5:
            print("QA hard checks failed: fix before review (see FAILED above), then run.py redo <stage>")
            return False
    elif stage == "review_qa":
        print(instructions("review_qa", job, lang))
        return False
    elif stage == "docs":
        others = [x for x in st["langs"] if x != lang and variant_paths(job, x)["script"].exists()]
        py("docs.py", *J, *(["--cross", others[0]] if others else []))
        mark(job, "docs", lang)
    elif stage == "report":
        report(job, lang, final=True)
        mark(job, "report", lang)
    return True


def report(job: dict, lang: str, final: bool = False) -> dict:
    st = load_state(job)
    vp = variant_paths(job, lang)
    ch = load_json(vp["choice"]) if vp["choice"].exists() else {}
    cred = load_json(vp["tts"] / "credits.json") if (vp["tts"] / "credits.json").exists() else {}
    test = 0.0
    for d in (vp["dir"] / "modeltest").glob("*/credits.json"):
        test += load_json(d).get("calls_chars", 0)
    lay = load_json(vp["layout"]) if vp["layout"].exists() else {}
    swaps = {r: f"{f.get('swapped_from')} -> {f['family']}" for r, f in (lay.get("fonts") or {}).items() if f.get("swap")}
    qa = load_json(vp["qa"] / "qa.json") if (vp["qa"] / "qa.json").exists() else {}
    comp = stage_rec(st, "composite", lang) or {}
    rep = {"output": comp.get("output"), "voice": ch.get("voice_names") or ch.get("voice_name"),
           "voice_ids": ch.get("voices") or ch.get("voice"), "model": ch.get("model"),
           "credits": round(cred.get("calls_chars", 0) + test, 1), "credits_model_test": round(test, 1),
           "font_swaps": swaps, "loudness": qa.get("loudness"), "checks": qa.get("checks"),
           "ocr_flags": len(qa.get("ocr_flags", [])), "script": str(vp["md"]), "decisions": str(job["decisions"])}
    save_json(vp["dir"] / "report.json", rep)
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    if final and vp["overlay"].exists() and not os.path.islink(vp["overlay"]):
        try:
            if os.stat(vp["overlay"]).st_nlink == 1:
                vp["overlay"].unlink()
                decide(job, f"[{lang.upper()}] done; deleted work/{lang}/overlay.mov (ProRes intermediate)")
        except OSError:
            pass
    return rep


def resume(job: dict, langs: list[str] | None, dry: bool = False) -> int:
    st = load_state(job)
    if dry:
        plan(job, st, langs)
        return 0
    for stage in SHARED:
        if stage_rec(load_state(job), stage):
            continue
        print(f"=== {stage} ===", flush=True)
        if not run_shared(job, stage, load_state(job)):
            return 3
    for lang in langs or [x for x in st["langs"]]:
        for stage in LANG:
            st = load_state(job)
            if stage_rec(st, stage, lang):
                continue
            print(f"=== [{lang}] {stage} ===", flush=True)
            if not run_lang(job, lang, stage, st):
                return 3
    print("finished")
    return 0


def plan(job: dict, st: dict, langs: list[str] | None) -> None:
    for stage in SHARED:
        r = stage_rec(st, stage)
        print(f"  {'done ' if r else 'todo '} {stage}{' (model)' if stage in MODEL_STAGES else ''}"
              f"{' (heavy)' if stage in HEAVY and not r else ''}")
    for lang in langs or list(st["langs"]):
        for stage in LANG:
            r = stage_rec(st, stage, lang)
            tag = " (model)" if stage in MODEL_STAGES else (" (paid)" if stage in PAID else "")
            print(f"  {'done ' if r else 'todo '} [{lang}] {stage}{tag}{' (heavy)' if stage in HEAVY and not r else ''}")


# ---------------------------------------------------------------- commands
def cmd_start(a) -> int:
    p = parse_start(a.args)
    env, searched = find_env(p["env"], None if is_url(p["input"]) else p["input"])
    job_dir, hit, sha = locate_job(p, a.dry_run)
    print("parsed:", json.dumps({k: v for k, v in p.items()}, ensure_ascii=False))
    print(f"language: {p['lang_tag']} (base {base_lang(p['lang'])}, script {script_of_lang(p['lang'])}"
          f"{', right-to-left' if is_rtl(p['lang']) else ''})")
    print(f".env: {env if env else 'NOT FOUND'} (searched: {', '.join(map(str, searched))})")
    print(f"job: {job_dir}" + (" (cache hit: same source content)" if hit else " (new)"))
    if a.dry_run:
        print(f"cache: index {INDEX_FILE} -> {'hit ' + hit['job'] if hit else 'miss'}")
        if hit:
            job = job_paths(job_dir, create=False)
            st = load_state(job)
            reuse = [s for s in SHARED if stage_rec(st, s)]
            print(f"reused from cache: {', '.join(reuse) or 'nothing yet'}")
            done_langs = {x: [s for s in LANG if stage_rec(st, s, x)] for x in st["langs"]}
            print(f"languages in this job: {json.dumps(done_langs)}")
            st.setdefault("langs", {}).setdefault(p["lang"], {})
            print("planned stages:")
            plan(job, st, [p["lang"]])
            from check_script import estimate
            est = estimate(job, p["lang"], None if p["model"] == "auto" else p["model"])
            print(f"credit estimate [{p['lang']}]: ~{est['total']} credits ({est['basis']}; {est['chars']} chars x "
                  f"{est['multiplier']} + model shoot-out {est['shootout']}); cap {p['cap']}"
                  f"{' -> WOULD STOP AND ASK' if est['total'] > p['cap'] else ''}")
        else:
            print("planned stages: all shared stages, then the language stages:")
            print("  " + " ".join(SHARED) + " | " + " ".join(LANG))
            print(f"credit estimate: after transcription (≈ transcript characters x 1.15 x model multiplier); cap {p['cap']}")
        print(f"free disk at the job: {free_disk_gb(job_dir):.1f} GB (stops if < 15 GB would remain)")
        print("dry run: nothing created, nothing downloaded, no paid or heavy step")
        return 0
    if not env:
        raise SystemExit("BLOCKER no .env with `elevenlabs=` or `ELEVENLABS_API_KEY=` (searched: "
                         + ", ".join(map(str, searched)) + f"). Put it next to the video or in {CONFIG_ENV}")
    job = job_paths(job_dir)
    st = load_state(job)
    st.setdefault("source", {"input": p["input"]})
    st.setdefault("name", job_dir.name.removesuffix("_translation"))
    st["env"] = str(env.resolve())
    L = st["langs"].setdefault(p["lang"], {})
    L.update(note=p["note"], voice=p["voice"], model=p["model"], cap=p["cap"], notes=p["notes"])
    save_state(job, st)
    if sha and not hit:
        index_put(sha, job["job"], st["name"])
    return resume(job, [p["lang"]])


def link(src: Path, dst: Path) -> None:
    """Hard link a file or junction a folder (no copy). Skips missing sources."""
    if not src.exists() or dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True, capture_output=True)
    else:
        os.link(src, dst)


def detach(job: dict, lang: str | None, stage: str) -> None:
    """Before re-running a stage of an imported job, drop the links to the old job's files that this stage and the
    later ones write (the links only, never the old files)."""
    st = load_state(job)
    imp = set(st.get("imported", {}).get(lang or "_shared", []))
    order = LANG if lang else SHARED
    rels = [r for s in order[order.index(stage):] for r in OUTPUTS.get(s, [])]
    rels = [f"work/{lang}/{r}" if lang else r for r in rels]
    for rel in rels:
        if rel not in imp:
            continue
        p = job["job"] / rel
        if os.path.isjunction(p):
            os.rmdir(p)
        elif p.exists() and p.is_file() and os.stat(p).st_nlink > 1:
            p.unlink()


def cmd_import(a) -> int:
    """Link a tools/translate job (layout: work/ = shared + English; work/<lang>/ = other languages)."""
    old, new = Path(a.from_), Path(a.to)
    if (new / "state.json").exists():
        raise SystemExit(f"{new} already has a state.json")
    job = job_paths(new)
    ow = old / "work"
    vids = sorted((p for p in (old / "source").iterdir() if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv")),
                  key=lambda p: p.stat().st_size)
    src = vids[-1]
    imported = {"_shared": []}
    for f in (old / "source").iterdir():
        link(f, job["source"] / f.name)
    for rel in ("probe.json", "audio_src.wav", "asr_src", "stems", "contact", "ocr_src.json", "ocr_tracks.json",
                "ocr_tracks.txt", "tracks.json", "tracks_clean.json", "clean.mp4", "clean_masks.json", "clean_chunks"):
        link(ow / rel, job["work"] / rel)
        imported["_shared"].append(f"work/{rel}")
    probe = load_json(ow / "probe.json")
    sc_en = load_json(ow / "script_en.json")
    save_json(job["work"] / "segments.json", {"segments": [
        {k: v for k, v in {"id": s["id"], "start": s["start"], "end_src": s.get("end_de"), "src": s.get("de"),
                           "caption": s.get("caption"), "speaker": s.get("speaker")}.items() if v is not None}
        for s in sc_en["segments"]]})
    inv = load_json(ow / "inventory.json")
    W = probe["width"]
    keep = {"patterns": [r"^li[cg]h?t\s*v?erse$", r"^lichtverse[-_ .]*verlag[_ .]*de$"],
            "regions": [{"t0": 160.5, "t1": 168.5, "box": [220, 540, 860, 820], "why": "photographed book covers"},
                        {"t0": 0, "t1": probe["duration_s"], "box": [0, 0, W, 360], "why": "brand logo area"}],
            "words": ["lichtverse", "verlag", "de", "kataba", "katib", "kitab", "kutub", "maktab", "maktaba", "maktub",
                      "iqd", "aqd", "ktb", "mu", "wei", "et", "al"]}

    def shared_event(e):
        e = {k: v for k, v in e.items() if k not in ("en", "de", "tx")}
        return e

    events = []
    for e in inv["events"]:
        se = shared_event(e)
        se["src"] = e.get("de", "")
        if e["id"] == "e21" and not e.get("size"):
            se["size"] = 45.5  # tools/translate overlay.py hard-coded this size
        if e.get("kind") == "sources":
            se["rect"] = [120, 462, 830]  # hard-coded in tools/translate overlay.py
        events.append(se)
    if not inv.get("sources_html") and a.legacy_overlay:
        import ast  # tools/translate/overlay.py kept the English sources list as a constant
        tree = ast.parse(Path(a.legacy_overlay).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SOURCES_HTML":
                inv["sources_html"] = ast.literal_eval(node.value)
    shared_inv = {k: v for k, v in inv.items() if k not in ("events", "_doc")}
    shared_inv.update(events=events, keep=keep)
    save_json(job["work"] / "inventory.json", shared_inv)
    for lang in a.lang.split(","):
        vp = variant_paths(job, lang)
        imported[lang] = []
        if lang == "en":
            pairs = {"tts": "tts", "voice_en.wav": "voice.wav", "words_en.json": "words.json", "mix_en.wav": "mix.wav",
                     "mix_en.json": "mix.json", "hf_overlay": "hf_overlay", "overlay.mov": "overlay.mov",
                     "overlay_layout.json": "overlay_layout.json"}
            old_inv, old_sc = inv, sc_en
            src_dir = ow
        else:
            src_dir = ow / lang
            pairs = {n: n for n in ("tts", "voice.wav", "words.json", "mix.wav", "mix.json", "hf_overlay", "overlay.mov",
                                    "overlay_layout.json", "choice.json", "modeltest")}
            old_inv, old_sc = load_json(src_dir / "inventory.json"), load_json(src_dir / "script.json")
        for o, n in pairs.items():
            link(src_dir / o, vp["dir"] / n)
            imported[lang].append(f"work/{lang}/{n}")
        txs = {e["id"]: e for e in old_inv["events"]}
        save_json(vp["inventory"], {**shared_inv, "sources_html": old_inv.get("sources_html", inv.get("sources_html")),
                                    "events": [{**e, "tx": txs[e["id"]].get("tx") or txs[e["id"]].get("en"),
                                                **{k: txs[e["id"]][k] for k in ("maxw", "ar_anchor", "ar_scale", "ar_dy")
                                                   if k in txs[e["id"]]}} for e in events]})
        save_json(vp["script"], {"lang": lang, "segments": [
            {**{k: v for k, v in s.items() if k not in ("de", "en", "end_de")}, "end_src": s.get("end_de"),
             "src": s.get("de"), "tx": s.get("tx") or s.get("en")} for s in old_sc["segments"]]})
        if lang == "en":
            save_json(vp["choice"], {"voice": "JBFqnCBsd6RMkjVDRZzb", "voice_name": "George (stock)",
                                     "model": "eleven_multilingual_v2", "language_code": None})
    st = load_state(job)
    st.update(name=a.name, source={"input": probe.get("url") or str(src), "file": (job["source"] / src.name).as_posix(),
                                   "video": (job["source"] / src.name).as_posix(), "sha256": probe["sha256"]},
              source_lang="de", env=str((old / ".env").resolve()) if (old / ".env").exists() else None,
              imported=imported, imported_from=str(old.resolve()))
    for s in SHARED:
        st["stages"][s] = {"done": "imported"}
    for lang in a.lang.split(","):
        st["langs"].setdefault(lang, {"voice": "auto", "model": "auto", "cap": DEFAULT_CAP})["stages"] = {
            s: {"done": "imported"} for s in LANG[:LANG.index("overlay") + 1]}
    save_state(job, st)
    index_put(probe["sha256"], job["job"], a.name, probe.get("url"))
    print(f"imported {old} -> {new} (links only); stages left per language: composite qa review_qa docs report")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start", help="new translation (or a new language for a cached video)")
    s.add_argument("args", nargs="+")
    s.add_argument("--dry-run", action="store_true")
    for name in ("resume", "status", "lines"):
        s = sub.add_parser(name)
        s.add_argument("--job", default=None)
        s.add_argument("--lang", default=None)
        s.add_argument("--cap", type=int, default=None)
        s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("redo")
    s.add_argument("stage")
    s.add_argument("--job", default=None)
    s.add_argument("--lang", default=None)
    s = sub.add_parser("done")
    s.add_argument("stage", choices=sorted(MODEL_STAGES | {"check"}))
    s.add_argument("--job", default=None)
    s.add_argument("--lang", default=None)
    s = sub.add_parser("rename")
    s.add_argument("--job", required=True)
    s.add_argument("--name", required=True)
    s = sub.add_parser("import-legacy")
    s.add_argument("--from", dest="from_", required=True)
    s.add_argument("--to", required=True)
    s.add_argument("--lang", default="en")
    s.add_argument("--name", required=True)
    s.add_argument("--legacy-overlay", default=None, help="old tools/translate/overlay.py (its SOURCES_HTML constant)")
    s = sub.add_parser("report")
    s.add_argument("--job", default=None)
    s.add_argument("--lang", required=True)
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:  # redo <stage> ... -- <args for the stage script>
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    a.extra = extra
    if a.cmd == "start":
        return cmd_start(a)
    if a.cmd == "import-legacy":
        return cmd_import(a)
    job = job_paths(a.job, create=False)
    if a.cmd in ("resume", "status", "lines") and a.lang:
        a.lang = parse_lang(a.lang)[0].lower()
    if a.cmd == "resume":
        if a.cap:
            st = load_state(job)
            st["langs"].setdefault(a.lang, {})["cap"] = a.cap
            save_state(job, st)
            decide(job, f"[{(a.lang or '').upper()}] credit cap raised to {a.cap} (user approved)")
        return resume(job, [a.lang] if a.lang else None, a.dry_run)
    if a.cmd == "status":
        st = load_state(job)
        print(f"job {job['job']} name={st.get('name')} source_lang={st.get('source_lang')}")
        plan(job, st, [a.lang] if a.lang else None)
        return 0
    if a.cmd == "lines":
        asr = load_json(job["work"] / "asr_src" / "words.json")
        for i, s in enumerate(asr["segments"]):
            print(f"{i:3d} {s['start']:7.2f} {s['end']:7.2f}  {s['text'].strip()}")
        return 0
    if a.cmd == "done":
        lang = parse_lang(a.lang)[0].lower() if a.lang else None
        if a.stage == "review_qa":
            st = load_state(job)
            st["langs"][lang]["qa_passes"] = st["langs"][lang].get("qa_passes", 0)
            save_state(job, st)
        mark(job, a.stage, lang, by="model")
        print(f"marked {a.stage} done; continue with: run.py resume --job \"{job['job']}\"" + (f" --lang {lang}" if lang else ""))
        return 0
    if a.cmd == "redo":
        lang = parse_lang(a.lang)[0].lower() if a.lang else None
        detach(job, lang, a.stage)
        extra = [x for x in a.extra if x != "--"]
        if lang:
            st = load_state(job)
            after_qa = bool(stage_rec(st, "qa", lang))
            for s in LANG[LANG.index(a.stage):]:
                unmark(job, s, lang)
            if a.stage == "voice" and extra:
                # targeted re-run, e.g. redo voice --lang fr -- --only s05,s07 (other clips stay; no extra credits)
                vp = variant_paths(job, lang)
                ch = load_json(vp["choice"])
                lc = ["--language-code", ch["language_code"]] if ch.get("language_code") else []
                py("tts.py", "--job", job["job"], "--lang", lang, "--voice", ch["voice"], "--voices",
                   json.dumps(ch.get("voices") or {}), "--model", ch["model"], *lc, "--tempo-fallback",
                   "--reuse-unchanged", *extra)
                only = extra[extra.index("--only") + 1] if "--only" in extra else ""
                py("verify_tts.py", "--job", job["job"], "--lang", lang, *(["--only", only] if only else []))
                py("assemble_voice.py", "--job", job["job"], "--lang", lang)
                mark(job, "voice", lang, redo=" ".join(extra))
            elif extra:
                print(f"note: extra args are only used by `redo voice`; ignored: {extra}")
            if after_qa:
                st = load_state(job)
                st["langs"][lang]["qa_passes"] = st["langs"][lang].get("qa_passes", 0) + 1
                if st["langs"][lang]["qa_passes"] > 2:
                    print("note: fix pass 3+: the skill allows 2 passes; report what is left instead")
                save_state(job, st)
            return resume(job, [lang])
        for s in SHARED[SHARED.index(a.stage):]:
            unmark(job, s)
        return resume(job, None)
    if a.cmd == "rename":
        old = job["job"]
        new = old.parent / f"{a.name}_translation"
        if new.exists():
            raise SystemExit(f"{new} exists")
        os.rename(old, new)
        job = job_paths(new, create=False)
        st = load_state(job)
        st["name"] = a.name
        for k in ("file", "video"):
            if st.get("source", {}).get(k):
                st["source"][k] = st["source"][k].replace(old.as_posix(), new.as_posix())
        save_state(job, st)
        if st.get("source", {}).get("sha256"):
            index_put(st["source"]["sha256"], new, a.name)
        print(f"renamed -> {new}")
        return 0
    if a.cmd == "report":
        report(job, parse_lang(a.lang)[0].lower())
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
