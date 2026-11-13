"""ElevenLabs REST helpers (stdlib only). The key is read inside the process by common.elevenlabs_key() (from
--env, or the job's state.json `env` path) and only ever sent in the xi-api-key header; never printed or logged,
and masked in error messages.

Usage:
  python ${CLAUDE_SKILL_DIR}/scripts/eleven.py check --env <.env>   # free read-only key check (exit 3 = rejected)
  python ${CLAUDE_SKILL_DIR}/scripts/eleven.py account [--job <folder>]     # subscription / character budget
  python ${CLAUDE_SKILL_DIR}/scripts/eleven.py models  [--job <folder>]
  python ${CLAUDE_SKILL_DIR}/scripts/eleven.py voices  [--job <folder>] [--gender male] [--lang en]
  python ${CLAUDE_SKILL_DIR}/scripts/eleven.py library --lang ru [--top 15]          # Voice Library, ranked for native narration
  python ${CLAUDE_SKILL_DIR}/scripts/eleven.py add --voice <library voice id>        # add a library voice to the account
Library: tts_with_timestamps(job, voice_id, text, model_id, settings, previous_text, next_text, ...)
"""
from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import elevenlabs_key, job_paths, mask_secret  # noqa: E402

ENV_OVERRIDE: dict = {"path": None}

API = "https://api.elevenlabs.io"


class ElevenError(RuntimeError):
    def __init__(self, status: int, body: str):
        body = mask_secret(body)
        super().__init__(f"HTTP {status}: {body[:600]}")
        self.status, self.body = status, body


def call(job: dict, method: str, path: str, body: dict | None = None, query: str = "", timeout: int = 120) -> dict:
    url = API + path + (("?" + query) if query else "")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("xi-api-key", elevenlabs_key(job, ENV_OVERRIDE["path"]))
    req.add_header("accept", "application/json")
    if data is not None:
        req.add_header("content-type", "application/json")
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            txt = e.read().decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(3 * (attempt + 1))
                continue
            raise ElevenError(e.code, txt) from None
    raise RuntimeError("unreachable")


def tts_with_timestamps(job: dict, voice_id: str, text: str, model_id: str, settings: dict,
                        previous_text: str | None = None, next_text: str | None = None,
                        output_format: str = "pcm_44100", language_code: str | None = None,
                        seed: int | None = None) -> tuple[bytes, dict]:
    """POST /v1/text-to-speech/{voice}/with-timestamps -> (audio bytes, alignment dict)."""
    body = {"text": text, "model_id": model_id, "voice_settings": settings}
    if previous_text:
        body["previous_text"] = previous_text
    if next_text:
        body["next_text"] = next_text
    if language_code:
        body["language_code"] = language_code
    if seed is not None:
        body["seed"] = seed
    d = call(job, "POST", f"/v1/text-to-speech/{voice_id}/with-timestamps", body, query=f"output_format={output_format}")
    return base64.b64decode(d["audio_base64"]), (d.get("normalized_alignment") or d.get("alignment") or {})


def library_search(job: dict, language: str | None = None, gender: str | None = "male", search: str | None = None,
                   use_cases: list[str] | None = None, pages: int = 3, page_size: int = 100) -> list[dict]:
    """GET /v1/shared-voices (Voice Library). Voices with custom credit rates are excluded server-side
    (include_custom_rates=false); callers still check `rate` (credit multiplier) themselves."""
    out = []
    for page in range(pages):
        q = [f"page_size={page_size}", f"page={page}", "include_custom_rates=false"]
        if language:
            q.append(f"language={language}")
        if gender:
            q.append(f"gender={gender}")
        if search:
            q.append("search=" + urllib.parse.quote(search))
        for uc in use_cases or []:
            q.append(f"use_cases={uc}")
        d = call(job, "GET", "/v1/shared-voices", query="&".join(q))
        out += d.get("voices", [])
        if not d.get("has_more"):
            break
    return out


def native_voice_score(v: dict, lang: str, gender: str | None = "male", age: str | None = None) -> float:
    """Rank library voices for narration in `lang`: native (primary language), the source speaker's gender (and age
    when known), narrative/informative or conversational use case, multiplier 1, widely used. -1 = unusable."""
    if (v.get("language") or "") != lang.split("-")[0] or (gender and (v.get("gender") or "") != gender):
        return -1
    if v.get("rate") not in (None, 1, 1.0):
        return -1
    if (v.get("age") or "") not in ("young", "middle_aged", "middle aged", ""):
        return -1
    uc = (v.get("use_case") or "").lower()
    s = {"narrative_story": 3, "informative_educational": 3, "narration": 3, "conversational": 2,
         "social_media": 1, "advertisement": 0.5}.get(uc, 0)
    s += min(3.0, (v.get("cloned_by_count") or 0) / 2000)
    s += min(2.0, (v.get("usage_character_count_1y") or 0) / 5e7)
    if (v.get("age") or "") in ("middle_aged", "middle aged"):
        s += 0.5
    if age and (v.get("age") or "").replace(" ", "_") == age:
        s += 1.0
    if v.get("live_moderation_enabled"):
        s -= 1
    return round(s, 2)


def add_library_voice(job: dict, voice_id: str, name: str | None = None) -> dict:
    """Add a Voice Library voice to the account (no-op when it's already there). Returns its library record."""
    mine = {v["voice_id"] for v in call(job, "GET", "/v1/voices").get("voices", [])}
    rec = next((v for v in library_search(job, gender=None, search=voice_id, pages=1) if v["voice_id"] == voice_id), None)
    if rec is None:
        raise SystemExit(f"voice {voice_id} not found in the Voice Library")
    if voice_id not in mine:
        call(job, "POST", f"/v1/voices/add/{rec['public_owner_id']}/{voice_id}", {"new_name": name or rec["name"]})
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "account", "models", "voices", "library", "add"])
    ap.add_argument("--job", default=None)
    ap.add_argument("--env", default=None, help=".env path (default: the job's)")
    ap.add_argument("--gender", default=None)
    ap.add_argument("--lang", default=None)
    ap.add_argument("--voice", default=None, help="add: library voice id")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    ENV_OVERRIDE["path"] = a.env
    job = job_paths(a.job, create=False) if a.job else None
    if a.what == "check":
        try:
            s = call(job, "GET", "/v1/user/subscription")
        except ElevenError as e:
            print(f"key REJECTED ({e.status}): {e}")
            raise SystemExit(3)
        left = (s.get("character_limit") or 0) - (s.get("character_count") or 0)
        print(json.dumps({"key": "ok", "tier": s.get("tier"), "status": s.get("status"),
                          "credits_used": s.get("character_count"), "credits_limit": s.get("character_limit"),
                          "credits_left": left}, indent=1))
        return
    if a.what == "library":
        vs = library_search(job, language=a.lang, gender=a.gender or "male")
        vs = sorted(vs, key=lambda v: -native_voice_score(v, a.lang, a.gender or "male"))
        for v in vs[:a.top]:
            ver = ",".join(sorted({f"{x.get('language')}-{x.get('accent') or ''}" for x in v.get("verified_languages") or []}))
            print(f"{native_voice_score(v, a.lang, a.gender or 'male'):5} {v['voice_id']} {v['name'][:40]:40} {v.get('language')}/{v.get('accent')} "
                  f"{v.get('age')} {v.get('use_case')} cat={v.get('category')} rate={v.get('rate')} clones={v.get('cloned_by_count')} "
                  f"use1y={v.get('usage_character_count_1y')} mod={v.get('live_moderation_enabled')} | {ver[:80]} | "
                  f"{(v.get('description') or '')[:120]}")
        return
    if a.what == "add":
        rec = add_library_voice(job, a.voice)
        print(json.dumps({k: rec.get(k) for k in ("voice_id", "name", "language", "accent", "gender", "age", "use_case",
                                                  "category", "rate")}, ensure_ascii=False))
        return
    if a.what == "account":
        s = call(job, "GET", "/v1/user/subscription")
        print(json.dumps({k: s.get(k) for k in ("tier", "status", "character_count", "character_limit",
                                                 "next_character_count_reset_unix", "can_use_instant_voice_cloning",
                                                 "voice_slots_used", "max_voice_add_edits")}, indent=1))
    elif a.what == "models":
        for m in call(job, "GET", "/v1/models"):
            langs = [l.get("language_id") for l in m.get("languages", [])]
            print(f"{m['model_id']:32} tts={m.get('can_do_text_to_speech')} en={'en' in langs} nlang={len(langs)} "
                  f"maxchars={m.get('maximum_text_length_per_request')} cost={m.get('model_rates', {}).get('character_cost_multiplier')} "
                  f"| {m.get('name')} | {(m.get('description') or '')[:110]}")
    else:
        vs = call(job, "GET", "/v1/voices").get("voices", [])
        for v in vs:
            lab = v.get("labels") or {}
            if a.gender and lab.get("gender") != a.gender:
                continue
            print(f"{v['voice_id']} {v['name'][:28]:28} cat={v.get('category')} {json.dumps(lab, ensure_ascii=False)} "
                  f"| {(v.get('description') or '')[:90]}")


if __name__ == "__main__":
    main()
