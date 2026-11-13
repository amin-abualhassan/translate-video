---
name: translate-video
description: "Translate a video (file or Instagram/YouTube/etc. link) fully into another language: dubbed voice via ElevenLabs, all on-screen text and captions replaced in place, same footage and timing. Use when asked to translate, dub or localise a video. Runs locally with ffmpeg, WhisperX, Demucs and HyperFrames; no video editor needed."
argument-hint: "<video-file-or-url> <target-language> [env=<path to .env>] [voice=<voice_id|auto>] [out=<folder>]"
allowed-tools: "Bash(python ${CLAUDE_SKILL_DIR}/scripts/*) Bash(ffmpeg *) Bash(ffprobe *)"
---

# translate-video

Turns one video into the same video in another language: same footage, cuts, length, music and layout. The speech
is dubbed with an ElevenLabs voice (never a clone of the speaker); every on-screen text and caption is removed and
set again in the target language. Everything runs locally except ElevenLabs. The only data sent there is the
translated script text.

`S=${CLAUDE_SKILL_DIR}/scripts`. All commands are `python "$S/<script>" ...` (Windows: `python` is 3.10+; every
script sets `PYTHONUTF8=1` and re-launches itself inside the right venv).

## Inputs

`$ARGUMENTS` = `<video-file-or-url> <target-language> [env=...] [voice=auto|<voice_id>] [model=auto|<model_id>]
[out=<folder>] [name=<short-name>] [cap=<credits>] [notes="dialect, register, style"]`

- Language: a name or code (`French`, `fr`, `Jordanian Arabic`, `ar-JO`). Unknown words go into `notes`.
- `.env`: `env=`, else next to the video, else the current folder, else `%USERPROFILE%\.config\translate-video\.env`.
  The key line can be `elevenlabs=sk_...` or `ELEVENLABS_API_KEY=sk_...`.
- `out=`: the parent of the job folder (default: next to the video, or the current folder for links).

## Rules

- **Secrets:** never print, echo, log or `cat` the `.env`, and never put the key on a command line. Scripts read it
  themselves; pass only the path.
- **Paid steps** (`pick`, `voice`) run only after `check` and `budget`. Budget: stop and ask the user when the
  estimate is over the cap (default 10,000 credits per language, exit 4).
- **One heavy process at a time:** OCR, WhisperX, Demucs, inpainting, overlay render. The scripts hold a lock and
  wait while free RAM is < 4 GB. Never start a second job in parallel.
- **Disk:** stages stop if less than 15 GB would remain.
- **Context economy:** get the transcript with `run.py lines`, read `work/ocr_tracks.txt`, and look at contact
  sheets (jpg). Never dump `words.json`, `ocr_src.json` or a manifest.
- Log every judgement call as one line: `decide()` in scripts, or append `- <date> <line>` to `<job>/decisions.md`.
- Translate from the **original** language, never from another translation (cross-check them only).
- Don't install anything system-wide. Missing tools: report the `winget` command `setup.py` prints.

## Workflow

0. **Environment** (once per session): `python "$S/setup.py" --check`. If it reports missing venvs or models, run
   `python "$S/setup.py"` (venvs and models under `%USERPROFILE%\.cache\translate-video\`, or existing matching
   venvs reused). Missing system tools are a blocker: give the user the printed winget line.
1. **Dry run:** `python "$S/run.py" start $ARGUMENTS --dry-run`. It shows the parsed arguments, the `.env` path, cache
   hits, planned stages and the credit estimate, and creates nothing.
2. **Run:** `python "$S/run.py" start $ARGUMENTS`. It runs every automatic stage and stops (exit 3) at a model step
   with exact instructions. Do the step, then run `python "$S/run.py" resume --job "<job>" [--lang <tag>]`.
   Repeat until it prints `finished`.
3. **Report** (from `run.py report --job "<job>" --lang <tag>`): output path, voice name + ID, model, credits used
   (incl. the model test), font swaps, simplifications, and the path to `work/<lang>/script.md`.

A second language for the same video is just `start <same video or link> <other language>`. The content-hash cache
finds the job and reuses download, transcript, inventory, stems and the clean plate. Only translation, voice,
overlay, composite and QA run again.

### Stages

Shared, once per video: `ingest → transcribe → separate → ocr → [inventory] → track → clean → clean_check`.
Per language: `[translate] → check → budget → pick → voice → [review_voice] → mix → overlay → composite → qa →
[review_qa] → docs → report`. Brackets mark model steps. Details: `reference/pipeline.md`.

### Model step: inventory (once per video)

Inputs: `work/contact/sheet_*.jpg` (2 fps, timestamped), `work/ocr_tracks.txt`, `work/inventory_draft.json`,
`run.py lines`, `work/speakers.json`. Write:
- `work/segments.json`: speech segments (`id`, `start`, `end_src`, `src`, optional `speaker`, `caption:false` where
  the original shows no captions). Fill any gaps the VAD missed from the vocal stem
  (`transcribe.py --audio work/stems/vocals.wav --out work/asr_gap --language <src>`).
- `work/inventory.json`: one event per on-screen text (box, font role, align, colours, source text, fill method),
  plus `keep` (logos, URLs, product shots, numbers, scripts the viewer can read) and `style.caption` from the
  karaoke band. The format and the judgement rules are in `reference/pipeline.md#inventory`. Check masks on one
  frame (`inpaint.py --masks-only --start t --end t`) before resuming. The clean plate is the slowest step.

### Model step: translate (per language)

`run.py` writes skeletons; fill `tx` in `work/<lang>/script.json` (every segment) and `work/<lang>/inventory.json`
(every event). Follow `reference/languages.md`: natural spoken language, the source's register, names and brands,
typography, RTL, CJK, and length. Use `tts` for a spoken form that differs from the caption (letter names,
stress marks, URLs) and `{g}`/`{b}` accent markers at a token start. Then `resume`. `check` estimates every line
against its slot. Rephrase lines over 1.12× first (never slow speech down). It also builds the overlay without
rendering, to find texts needing more than 10 % shrink (reword them) and fonts lacking the script (swapped
automatically, logged).

### Model step: review_voice

Voice and model choice is automatic (`reference/voices.md`). After TTS, each clip is re-transcribed with WhisperX.
Judge the flagged diffs: dialect spellings, digits, homophones and letter names are fine. For a real error (missing,
extra or mispronounced word), fix the line or set `seed`, then
`run.py redo voice --job J --lang L -- --only s05,s07` (max 2 retries per line). Then
`run.py done review_voice --job J --lang L`.

### Model step: review_qa (up to 2 fix passes)

Look at `work/<lang>/qa/sheet_*.jpg` next to `work/contact/sheet_*.jpg`. Review every OCR flag and every event with
readability < 60 % in `work/<lang>/qa/qa.json`, plus `work/qa/clean_check.json` (fragments, flicker). Fix it in the
inventory, script or masks, then `run.py redo overlay|composite|qa ...`. Accept what is left after 2 passes and
report it. Then `run.py done review_qa --job J --lang L`.

## Stop only for these (state the exact error and the one action needed)

- The video can't be downloaded (login wall and no Firefox): ask for the file.
- The key is rejected, or the account has fewer credits than needed.
- The estimate is over the cap (exit 4): ask, then `run.py resume --job J --lang L --cap <n>`.
- Free disk would drop below 15 GB, or RAM stays under 4 GB for an hour.
- A required install falls outside the venvs (system tools).
- The same approach fails twice: stop with the error, a diagnosis and at most two options.

Everything else (voice, model, fonts, wording, masks, fixes) is decided in-session and logged.

## Exit codes of run.py

0 finished · 2 blocker (message says what to do) · 3 model step pending (instructions printed) · 4 credit cap
needs the user's approval.

## Reference

- `reference/pipeline.md`: stages, file formats (`state.json`, `segments.json`, `inventory.json`, `script.json`,
  `choice.json`), thresholds, QA.
- `reference/languages.md`: translation, timing, fonts, RTL, typography and length rules per language.
- `reference/voices.md`: voice and model selection, costs, round-trip verification.
- `reference/gotchas.md`: Windows, GPU, memory and tool lessons.
