# Pipeline: stages, files, thresholds

`S` = `${CLAUDE_SKILL_DIR}/scripts`. Every stage script takes `--job <job>` (and `--lang <tag>` for language
stages) and prints `--help`. `run.py` calls them in order and records each finished stage in `state.json`.

## Job folder

```
<out>/<name>_translation/
  state.json      {name, source{input,file,video,sha256}, source_lang, env (path only), stages{...},
                   langs{<tag>{note, voice, model, cap, notes, stages{...}, qa_passes}}, imported?}
  decisions.md    one line per decision (scripts append; the model appends its judgement calls)
  source/         read-only copy of the original + <file>.sha256 (+ yt-dlp .info.json)
  work/           shared, reused by every language (cache keyed by the source's SHA-256)
  work/<tag>/     one folder per target language (tag = es, fr, ar-jo, zh-tw, ...)
  output/         <name>_<TAG>.mp4
```
Cache: `~/.cache/translate-video/index.json` maps the source's SHA-256 (and any link seen) to its job folder.
`run.py rename` renames a job after transcription. The new name should be a short kebab-case content title, never
the camera or file name.

## Shared stages

| stage | script | output |
|---|---|---|
| ingest | `ingest.py` | `source/`, `work/probe.json` (`fps` = r_frame_rate, `nb_frames`, `duration_s`, `vfr`). VFR or rotated sources get `work/source_cfr.mp4`, which every later stage reads |
| transcribe | `transcribe.py --source` (WhisperX large-v3, `whisperx_worker.py`) | `work/audio_src.wav`, `work/asr_src/words.json` (`meta.language`, `segments[]`, `words[]{w,s,e}`). The language is auto-detected on several windows, then passed explicitly to alignment. Falls back to CUDA → CPU int8 |
| separate | `separate.py` (Demucs htdemucs two-stem) | `work/stems/vocals.wav`, `background.wav`; `work/speakers.json` (pitch clusters, gender guess) |
| ocr | `text_inventory.py` (EasyOCR 4 fps + tracks) | `work/contact/sheet_XX.jpg`, `ocr_src.json`, `ocr_tracks.json/.txt`, `ocr_meta.json` (caption band), `inventory_draft.json` |
| inventory | **model** | `work/segments.json`, `work/inventory.json` |
| track | `track.py` | `work/tracks.json`: per event, per frame `alpha`, `dx`, `dy`, `score`, `ink_box`, `peak`; plus `captions.windows` |
| clean | `inpaint.py` (chunked, resumable) + `track.py --clean` | `work/clean.mp4`, `work/clean_chunks/`, `work/clean_masks.json`, `work/tracks_clean.json` |
| clean_check | `clean_check.py` | `work/qa/clean_check.json`: bright fragments (`max_px`) and `flicker` per event |

## Per-language stages

| stage | script | output |
|---|---|---|
| translate | **model** (skeletons by run.py) | `work/<tag>/script.json`, `work/<tag>/inventory.json` |
| check | `check_script.py` | `check.json`: schema, timing estimate per slot, box fit (overlay `--only-build`), credits |
| budget | run.py | estimate vs cap (default 10,000) and account balance (`GET /v1/user/subscription`, free) |
| pick | run.py `pick()` | `choice.json` {voice, voices{speaker:id}, voice_names, model, language_code, shootout} |
| voice | `tts.py`, `verify_tts.py`, `assemble_voice.py` | `tts/<id>.wav`, `tts/manifest.json`, `tts/verify.json`, `tts/credits.json`, `voice.wav`, `words.json` |
| review_voice | **model** (auto-passes when nothing is flagged) | |
| mix | `mix.py` | `mix.wav` (48 kHz), `mix.json` |
| overlay | `render_text/overlay.py --render` | `hf_overlay/index.html`, `overlay_layout.json`, `overlay.mov` (ProRes 4444 + alpha) |
| composite | `composite.py` | `output/<name>_<TAG>.mp4` |
| qa | `qa.py` | `qa/qa.json`, `qa/sheet_XX.jpg`, `qa/ocr_out.json` |
| review_qa | **model** | at most 2 fix passes |
| docs / report | `docs.py`, run.py | `work/source_script.md`, `work/<tag>/script.md`, `report.json`; `overlay.mov` deleted |

Re-run a stage: `run.py redo <stage> --job J [--lang L]`. Every later stage runs again; the TTS cache keeps
unchanged clips free. Targeted voice retakes: `run.py redo voice --job J --lang L -- --only s05,s07`.

## inventory

`work/segments.json`: the speech, split where the dub can start a new clip (sentence or clause ends, pauses).
```json
{"segments": [{"id": "s00", "start": 0.23, "end_src": 4.32, "src": "Was ist der Unterschied …?", "speaker": "S1"},
              {"id": "s50", "start": 160.1, "end_src": 163.0, "src": "…", "caption": false}]}
```
- `start` is where the dubbed clip starts. A clip must end before the next `start` (60 ms gap) and before the video
  ends.
- `caption: false`: the original shows no captions here, so the target captions stop at its start.
- `speaker`: an id from `work/speakers.json` (S1, S2, …). Confirm it on the contact sheets: who is on screen, and
  male or female.

`work/inventory.json`: every text that must be replaced. Start from `inventory_draft.json` and check every event
on the contact sheets.
```json
{"roles": {"anton": {"family": "Anton", "file": "Anton-Regular.ttf", "style": "normal", "weight": 400, "kind": "display"},
           "it":    {"family": "EB Garamond", "file": "EBGaramond-Italic-Variable.ttf", "style": "italic", "weight": 400, "kind": "serif"}},
 "colors": {"gold": "#D8C08A", "white": "#F0ECE2"},
 "style": {"caption": {"size": 64.7, "baseline": 1409.5, "cx": 540, "maxw": 880, "dim": 0.3, "font": "anton",
                       "accents": {"g": "gold", "b": "blue"}}},
 "keep": {"patterns": ["^brand\\s*name$"], "words": ["brandname"],
          "regions": [{"t0": 160.5, "t1": 168.5, "box": [220, 540, 860, 820], "why": "product shot"}]},
 "sources_html": "<div class='src'><p class='b'>• …</p></div>",
 "events": [{"id": "e01", "t0": 0.25, "t1": 3.75, "box": [140, 400, 400, 480], "pad": 16, "font": "anton",
             "align": "left", "src": "DEUTSCH", "ref": "DEUTSCH", "glow": "blue"}]}
```
Event fields:

| field | meaning |
|---|---|
| `t0`/`t1` | first and last OCR sample where the text is legible. Exact fades and motion are measured by `track.py` |
| `box` | ink box `[x0,y0,x1,y1]` in source pixels. It sets size, baseline and anchor |
| `pad` | mask dilation in px (glow or shadow: 12–18) |
| `font` | a key of `roles`. Pick the closest bundled or free font per look (`kind` display/sans/serif drives script fallbacks) |
| `align` | `center` (box centre), `left` (left edge), `right` (right edge). RTL mirrors edge alignment |
| `src` / `ref` | the source text, and the single line whose ink width calibrates the font size |
| `size`, `lh`, `tracking` | fixed px size, line height factor, letter-spacing (em) |
| `glow` | colour name for a text glow |
| `kind` | `cite` (small wrapped citation, `width` px) or `sources` (`tx: "SOURCES_HTML"` → top-level `sources_html`; `rect: [x, top, w]`) |
| `clip` | box interior: the mask is limited to it, so borders survive; also bounds the text width |
| `keepout` | rects never masked (arrows, dots, separators next to the text: measure them first) |
| `fill` | `flat` for text on a solid box (repainted row by row from the box tone); default LaMa or a smooth fill |
| `track` | `{"patch": [...], "search": [sx, sy]}` for moving text (template patch, search range in px) |
| `cover` | `{"color": "#111", "pad": 12, "radius": 8}`: styled box over the original instead of removal (fallback) |
| `skip` | true = leave this text untouched (also list it in `keep` so QA doesn't flag it) |
| `maxw` | allowed width for the target text (default: 1.15× the original for centred text, 1.3× for edge text) |

Leave untouched (list them in `keep`): logos and brand marks, URLs, numbers-only labels, scripts the viewer can
read (e.g. Arabic words shown as examples), photographed products and book covers, and text inside footage that
belongs to the scene, unless it carries the message.

Masks: run `inpaint.py --masks-only --start t --end t` for one frame per tricky event and look at the PNG. Then
run a short test range: `inpaint.py --start 13 --end 20 --out work/clean_test.mp4`.

## translate

`work/<tag>/script.json` (a skeleton from `segments.json`; fill `tx`):
```json
{"lang": "fr", "verify_equiv": {"ka-té-bé": "ktb"},
 "segments": [{"id": "s00", "start": 0.23, "end_src": 4.32, "src": "…", "tx": "Quelle est la différence entre un {b}cerveau allemand et un {g}cerveau arabe ?",
               "tts": "optional spoken form", "speed": 1.0, "seed": 7}]}
```
- `tx` is the caption text. `{g}`/`{b}` at a token start colour that word (`style.caption.accents`).
- `tts` is the spoken form when it differs: letter names (K-T-B → ka-tē-bē), stress marks, URLs, numbers.
- `seed` is set for a retake. `verify_equiv` maps spellings the round trip may hear to the canonical form.

`work/<tag>/inventory.json` is the shared inventory plus `tx` (HTML: `<span class='gold'>`, `<br>`, role classes
such as `<span class='anton'>`), with optional per-language overrides: `maxw`, `size`, `rtl_anchor` (shared right
edge for RTL blocks), `rtl_scale`, `rtl_dy`.

## Thresholds

| what | value |
|---|---|
| clip gap / atempo | 60 ms between clips; overflow after rephrasing is fitted with atempo ≤ 1.12 (never slower than 1.0) |
| text fit | at most 10 % smaller than the original (`MAX_SHRINK` 0.90); beyond that, reword |
| tracking gate | template score ≥ 0.5 = "this text is on screen"; visible when alpha > 0.04 (±3 frames) |
| smooth fill | only where the 6 px ring is flat and dark (max luma < 16, std < 1.2), else LaMa |
| caption band | masked continuously through speech (windows closer than 1.2 s merged) |
| inpaint | chunks of 300 frames, 6-frame overlap seam check, resumable; waits while free RAM < 4 GB |
| mix | voice matched to the original voice stem's loudness; background ducked 4.5 dB only where voice/background < 12 dB; master −14 LUFS ±0.5, true peak ≤ −1 dBTP (limiter 1.2 dB under, for the AAC encode) |
| output | same resolution, fps and frame count; H.264 High CRF 18 yuv420p bt709, `+faststart`; AAC 192 kb/s 48 kHz |
| overlay | ProRes 4444 MOV streamed at `--workers 1` (~15 MB/s at 1080×1920); never a PNG sequence |
| disk / RAM | stop if < 15 GB would remain; one heavy process at a time |

## QA

`qa.py` checks (hard, exit 1): resolution, fps, frame count, duration, codec/profile/pix_fmt, bt709 tags, AAC
≥ 192k 48 kHz, faststart, loudness, true peak, voice overlaps, and the last clip ending before the video does.

The OCR leftover check is for review, not a hard fail:
- It reads the output every 0.25 s with the target and source readers.
- Different scripts: any source-script word that isn't in `keep.words` or in our own target text is flagged.
  Target-script lines that don't resemble our text are flagged too. EasyOCR reads italic Cyrillic with Latin
  look-alikes, which are mapped back first.
- Same script: every line must match our text (events, captions, sources). Lines with source-only letters or
  words, or that langdetect calls the source language, are flagged.
- Scripts without an EasyOCR recogniser (Hebrew, Greek, Georgian, Armenian): only source leftovers are checked;
  readability is judged from the sheets.

Readability: each event must be OCR-found in place in ≥ 60 % of its fully visible samples. Contact sheets
`qa/sheet_XX.jpg` match `work/contact/sheet_XX.jpg` frame for frame; compare them side by side.
