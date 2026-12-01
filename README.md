# translate-video (Claude Code skill and plugin)

`/translate-video <video-file-or-url> <language> [env=…] [voice=…] [out=…]` produces the same video fully translated:
an ElevenLabs dub, with every on-screen text and caption replaced in place. Same footage, cuts, length, music and
layout. Everything runs locally except ElevenLabs, which receives only the translated script text. See `SKILL.md` for
the workflow and `reference/` for the details.

## What it does

- **Speech:** downloads or ingests the video, transcribes it with WhisperX, separates voice from music with Demucs,
  translates the script, dubs it with an ElevenLabs voice (never a clone of the speaker), re-transcribes every dubbed
  line to check it, and mixes it back over the original music.
- **On-screen text:** finds every caption and title with OCR, removes it with LaMa inpainting, and sets it again in the
  target language with matching position, colours and fonts (including right-to-left scripts).
- **Judgement steps:** Claude does the parts that need judgement (the text inventory, the translation, the voice review
  and the visual QA) at fixed checkpoints; scripts do everything else and log every decision.
- **Safety rails:** a credit estimate and cap before any paid step, one heavy process at a time, disk and RAM checks, and
  a content-hash cache so a second language reuses the transcript, stems and clean plate.

Built and tested on Windows with an NVIDIA RTX 50-series GPU. It also runs on CPU, slowly.

## Install

### As a Claude Code plugin

```
/plugin marketplace add amin-abualhassan/translate-video
/plugin install translate-video@amin-abualhassan
```

Then ask Claude to translate a video. On first use the skill runs `scripts/setup.py --check` and tells you if the
environment still needs building.

### As a personal skill

Clone the repo to `%USERPROFILE%\.claude\skills\translate-video` (or clone it anywhere and link that folder to it with
`cmd /c mklink /J`, so edits take effect at once), then build the environment:

```powershell
python "$env:USERPROFILE\.claude\skills\translate-video\scripts\setup.py"   # add --check to only verify
```

- It builds three venvs under `%USERPROFILE%\.cache\translate-video\`: vision, asr and tools (Python 3.11 via uv;
  torch cu128 for RTX 50-series).
- It downloads WhisperX large-v3, Demucs, LaMa and EasyOCR (≈ 6 GB).
- Missing system tools are printed as winget commands: ffmpeg, Node ≥ 22, uv, git.
- Matching venvs from `~/.cache/video-editor/` are reused instead of rebuilt.

The ElevenLabs key goes in a `.env`, with the line `elevenlabs=sk_…` or `ELEVENLABS_API_KEY=sk_…`. Put it next to
the video, in the current folder, or in `%USERPROFILE%\.config\translate-video\.env`, or pass `env=<path>`.

## Update

```powershell
git pull
python scripts\setup.py --check
```
- Pins live in `requirements/` (`versions.json`, `*.txt`). After changing a pin, run
  `python scripts\setup.py --rebuild vision` (or `asr`, `tools`).
- Rebuild the zip after changes:
  `git archive --format=zip --prefix=translate-video/ -o dist/translate-video.zip HEAD`.

## Upload to claude.ai

claude.ai → Settings → Capabilities → Skills → Upload skill → `dist\translate-video.zip`. The zip holds the
`translate-video/` folder with `SKILL.md` at its root.
- On claude.ai the skill runs in Anthropic's sandbox: no local GPU, no access to your files, and network rules that
  may block ElevenLabs/yt-dlp.
- There it is mainly useful for planning and translating scripts. Full renders need Claude Code on a machine
  where `setup.py --check` passes.

## Troubleshooting

| symptom | fix |
|---|---|
| `venv missing … run setup.py` | `python scripts\setup.py` (the venv paths are in `%USERPROFILE%\.cache\translate-video\envs.json`) |
| `BLOCKER no .env` | create the `.env` (see above) or pass `env=` |
| `key REJECTED` / `BLOCKER ElevenLabs` | renew the key or add credits; check with `python scripts\eleven.py check --env <path>` |
| run stops with exit 4 | the credit estimate is over the cap: approve with `run.py resume --job J --lang L --cap <n>` |
| run stops with exit 3 | a model step is pending: the printed instructions say which file to write |
| `waiting: heavy step running` forever | another job holds the lock. If no python/ffmpeg is running, delete `%USERPROFILE%\.cache\translate-video\heavy.lock` |
| `waiting: free RAM … < 4 GB` | close apps; the step continues by itself (it gives up after an hour) |
| `BLOCKER disk` | free space on the job's drive (needs 15 GB left after the step), then `run.py resume` |
| GPU op failed in setup | update the NVIDIA driver (≥ 570 for cu128); the pipeline still runs on CPU, slowly |
| wrong job reused | the cache index is `%USERPROFILE%\.cache\translate-video\index.json`; remove the entry, or pass `out=`/`name=` |
| state looks wrong | `run.py status --job J`; re-run one stage with `run.py redo <stage> --job J [--lang L]` |

Logs: `<job>/decisions.md` (every decision), `<job>/state.json` (stages), `work/<lang>/report.json`.
