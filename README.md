# translate-video (Claude Code skill)

`/translate-video <video-file-or-url> <language> [env=…] [voice=…] [out=…]` produces the same video fully translated:
an ElevenLabs dub, with every on-screen text and caption replaced in place. Everything runs locally except
ElevenLabs (script text only). See `SKILL.md` for the workflow and `reference/` for the details.

## Install (this laptop)

The repo is the source of truth: `C:\Users\Vector\skills\translate-video`. Claude Code loads it through a junction,
so edits take effect immediately:

```powershell
cmd /c mklink /J "$env:USERPROFILE\.claude\skills\translate-video" "C:\Users\Vector\skills\translate-video"
python "$env:USERPROFILE\.claude\skills\translate-video\scripts\setup.py" --check   # or without --check to build
```

On another Windows machine: clone the repo, create the same junction (or copy the folder to
`%USERPROFILE%\.claude\skills\translate-video`), then run `python scripts\setup.py`.
- It builds three venvs under `%USERPROFILE%\.cache\translate-video\`: vision, asr and tools (Python 3.11 via uv;
  torch cu128 for RTX 50-series).
- It downloads WhisperX large-v3, Demucs, LaMa and EasyOCR (≈ 6 GB).
- Missing system tools are printed as winget commands: ffmpeg, Node ≥ 22, uv, git.
- Matching venvs from `~/.cache/video-editor/` are reused instead of rebuilt.

The ElevenLabs key goes in a `.env`, with the line `elevenlabs=sk_…` or `ELEVENLABS_API_KEY=sk_…`. Put it next to
the video, in the current folder, or in `%USERPROFILE%\.config\translate-video\.env`, or pass `env=<path>`.

## Update

```powershell
cd C:\Users\Vector\skills\translate-video
git pull                       # or edit + commit here; the junction makes changes live at once
python scripts\setup.py --check
```
- Pins live in `requirements/` (`versions.json`, `*.txt`). After changing a pin, run
  `python scripts\setup.py --rebuild vision` (or `asr`, `tools`).
- Rebuild the zip after changes:
  `git archive --format=zip --prefix=translate-video/ -o dist/translate-video.zip HEAD`.

## Upload to claude.ai

claude.ai → Settings → Capabilities → Skills → Upload skill → `dist\translate-video.zip`. The zip holds the
`translate-video/` folder with `SKILL.md` at its root.
- On claude.ai the skill runs in Anthropic's sandbox: no local GPU, no access to your files or this machine's
  venvs, and network rules that may block ElevenLabs/yt-dlp.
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
