# Gotchas (Windows, GPU, memory, tools)

## Windows hygiene
- Set `PYTHONUTF8=1` everywhere: cp1252 consoles crash on ✓ → and non-Latin text. Scripts set it and reconfigure
  stdout.
- Venv interpreters are `<venv>/Scripts/python.exe`. Quote every path and use forward slashes. Call `npx.cmd`
  rather than `npx` from Python.
- Never probe a process with `os.kill(pid, 0)` on Windows: it terminates the process. `common.pid_alive` uses
  OpenProcess.
- yt-dlp: never try Chrome cookies on Windows (encrypted, unreadable). Use Firefox cookies only if Firefox is
  installed; otherwise ask for the file.
- A directory junction (`mklink /J`) needs no admin rights. Hard links only work on the same volume.

## GPU
- RTX 50-series (Blackwell, sm_120) needs torch wheels built for CUDA ≥ 12.8 (`cu128`) and a driver ≥ 570.
  `setup.py` verifies with a real matmul, not `is_available()`.
- WhisperX on CUDA can fail with `cuBLAS EXECUTION_FAILED`. The worker falls back to CPU int8 automatically, at
  load or mid-run. The asr venv's `nvidia/*/bin` and `torch/lib` must be on PATH (`common.asr_env`).
- Demucs falls back to CPU if CUDA fails.

## Memory and disk
- Inpainting a whole video next to a HyperFrames render exhausted RAM and the run was killed. So: one heavy
  process at a time (the `heavy.lock` in the cache; a stale lock from a dead process is cleared automatically), a
  wait while free RAM < 4 GB, and inpainting in 300-frame chunks written to disk one by one (resumable).
- PNG-sequence renders park every frame on disk (~43 GB for 172 s at 1080×1920). Render the overlay as ProRes 4444
  MOV at `--workers 1` (~2.5 GB, deleted after the final report).
- Stop when less than 15 GB would remain on the job's drive.

## ffmpeg
- Seeking into a chunk needs `-fps_mode passthrough`, or the first frame is duplicated and the chunk is a frame
  late. The 6-frame overlap seam check (source hash + result diff) catches it.
- Filter graphs drop colour tags: end the graph with `setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709`.
  Composite in RGB with explicit bt709 matrices both ways.
- The AAC encode raises the true peak by up to ~0.7 dB. The limiter ceiling sits 1.2 dB under the spec and the
  loudness correction iterates to within 0.15 LU.
- An `apad` without `whole_dur` never ends a stream (the mux hangs).
- VFR phone footage: probe `r_frame_rate` vs `avg_frame_rate`. A mismatch gets a CFR working copy.

## Text removal
- Template-match score ≥ 0.5 is the gate for "this text is on screen". Without it, a later text in the same place
  keeps an old event "visible", and its mask can erase other graphics.
- Use the smooth push-pull fill only where the surround is truly uniform (std < 1.2). Near glows it extrapolates
  blobs.
- Text on a solid box: `fill: "flat"` repaints row by row from the box tone. LaMa copies nearby arrows and dots
  into the box, and a 2-D fill drags the border glow inward.
- Keep separators (dots, arrows) out of masks with `keepout`: measure their columns first. Clip the mask to the
  box interior (`clip`) so borders survive. A diacritic halo above a clip edge regrows as a blob: clip at the
  glyph's real top.
- If LaMa flickers on moving footage (`clean_check` flicker > 3), use a cover box (`cover`) in the brand colour.
  ProPainter is not bundled.

## HyperFrames
- Pinned (`requirements/versions.json`), always `npx -y hyperframes@<pin>`. Set `NO_COLOR=1`. Snapshots take
  `--describe false` (otherwise cloud). `--against <source>` gives render|source pairs.
- Transparent overlay: `render . --format mov` → ProRes 4444 `yuva444p12le`. `--fps` accepts rationals.
- A `lint` warning about nested structure is a Studio-layout hint only; the render is fine.
- Chrome baseline at line-height 1 = (1 + ascent − descent)/2 from the font's typo metrics (Anton 0.92, EB Garamond
  0.86, Sofia Sans XC 0.80). Cairo in RTL uses the calibrated 1.08.
- Never use HyperFrames cloud features (`cloud`, `lambda`, `publish`, `media-use resolve`) with the user's media.

## WhisperX
- VAD drops mixed-language read-outs (a foreign word plus its gloss) and URLs. Transcribe those gaps from the
  vocal stem (`transcribe.py --audio work/stems/vocals.wav --out work/asr_gap --language xx`).
- The language is auto-detected on several windows, then passed explicitly to alignment. A mid-video language
  switch: pass `--regions` to the worker.
