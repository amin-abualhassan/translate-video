# Voices, models, credits (ElevenLabs)

The only cloud step is sending the **script text** to ElevenLabs. Audio, video and faces never leave the machine.
Never clone the original speaker's voice.

## Voice
- `voice=<id>`: use it. If it isn't in the account, it is added from the Voice Library:
  `GET /v1/shared-voices?search=<id>` gives `public_owner_id`, then `POST /v1/voices/add/{public_owner_id}/{voice_id}`.
- `voice=auto` (default), per speaker (`work/speakers.json`, confirmed by the model through `speaker` on segments):
  1. A Voice Library search (`GET /v1/shared-voices`) with `language=<base>`, the speaker's `gender`, and
     `include_custom_rates=false`. The candidate must be native (primary language = target), have rate 1 (no
     credit multiplier) and be adult. Ranked by use case (narrative/informative 3, conversational 2, social 1),
     usage and clone counts, an age match, and live moderation off. The winner is added to the account.
  2. Fallback: a premade (stock) voice of the right gender on `eleven_multilingual_v2`.
- Several speakers: each gets a different voice. Request stitching only joins lines of the same speaker.
- Accents: for a regional tag (ar-JO, pt-BR, es-MX) prefer voices whose `accent`/`verified_languages` match. Log
  the closest one if none does (e.g. Jordanian → a Levantine-verified voice).
- Look at candidates by hand: `python eleven.py library --lang fr --gender female --top 15 --job <job>`.

## Model
- Candidates: the TTS models on the account that list the language (`GET /v1/models` → `languages[].language_id`),
  in quality rank `eleven_v4 > eleven_v3 > eleven_multilingual_v2 > eleven_turbo_v2_5`.
- More than one candidate: shoot-out on the first two lines with the chosen voice. Each clip goes through a
  WhisperX round trip; the lowest CER wins. Ties go to "request stitching accepted", then the quality rank. Never
  break ties by duration: that once picked turbo by 0.16 s.
- `language_code` is sent for every model except `eleven_multilingual_v2`.
- Known behaviour (2026-11):
  - v3 refuses `previous_text`/`next_text` (400); `tts.py` then generates that line unstitched and logs it.
  - v4 accepts stitching and `language_code`. Its `voice_settings.speed` barely changes the result, so the pipeline
    always fits overflow with atempo (`--tempo-fallback`).
  - v4 pauses long at colons and after a sentence-initial adjective. Seeds barely change duration.
  - Results so far: AR (Evan, ar-levantine) v4 CER 0.000 vs v3 0.016, multilingual_v2 0.033, turbo 0.097.
    RU (Georgy) and FR (Jérémy): all four models scored CER 0, and v4 won on stitching + rank.

## Generation
- One request per segment to `POST /v1/text-to-speech/{voice}/with-timestamps`, with `previous_text` (≤ 2 lines
  before) and `next_text`. Character alignments become word timings, which drive the karaoke captions. CJK/Thai
  get one token per character.
- Output `mp3_44100_192`, decoded locally (Creator tier refuses `pcm_44100`). Leading silence is trimmed; 80 ms
  tail kept.
- Cache key = text + neighbours + model + voice + settings + seed + format. Re-runs of unchanged lines cost nothing.
  `--reuse-unchanged` keeps a clip whose own text didn't change even when a neighbour did.

## Credits
- Cost = characters × the model's `character_cost_multiplier` (turbo/flash 0.5, others 1.0). The shoot-out costs
  about 2 lines × the number of candidate models (AR 287, FR 402 credits).
- `budget` estimates before any speech: the script characters (or transcript × 1.15) × multiplier + shoot-out. It
  compares that with the cap (default **10,000 per language**: over it, stop and ask) and with the account balance
  (`GET /v1/user/subscription`, free).
- Logged: `work/<tag>/tts/credits.json` (and `modeltest/*/credits.json`) and `decisions.md`. The report states the
  total.

## Verification (WhisperX round trip)
- `verify_tts.py` transcribes each clip on its own (the full track skips sentences), in the target language.
- Normalisation: Arabic letter variants and diacritics, ё/е, apostrophes, hyphens, and `verify_equiv` from the
  script. CJK is compared per character.
- Accept: dialect spellings, digits vs words, homophones (voies/voix), letter names (K-T-B), unstressed endings
  (левое/левая), a swallowed onset.
- Retry (max 2 per line): missing, extra or wrong words (e.g. النصين heard as الصين, a dropped number). Rephrase
  or set `seed`.
- A brand or URL read in another language can make Whisper hallucinate (subtitle credits). Re-check that clip with
  `verify_tts.py --only <id> --language <brand language>`.

## Account
- Key check (free, read-only): `python eleven.py check --env <path>`. Exit 3 means the key was rejected.
- `eleven.py account|models|voices` list the plan, character budget, models and voices.
