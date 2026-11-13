# Language rules

## Translation
- Write natural **spoken** language for the voice, not a literal rendering. Keep the meaning, jokes and emphasis.
- Translate from the **original** transcript (`src`). Cross-check meaning against any other language already in
  the job (`work/<tag>/script.md`); never chain translations.
- Match the source's register: du/Sie → tu/vous, ты/вы, tú/usted, informal/formal Arabic and Japanese politeness
  levels. Log the choice.
- Names: the conventional transliteration in non-Latin scripts (Friederici → Фридеричи). Official names in their
  official target form (Max Planck Institute…). Brands, product names, handles and URLs stay in their original
  script. In the voice, use a `tts` spelling if needed.
- Quotations, titles and citations: an official translation if one exists, else translate and keep the original
  title in the citation.
- On-screen labels say the same thing as the voice, but may be shorter (`bibliothèque` → `biblio` when a row number
  bounds the box; the voice keeps the full word).
- A visual that demonstrates a grammar point (word order, a root pattern) gets an equivalent target-language
  gloss that keeps the point. Log it as a judgement call.

## Timing
- Every line must fit its slot (`start` → next `start` − 60 ms). **Rephrase first**: shorter synonyms, drop filler,
  merge clauses. Then atempo up to **1.12×**.
- Never slow speech down to fill time; a short line just ends early.
- Estimate before paying: `check` uses characters/second per language. Measured: Russian on eleven_v4 ≈ 4.6
  syllables/s, French ≈ 5; Arabic on v4 runs slower than German timing.
- Models pause long at colons: in short glosses use a comma (`kataba, he wrote`). Sentence-initial adjectives
  and stress marks also slow eleven_v4 down.

## Fonts
- The role font must cover every character of the target text. `overlay.py` checks the coverage with fontTools and
  swaps to the closest free font per script and role kind (`render_text/fonts.py SCRIPT_FALLBACK`). The swap keeps
  the original cap height (k = cap ratio) and is logged in `overlay_layout.json` → report.
- Bundled: Anton (Latin, Vietnamese, Greek), EB Garamond (Latin, Greek, Cyrillic), Cairo (Arabic), Sofia Sans Extra
  Condensed 900 (Cyrillic and Greek stand-in for Anton). Downloaded on demand from Google Fonts (static TTF, cached):
  Heebo / Frank Ruhl Libre (Hebrew), Hind and Noto Sans/Serif Devanagari, Noto Sans/Serif JP, SC, TC, KR, Kanit
  and Noto Thai, Vazirmatn (Persian), Noto Nastaliq Urdu.
- Check: `python render_text/fonts.py check --lang ru --text "ПРИВЕТ"`.
- U+202F (French narrow no-break space) is missing from most fonts: it is rendered as a thin space glued to the
  next character. TTS text drops it, so caption tokens and spoken words still pair up 1:1.

## Right-to-left (Arabic, Hebrew, Persian, Urdu)
- Rendered in HTML only (`dir="rtl"`, browser shaping and fit). Never ffmpeg drawtext.
- Keep each box's position. Blocks that sat against the left edge are right-aligned at their own right edge, or
  at a shared group edge (`rtl_anchor`).
- No letter-spacing (it breaks Arabic joins). Latin names inside RTL go in `<bdi>…</bdi>`. Long Latin references
  get their own LTR line (`<span class='lat'>`). Arrows are mirrored (`عربي ← التوقّع`).
- Arabic: pick the dialect the user asked for (Jordanian/Levantine, Egyptian, Gulf, MSA) and log it. Add tashkeel
  only where a word would otherwise be mispronounced, and put it in `tts` if the caption should stay clean.
- WhisperX writes dialect in MSA spelling (لسا/لسه، وهاد/وهذا، digits). Judge real word errors, not spelling.
- Accent markers must start a token (`{b}والفعل`, not `و{b}الفعل`), or they show in captions.

## Typography
- French: narrow no-break space (U+202F) before `! ? : ;` and inside « ». Use ’ apostrophes and all accents.
- German: „…“ quotes. Spanish: ¿…? and ¡…! Italian and Portuguese: « » or “ ” consistently.
- Russian and Ukrainian: «…» quotes. A no-break space before a dash (a line never starts with —). Hyphenated words
  never break. Use ё only where it is required.
- CJK: no spaces. Line breaks respect word boundaries (Japanese kinsoku: no line starts with 、。」）ー or small
  kana; no line ends with 「（). Captions are cut per character, ≤ 12–14 characters per phrase. Full-width
  punctuation.
- Thai: no spaces between words. Break lines only at word boundaries (put explicit `<br>`).
- Captions: phrases of up to 4 words / 20 characters (Romance languages 5 / 24). A phrase never ends on a
  preposition, article, particle or pronoun (`GLUE` per language; add more with `style.caption.glue`). A standalone
  dash joins the previous word.

## Length
- Many languages run 15–40 % longer than English or German. Cyrillic capitals are ~1.45× as wide as German.
- Order of fixes: shorter wording → rebalance lines (`<br>`) → allowed width (`maxw`, only into empty background,
  checked on the clean plate) → shrink, at most 10 %.
- A shorter target text exposes more of the clean plate than the original did. Check LaMa fills under every target
  layout (snapshots: `overlay.py --snapshot t1,t2`).
