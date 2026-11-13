"""Fonts for the text overlays: role fonts, script coverage, metric-derived placement, on-demand download.

A role (inventory `font`, e.g. "anton", "it", "serif", "sans") maps to a font spec:
  {"family": "Anton", "file": "Anton-Regular.ttf", "style": "normal", "weight": 400, "kind": "display"}
`kind` (display | sans | serif) picks the fallback when the target script isn't covered. Specs come from
work/inventory.json `roles` (else DEFAULT_ROLES). Bundled fonts live in render_text/fonts/; any other Google
Fonts family is downloaded once (static TTF at the needed weight) into ~/.cache/translate-video/fonts/.

Placement numbers per font (em units, from the font's metrics, the way Chrome lays out a line at line-height 1):
  r = baseline offset from the line-box top = (1 + ascent - descent) / 2 (typo metrics; hhea when not USE_TYPO)
  cap = cap height; a swapped font is scaled by k = cap(original) / cap(swap) so caps keep their height.
Checked against snapshot calibrations: Anton 0.92, EB Garamond 0.86, Sofia Sans Extra Condensed 0.80.
Cairo in RTL layouts uses the calibrated 1.08 (R_OVERRIDE).

Usage:
  python fonts.py check --lang ru --text "ПРИВЕТ"        # which roles cover it, swaps, r/k
  python fonts.py fetch --family "Noto Sans JP" --weight 900
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import FONT_CACHE, FONTS_DIR, base_lang, script_of_lang  # noqa: E402

DEFAULT_ROLES = {
    "anton": {"family": "Anton", "file": "Anton-Regular.ttf", "style": "normal", "weight": 400, "kind": "display"},
    "it": {"family": "EB Garamond", "file": "EBGaramond-Italic-Variable.ttf", "style": "italic", "weight": 400,
           "kind": "serif"},
    "serif": {"family": "EB Garamond", "file": "EBGaramond-Variable.ttf", "style": "normal", "weight": 400,
              "kind": "serif"},
}
BUNDLED = {"Anton-Regular.ttf", "EBGaramond-Variable.ttf", "EBGaramond-Italic-Variable.ttf", "Cairo-Variable.ttf",
           "SofiaSansExtraCondensed-Variable.ttf"}
BUNDLED_FAMILY = {"Anton": "Anton-Regular.ttf", "EB Garamond": "EBGaramond-Variable.ttf", "Cairo": "Cairo-Variable.ttf",
                  "Sofia Sans Extra Condensed": "SofiaSansExtraCondensed-Variable.ttf"}
# closest free fonts per script and role kind (display = heavy condensed caps, sans, serif); weight for display roles
SCRIPT_FALLBACK = {
    "latin": {"display": ("Anton", 400), "sans": ("Inter", 600), "serif": ("EB Garamond", 400)},
    "cyrillic": {"display": ("Sofia Sans Extra Condensed", 900), "sans": ("Inter", 600), "serif": ("EB Garamond", 400)},
    "greek": {"display": ("Sofia Sans Extra Condensed", 900), "sans": ("Inter", 600), "serif": ("EB Garamond", 400)},
    "arabic": {"display": ("Cairo", 900), "sans": ("Cairo", 600), "serif": ("Cairo", 500)},
    "hebrew": {"display": ("Heebo", 900), "sans": ("Heebo", 600), "serif": ("Frank Ruhl Libre", 500)},
    "devanagari": {"display": ("Hind", 700), "sans": ("Noto Sans Devanagari", 600), "serif": ("Noto Serif Devanagari", 500)},
    "bengali": {"display": ("Hind Siliguri", 700), "sans": ("Noto Sans Bengali", 600), "serif": ("Noto Serif Bengali", 500)},
    "tamil": {"display": ("Noto Sans Tamil", 900), "sans": ("Noto Sans Tamil", 600), "serif": ("Noto Serif Tamil", 500)},
    "han": {"display": ("Noto Sans SC", 900), "sans": ("Noto Sans SC", 600), "serif": ("Noto Serif SC", 600)},
    "japanese": {"display": ("Noto Sans JP", 900), "sans": ("Noto Sans JP", 600), "serif": ("Noto Serif JP", 600)},
    "hangul": {"display": ("Noto Sans KR", 900), "sans": ("Noto Sans KR", 600), "serif": ("Noto Serif KR", 600)},
    "thai": {"display": ("Kanit", 800), "sans": ("Noto Sans Thai", 600), "serif": ("Noto Serif Thai", 500)},
    "georgian": {"display": ("Noto Sans Georgian", 900), "sans": ("Noto Sans Georgian", 600), "serif": ("Noto Serif Georgian", 500)},
    "armenian": {"display": ("Noto Sans Armenian", 900), "sans": ("Noto Sans Armenian", 600), "serif": ("Noto Serif Armenian", 500)},
}
LANG_FALLBACK = {"fa": {"display": ("Vazirmatn", 900), "sans": ("Vazirmatn", 600), "serif": ("Vazirmatn", 500)},
                 "ur": {"display": ("Noto Nastaliq Urdu", 700), "sans": ("Noto Nastaliq Urdu", 500),
                        "serif": ("Noto Nastaliq Urdu", 500)},
                 "zh-TW": {"display": ("Noto Sans TC", 900), "sans": ("Noto Sans TC", 600), "serif": ("Noto Serif TC", 600)}}
R_OVERRIDE = {("Cairo-Variable.ttf", "rtl"): 1.08}
CASED = {"latin", "cyrillic", "greek", "armenian"}


def font_path(file: str) -> Path:
    p = FONTS_DIR / file
    return p if p.exists() else FONT_CACHE / file


def fetch(family: str, weight: int = 400, italic: bool = False) -> str:
    """Static TTF of a Google Fonts family at one weight -> cache; returns the file name."""
    if family in BUNDLED_FAMILY and not italic:
        return BUNDLED_FAMILY[family]
    name = re.sub(r"\W+", "", family) + f"-{weight}{'i' if italic else ''}.ttf"
    out = FONT_CACHE / name
    if out.exists():
        return name
    FONT_CACHE.mkdir(parents=True, exist_ok=True)
    spec = f"{family.replace(' ', '+')}:{'ital,' if italic else ''}wght@{'1,' if italic else ''}{weight}"
    req = urllib.request.Request(f"https://fonts.googleapis.com/css2?family={spec}", headers={"User-Agent": "Mozilla/4.0"})
    css = urllib.request.urlopen(req, timeout=60).read().decode()
    m = re.search(r"url\((https://[^)]+\.ttf)\)", css)
    if not m:
        raise SystemExit(f"font {family} {weight}: no TTF in the Google Fonts response")
    out.write_bytes(urllib.request.urlopen(m.group(1), timeout=120).read())
    print(f"font downloaded: {family} {weight} -> {out}")
    return name


def metrics(file: str) -> dict:
    from fontTools.ttLib import TTFont
    t = TTFont(str(font_path(file)), lazy=True)
    u = t["head"].unitsPerEm
    o, h = t["OS/2"], t["hhea"]
    if o.fsSelection & (1 << 7):
        a, d = o.sTypoAscender, -o.sTypoDescender
    else:
        a, d = h.ascent, -h.descent
    cap = getattr(o, "sCapHeight", 0) or 0.7 * u
    return {"r": round((1 + (a - d) / u) / 2, 4), "cap": round(cap / u, 4), "cmap": set(t.getBestCmap() or {})}


def covers(file: str, text: str) -> list[str]:
    """Characters of `text` the font lacks (spaces/controls ignored; U+202F maps to U+2009 in rendering)."""
    cm = metrics(file)["cmap"]
    miss = sorted({c for c in text.replace(" ", " ") if not c.isspace() and ord(c) >= 0x20
                   and ord(c) not in cm and ord(c) not in (0x200e, 0x200f, 0x2066, 0x2067, 0x2068, 0x2069)})
    return miss


def resolve_roles(roles: dict | None, lang: str, texts_by_role: dict[str, str], rtl: bool = False) -> dict:
    """Role -> font spec for this language: the original role font if it covers the role's target text, else the
    script fallback (downloaded if needed), scaled by k to the original cap height. Returns {role: spec+r+k+swap}."""
    roles = roles or DEFAULT_ROLES
    script = script_of_lang(lang)
    fb_table = LANG_FALLBACK.get(lang) or LANG_FALLBACK.get(base_lang(lang)) or SCRIPT_FALLBACK.get(script) \
        or SCRIPT_FALLBACK["latin"]
    out = {}
    for role, spec in roles.items():
        spec = dict(spec)
        if not font_path(spec["file"]).exists():
            spec["file"] = fetch(spec["family"], int(spec.get("weight", 400)), spec.get("style") == "italic")
        orig = metrics(spec["file"])
        text = texts_by_role.get(role, "")
        miss = covers(spec["file"], text) if text else []
        if miss:
            fam, w = fb_table[spec.get("kind", "sans")]
            italic = spec.get("style") == "italic" and fam in ("EB Garamond",)
            file = (("EBGaramond-Italic-Variable.ttf" if italic else BUNDLED_FAMILY[fam]) if fam in BUNDLED_FAMILY
                    else fetch(fam, w))
            m = metrics(file)
            still = covers(file, text)
            new = {"family": fam, "file": file, "style": "italic" if italic else "normal", "weight": w,
                   "kind": spec.get("kind", "sans"), "swap": True, "swapped_from": spec["family"],
                   "missing": "".join(miss[:20]), "still_missing": "".join(still[:20]),
                   # cap-height match only between cased scripts; Arabic, CJK, Indic... keep the original size
                   "k": round(orig["cap"] / m["cap"], 3) if m["cap"] and script in CASED else 1.0}
            new["r"] = R_OVERRIDE.get((file, "rtl" if rtl else "ltr"), m["r"])
            out[role] = {**spec, **new}
        else:
            out[role] = {**spec, "swap": False, "k": 1.0,
                         "r": spec.get("r") or R_OVERRIDE.get((spec["file"], "rtl" if rtl else "ltr"), orig["r"])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["check", "fetch"])
    ap.add_argument("--lang", default="en")
    ap.add_argument("--text", default="")
    ap.add_argument("--family")
    ap.add_argument("--weight", type=int, default=400)
    a = ap.parse_args()
    if a.what == "fetch":
        print(fetch(a.family, a.weight))
        return
    res = resolve_roles(None, a.lang, {r: a.text for r in DEFAULT_ROLES})
    for role, s in res.items():
        print(role, {k: v for k, v in s.items() if k != "kind"})


if __name__ == "__main__":
    main()
