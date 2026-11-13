"""Text render: build the HyperFrames composition with every translated text event + karaoke captions, then render
it as a transparent overlay (ProRes 4444 MOV with alpha) at the source resolution and exact fps.

Layout per event (measured from the source):
  - font size: from the original text's ink width (`ref`, else the source text; original role font) unless `size`;
  - first-line baseline: ink top of the original minus the ref's cap offset; Chrome baseline from font metrics
    (fonts.py; a swapped font is scaled by k to the original cap height);
  - x: centre / left edge / right edge of the original ink box (align); RTL targets mirror edge alignment;
  - shrink-to-fit when the target is wider than the allowed width (maxw, clip, keepout, or 1.15x the original);
    more than 10 % shrink is reported (reword instead).
Animation per event: per-frame opacity and (dx, dy) from work/tracks_clean.json (else tracks.json) on one paused
GSAP timeline. Captions: phrases from work/<lang>/words.json (target voice word timings); phrase on at its first
word, words go `dim` -> 100 % at their spoken start, phrase off at the next phrase (or 0.45 s after a pause).
Style (inventory `style`, all optional): caption {size, baseline, cx, maxw, dim, font, weight, max_words, max_chars,
glue[], accents{letter: color}}, cite {size, lh}, rtl_scale {display, serif, sans}; `colors` {name: hex} become classes.
Events with `cover` {color, pad, radius} get a styled box over the original text (fallback when removal fails).

Usage:
  python overlay.py --job <job> --lang es [--only-build] [--snapshot 15.6,52.6] [--render]
Writes work/<lang>/hf_overlay/ (index.html, fonts, gsap), overlay_layout.json, and overlay.mov with --render.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common import (HF, NO_SPACE_LANGS, VISION_PY, base_lang, disk_guard, ensure, heavy, is_rtl,  # noqa: E402
                    job_paths, load_json, save_json, script_of_lang, source_text, source_video, target_text,
                    variant_paths)
from fonts import DEFAULT_ROLES, font_path, resolve_roles  # noqa: E402

MAX_SHRINK = 0.90  # a translated text may be set at most 10 % smaller than the original; beyond that, reword
NNBSP, THIN = " ", " "
# words a caption phrase must not end on (they belong with the next word); extend per job with style.caption.glue
GLUE = {"ru": set("в во и а но не ни на с со к ко о об от до по за из у для как что же бы ли то при без над под".split()),
        "uk": set("в у і й та а але не ні на з із зі к до від по за для як що же б би при без над під".split()),
        "fr": set("à au aux de du des le la les l’ d’ un une et en ne n’ que qu’ qui sur par pour dans avec "
                  "sans ce cet cette ces se s’ s’y y son sa ses leur leurs ou mais entre chez vers sous selon "
                  "il elle on ils je tu nous vous plus très moins si tout".split()),
        "es": set("a al de del el la los las un una y e o u en con por para que se su sus sin sobre entre".split()),
        "it": set("a al alla di del della il lo la i gli le un una e o in con per che su da tra fra".split()),
        "pt": set("a ao à de do da dos das o os as um uma e ou em no na com por para que se sem sobre".split()),
        "de": set("der die das den dem des ein eine einen und oder in im an am auf mit von zu zum zur für".split())}
PHRASE_LIMITS = {"fr": (5, 24), "es": (5, 24), "it": (5, 24), "pt": (5, 24), "ja": (1, 14), "zh": (1, 12)}


def text_of(h: str | None) -> str:
    t = re.sub(r"<br\s*/?>", "\n", h or "")
    t = re.sub(r"<[^>]+>", "", t)
    return html.unescape(t)


def typo_html(s: str, lang: str | None = None) -> str:
    """U+202F (French narrow no-break space) -> thin space glued to the next character in a no-wrap span (most
    fonts lack U+202F). Cyrillic: a dash never starts a line, hyphenated words never break."""
    s = re.sub(NNBSP + r"(\S)", lambda m: f"<span class='nb'>{THIN}{m.group(1)}</span>", s)
    if lang and script_of_lang(lang) == "cyrillic":
        parts = re.split(r"(<[^>]+>)", s)
        for i, p in enumerate(parts):
            if p.startswith("<"):
                continue
            p = re.sub(r" ([—–]) ", " \\1 ", p)
            parts[i] = re.sub(r"(\w+(?:-\w+)+)", r"<span class='nb'>\1</span>", p)
        s = "".join(parts)
    return s


def pil_font(spec: dict, size: float = 100):
    from PIL import ImageFont
    f = ImageFont.truetype(str(font_path(spec["file"])), int(round(size)))
    try:
        f.set_variation_by_axes([spec.get("weight", 400)])
    except Exception:
        pass  # static font
    return f


def curve(tr: dict, fps: float):
    """(frame, opacity, dx, dy) with smoothing / quantisation."""
    import numpy as np
    from scipy.ndimage import median_filter
    f = np.array(tr["f"])
    al = np.clip(np.array(tr["alpha"], float), 0, 1.2)
    al = np.where(np.array(tr["score"]) >= 0.5, al, 0.0)  # score gate: only while the tracked patch is this text
    al = median_filter(al, 3, mode="nearest")
    al = np.where(al >= 0.93, 1.0, al)
    al = np.where(al <= 0.05, 0.0, al)
    al = np.clip(np.round(al / 0.02) * 0.02, 0, 1)
    ok = (np.array(tr["score"]) >= 0.55) & (np.array(tr["alpha"]) >= 0.15)
    dx = np.array(tr["dx"], float); dy = np.array(tr["dy"], float)
    if ok.any():
        idx = np.where(ok)[0]
        near = idx[np.abs(np.arange(len(f))[:, None] - idx[None, :]).argmin(1)]
        dx, dy = dx[near], dy[near]
    else:
        dx[:] = 0; dy[:] = 0
    dx = median_filter(dx, 3, mode="nearest"); dy = median_filter(dy, 3, mode="nearest")
    return [(int(a), float(b), int(c), int(d)) for a, b, c, d in zip(f, al, dx, dy)]


def styles(inv: dict, W: int, H: int) -> dict:
    """Job style with defaults scaled from the 1080x1920 reel the pipeline was calibrated on."""
    sx, sy = W / 1080, H / 1920
    st = inv.get("style") or {}
    cap = {"size": 64.7 * sx, "baseline": 1409.5 * sy, "cx": W / 2, "maxw": 880 * sx, "dim": 0.3, "font": None,
           "weight": None, "accents": None, **(st.get("caption") or {})}
    cite = {"size": 23.7 * sx, "lh": 30.0 * sx, **(st.get("cite") or {})}
    return {"caption": cap, "cite": cite, "rtl_scale": {"display": 1.0, "serif": 0.85, "sans": 0.9,
                                                        **(st.get("rtl_scale") or {})}}


def layout(e: dict, tr: dict | None, base_roles: dict, roles: dict, sty: dict, W: int, rtl: bool) -> dict:
    """Size and position of one event. S comes from the original ink (original role font); the target text is
    measured in the font it will be set in (a swap is scaled by k to the same cap height)."""
    kind = e["font"]
    spec0, spec = base_roles[kind], roles[kind]
    ink = (tr or {}).get("ink_box") or e["box"]
    src = text_of(source_text(e)) or text_of(target_text(e))
    if e.get("kind") == "cite":
        S = sty["cite"]["size"]
    elif e.get("kind") == "sources":
        S = e.get("size") or sty["cite"]["size"]
    elif e.get("size"):
        S = float(e["size"])
    else:
        ref = e.get("ref") or src.split("\n")[0]
        b = pil_font(spec0).getbbox(ref, anchor="ls")
        S = (ink[2] - ink[0]) / max(1, b[2] - b[0]) * 100
    lh = e.get("lh", 1.0)
    S_orig = S
    S = S * spec.get("k", 1.0)
    out = {"S": round(S, 2), "lh": lh, "S_orig": round(S_orig, 2), "font": spec["family"]}
    # RTL text is shaped and fitted in the browser (PIL can't shape it): measure the source as a stand-in
    tgt = src if rtl else text_of(target_text(e) if target_text(e) != "SOURCES_HTML" else "")
    plain = tgt.replace(NNBSP, THIN).split("\n")
    fnt = pil_font(spec, 100)
    widths = [fnt.getlength(x) * S / 100 for x in plain]
    if e.get("tracking"):
        widths = [w + len(x) * e["tracking"] * S for w, x in zip(widths, plain)]
    ow = ink[2] - ink[0]
    maxw = e.get("maxw")
    if not maxw:
        if e.get("clip"):
            maxw = e["clip"][2] - ink[0] - 8
        elif "keepout" in e:
            maxw = e["keepout"][0][0] - ink[0] - 8
        elif e["align"] == "center":
            maxw = min(W * 0.926, max(ow * 1.15, ow + 60))
        else:
            maxw = ow * 1.3
    if e.get("kind") in ("cite", "sources"):
        maxw = None
    out["maxw"] = round(maxw, 1) if maxw else None
    out["ink"] = list(ink)
    if maxw and widths and max(widths) > maxw and not rtl:
        out["S"] = round(S * maxw / max(widths), 2)
        out["shrunk"] = round(maxw / max(widths), 3)
    S2 = out["S"]
    r = spec["r"]
    if e.get("kind") == "cite":
        n_lines_src = max(1, round((ink[3] - ink[1] + 8) / sty["cite"]["lh"]))
        out.update({"mode": "cite", "cx": (ink[0] + ink[2]) / 2, "cy": (ink[1] + ink[3]) / 2, "w": e.get("width", 800),
                    "lines_src": n_lines_src})
        return out
    if e.get("kind") == "sources":
        x, top, w = e.get("rect") or (ink[0], ink[1], ink[2] - ink[0])
        out.update({"mode": "sources", "x": x, "top": top, "w": w})
        return out
    ref = e.get("ref") or src.split("\n")[0]
    b = pil_font(spec0).getbbox(ref, anchor="ls")
    base = ink[1] - b[1] * S_orig / 100       # baseline of the original first line
    top = base - ((lh - 1) / 2 + r) * S2     # css top of the line box
    if e["align"] == "center":
        out.update({"mode": "center", "cx": (ink[0] + ink[2]) / 2, "top": top})
    elif e["align"] == "left":
        out.update({"mode": "left", "x": ink[0] - b[0] * S_orig / 100, "top": top})
    else:
        out.update({"mode": "right", "x": ink[2], "top": top})
    out["base"] = round(base, 1)
    return out


def glue_dashes(words: list[dict]) -> list[dict]:
    """A standalone dash belongs to the word before it (a caption phrase never starts with a dash)."""
    out = []
    for w in words:
        if out and re.fullmatch(r"[—–-]", w["w"]):
            out[-1] = dict(out[-1], w=out[-1]["w"] + "00a0" + w["w"], e=w["e"])
        else:
            out.append(w)
    return out


def phrases(words_doc: dict, lang: str | None = None, cap: dict | None = None) -> list[dict]:
    cap = cap or {}
    bl = base_lang(lang or "en")
    glue = (GLUE.get(bl) or set()) | set(cap.get("glue") or [])
    max_w, max_c = PHRASE_LIMITS.get(bl, (4, 20))
    max_w, max_c = cap.get("max_words") or max_w, cap.get("max_chars") or max_c
    j = "" if bl in NO_SPACE_LANGS else " "
    # captions never run into a stretch the original shows without captions (segments with caption: false)
    stops = sorted(s["start"] for s in words_doc["segments"] if not s.get("caption", True))
    segs = [s for s in words_doc["segments"] if s.get("caption", True)]

    def split_glue(cur: list) -> tuple[list, list]:
        # don't end on a preposition / conjunction / particle / pronoun, nor on the one short word it binds to
        carry, short_used = [], False
        while len(cur) > 1:
            if cur[-1]["w"].lower().strip("«»\"").replace("'", "’") in glue:
                carry.insert(0, cur.pop())
            elif carry and not short_used and len(cur) > 2 and len(cur[-1]["w"]) <= 4 and cur[-1]["w"][-1].isalpha():
                carry.insert(0, cur.pop())
                short_used = True
            else:
                break
        return cur, carry

    out = []
    for s in segs:
        cur = []
        for w in (glue_dashes(s["words"]) if glue else s["words"]):
            if glue and len(cur) >= 2 and len(j.join(x["w"] for x in cur + [w])) > max_c + 6:
                head, carry = split_glue(cur)
                out.append(head); cur = carry
            cur.append(w)
            txt = j.join(x["w"] for x in cur)
            end_punct = re.search(r"[,.:;?!،؛؟。、！？]$", w["w"])
            if (j and len(cur) >= max_w) or len(txt) >= max_c or (end_punct and len(cur) >= 2):
                carry = []
                if glue and not end_punct:
                    cur, carry = split_glue(cur)
                out.append(cur); cur = carry
        if cur:
            if out and len(cur) == 1 and len(j.join(x["w"] for x in out[-1] + cur)) <= max_c + 6 and out[-1][0] in s["words"]:
                out[-1] = out[-1] + cur
            else:
                out.append(cur)
    res = []
    for i, p in enumerate(out):
        start = p[0]["s"] - 0.04
        nxt = out[i + 1][0]["s"] - 0.04 if i + 1 < len(out) else p[-1]["e"] + 0.6
        end = nxt if nxt - p[-1]["e"] < 0.8 else p[-1]["e"] + 0.45
        stop = next((x for x in stops if x > start), None)
        if stop is not None:
            end = min(end, stop - 0.02)
        res.append({"words": p, "start": round(max(0, start), 3), "end": round(end, 3), "joiner": j})
    return res


BASE_CSS = """
html,body{margin:0;background:transparent}
#root{position:relative;width:__W__px;height:__H__px;overflow:hidden}
.ev{position:absolute;white-space:nowrap;opacity:0;will-change:opacity,transform}
.ev.wrap{white-space:normal}
.cov{position:absolute;opacity:0}
.glow{text-shadow:0 0 10px color-mix(in srgb,currentColor 55%,transparent),0 0 26px color-mix(in srgb,currentColor 28%,transparent)}
.caps{font-style:normal;font-weight:500;letter-spacing:0.07em;color:var(--accent)}
.cite{color:var(--c-grey,#B8B7B1);text-align:center}
.src p{margin:0 0 8px 0}.src .b{padding-left:18px;text-indent:-18px;color:#E2DED2}
.src .n{font-style:italic;color:var(--c-grey,#B8B7B1);padding-left:18px;text-indent:-18px}
#cap{position:absolute;left:0;width:__W__px;text-align:center;white-space:nowrap}
.ph{position:absolute;left:0;width:100%;opacity:0}
.w{opacity:__dim__;text-shadow:0 2px 6px rgba(0,0,0,0.55)}
.cw{color:#FFFFFF}
.nb{white-space:nowrap}
"""
RTL_CSS = """
.ev{direction:rtl}
.caps{letter-spacing:0}
#cap{direction:rtl}
.src{direction:rtl;text-align:right}
.src .b,.src .n{padding-left:0;padding-right:18px;text-indent:-18px}
.src .n{font-style:normal}
.src .lat{display:block;direction:ltr;text-align:right;font-size:0.92em;color:#CFCAC0}
bdi{unicode-bidi:isolate}
"""


def role_css(roles: dict, cap_role: str, cap_weight, arabic: bool) -> str:
    out = []
    for role, s in roles.items():
        fam = f"R_{role}"
        out.append(f'@font-face{{font-family:"{fam}";src:url("fonts/{s["file"]}");font-style:{s.get("style", "normal")};'
                   f'font-weight:1 1000}}')
        out.append(f'.{role}{{font-family:"{fam}";font-style:{s.get("style", "normal")};font-weight:{s.get("weight", 400)}'
                   + (";letter-spacing:0" if arabic else "") + "}")
        if s.get("k", 1.0) != 1.0:
            out.append(f".ev .{role}{{font-size:{s['k']}em}}")  # inline spans keep the surrounding cap height
        if s.get("kind") == "display":
            out.append(f".ev .{role}{{line-height:0}}")
    c = roles[cap_role]
    out.append(f'#cap{{font-family:"R_{cap_role}";font-weight:{cap_weight or c.get("weight", 400)}}}')
    out.append('.caps{font-family:"R_' + next((r for r, s in roles.items() if s.get("kind") == "serif"), cap_role) + '"}')
    return "\n".join(out)


def build(job: dict, a) -> Path:
    Wd = job["work"]
    vp = variant_paths(job, getattr(a, "variant", None))
    lang = vp["lang"]
    rtl = is_rtl(lang)
    inv = load_json(vp["inventory"])
    probe = load_json(Wd / "probe.json")
    W, H = probe["width"], probe["height"]
    fr = Fraction(probe["fps"])
    fps = float(fr)
    dur = probe["nb_frames"] / fps
    sty = styles(inv, W, H)
    pre = load_json(Wd / "tracks.json")
    tp = Wd / "tracks_clean.json"
    tracks = dict(pre)
    if tp.exists():  # clean-plate opacity where it was refined, source pre-pass elsewhere
        tracks.update({k: v for k, v in load_json(tp).items() if k != "captions"})
    if vp["words"].exists():
        words = load_json(vp["words"])
    else:  # layout check before the voice exists: events only, no captions
        print(f"note: {vp['words'].name} missing -> building without captions")
        words = {"segments": []}

    # role fonts: the original's (for measuring) and this language's (swapped where the script isn't covered)
    roles_in = inv.get("roles") or DEFAULT_ROLES
    cap_role = sty["caption"]["font"] or next((r for r, s in roles_in.items() if s.get("kind") == "display"),
                                              next(iter(roles_in)))
    texts: dict[str, str] = {}
    for e in inv["events"]:
        if e.get("skip"):
            continue
        t = target_text(e)
        if t == "SOURCES_HTML":
            t = inv.get("sources_html", "")
        texts[e["font"]] = texts.get(e["font"], "") + text_of(t)
        for r in roles_in:  # inline spans of other roles
            if f"class='{r}'" in t or f'class="{r}"' in t:
                texts[r] = texts.get(r, "") + text_of(t)
    texts[cap_role] = texts.get(cap_role, "") + " ".join(w["w"] for s in words["segments"] for w in s["words"])
    base_roles = resolve_roles(roles_in, "en", {})
    roles = resolve_roles(roles_in, lang, texts, rtl)
    for r, s in roles.items():
        if s.get("swap"):
            print(f"font swap [{lang}] {r}: {s['swapped_from']} -> {s['family']} {s['weight']} (missing {s['missing']!r}, "
                  f"k {s['k']}, r {s['r']})" + (f" STILL MISSING {s['still_missing']!r}" if s["still_missing"] else ""))

    proj = vp["hf"]
    (proj / "fonts").mkdir(parents=True, exist_ok=True)
    for s in roles.values():
        shutil.copy2(font_path(s["file"]), proj / "fonts" / s["file"])
    shutil.copy2(HERE / "gsap.min.js", proj / "gsap.min.js")
    colors = inv.get("colors") or {}
    accent = colors.get("gold") or next(iter(colors.values()), "#FFFFFF")
    css = BASE_CSS.replace("__W__", str(W)).replace("__H__", str(H)).replace("__dim__", str(sty["caption"]["dim"]))
    css += ":root{" + ";".join(f"--c-{k}:{v}" for k, v in colors.items()) + f";--accent:{accent}}}\n"
    css += "\n".join(f".{k}{{color:var(--c-{k})}}" for k in colors) + "\n"
    acc = sty["caption"]["accents"] or {"g": "gold", "b": "blue"}
    css += "\n".join(f".c{m}{{color:{colors.get(c, c if c.startswith('#') else '#FFFFFF')}}}" for m, c in acc.items()) + "\n"
    css += role_css(roles, cap_role, sty["caption"]["weight"], script_of_lang(lang) == "arabic")
    if rtl:
        css += RTL_CSS

    divs, anims, report = [], {}, {}
    for e in inv["events"]:
        if e.get("skip"):
            continue  # left untouched in the video
        tr = tracks.get(e["id"])
        lt = layout(e, pre.get(e["id"]), base_roles, roles, sty, W, rtl)
        report[e["id"]] = lt
        kind = e["font"]
        cls = ["ev", kind]
        if e.get("glow"):
            cls.append("glow")
        S = lt["S"]
        st = [f"font-size:{S}px", f"line-height:{round(lt['lh'] * S, 2)}px"]
        text = target_text(e)
        inner = typo_html(inv.get("sources_html", "") if text == "SOURCES_HTML" else text, lang)
        if e.get("cover"):  # styled cover box over the original text (removal fallback)
            c = e["cover"]
            x0, y0, x1, y1 = lt["ink"]
            p = c.get("pad", 12)
            divs.append(f"<div id='{e['id']}_cov' class='cov' style='left:{x0 - p}px;top:{y0 - p}px;width:{x1 - x0 + 2 * p}px;"
                        f"height:{y1 - y0 + 2 * p}px;background:{c.get('color', '#000')};border-radius:{c.get('radius', 0)}px'></div>")
        if rtl and lt["mode"] in ("center", "left", "right"):
            # same box, size per role kind; blocks against an edge are right-aligned (RTL start) at their own right
            # edge or a shared group edge (rtl_anchor); final fit + baseline are set in the browser
            ks = sty["rtl_scale"].get(roles[kind].get("kind", "sans"), 1.0)
            S = round(lt["S"] * ks * e.get("rtl_scale", e.get("ar_scale", 1.0)), 2)
            lt["base"] = round(lt["base"] + e.get("rtl_dy", e.get("ar_dy", 0)), 1)
            lt["S_rtl"] = S
            st = [f"font-size:{S}px", f"line-height:{round(lt['lh'] * S, 2)}px", f"top:{lt['top']:.1f}px"]
            if lt["mode"] == "center":
                st += [f"left:{lt['cx'] - W / 2:.1f}px", f"width:{W}px", "text-align:center"]
            else:
                xr = e.get("rtl_anchor") or e.get("ar_anchor") or (lt["ink"][2] if lt["mode"] == "left" else lt["x"])
                st += ["left:0px", f"width:{xr:.1f}px", "text-align:right"]
            mw = lt.get("maxw") or W * 0.926
            anchor = e.get("rtl_anchor") or e.get("ar_anchor")
            if anchor and lt["mode"] == "left":
                mw = max(mw, anchor - lt["ink"][0])
            data = (f" data-base='{lt['base']}' data-r='{roles[kind]['r']}' data-lh='{lt['lh']}' "
                    f"data-maxw='{mw:.0f}'")
            divs.append(f"<div id='{e['id']}' class='{' '.join(cls)}' style='{';'.join(st)}'{data}>"
                        f"<span class='in'>{inner}</span></div>")
        else:
            if lt["mode"] == "center":
                st += [f"left:{lt['cx'] - W / 2:.1f}px", f"width:{W}px", "text-align:center", f"top:{lt['top']:.1f}px"]
            elif lt["mode"] == "left":
                st += [f"left:{lt['x']:.1f}px", f"top:{lt['top']:.1f}px"]
            elif lt["mode"] == "right":
                st += ["left:0px", f"width:{lt['x']:.1f}px", "text-align:right", f"top:{lt['top']:.1f}px"]
            elif lt["mode"] == "cite":
                cls += ["wrap", "cite"]
                fs = S * (0.85 if rtl else 1.0)
                st = [f"font-size:{fs:.1f}px", f"line-height:{sty['cite']['lh']}px", f"left:{lt['cx'] - lt['w'] / 2:.1f}px",
                      f"width:{lt['w']}px", f"top:{lt['cy']:.1f}px", "transform-origin:50% 0"]
                lt["center_v"] = True
            elif lt["mode"] == "sources":
                cls += ["wrap"]
                fs = S * (0.85 if rtl else 1.0)
                st = [f"font-size:{fs:.1f}px", f"line-height:{sty['cite']['lh']}px", f"left:{lt['x']}px",
                      f"width:{lt['w']}px", f"top:{lt['top']}px"]
            if e.get("tracking") and not rtl:
                st.append(f"letter-spacing:{e['tracking']}em")
            divs.append(f"<div id='{e['id']}' class='{' '.join(cls)}' style='{';'.join(st)}'>{inner}</div>")
        if tr:
            # opacity from `tr` (clean refinement if present), positions from the pre-pass
            pmap = {f: (dx, dy) for f, _, dx, dy in curve(pre[e["id"]], fps)} if e["id"] in pre else {}
            keys, last = [], None
            for f, al, dx, dy in curve(tr, fps):
                dx, dy = pmap.get(f, (dx, dy))
                v = (round(al, 2), dx, dy) if al > 0 else (0.0, 0, 0)
                if v != last:
                    keys.append([round(f / fps, 4), *v])
                    last = v
            if last and last[0] > 0:
                keys.append([round((tr["f"][-1] + 1) / fps, 4), 0.0, 0, 0])
            anims[e["id"]] = {"keys": keys, "vcenter": bool(lt.get("center_v"))}
            if e.get("cover"):
                anims[e["id"] + "_cov"] = {"keys": [[k[0], min(1.0, k[1] * 3), k[2], k[3]] for k in keys], "vcenter": False}

    # captions
    cs = sty["caption"]
    ph = phrases(words, lang, cs)
    cap_divs = []
    crole = roles[cap_role]
    cap_size = round(cs["size"] * crole.get("k", 1.0) * (0.96 if rtl else 1.0), 2)
    cap_top = cs["baseline"] - crole["r"] * cap_size
    for i, p in enumerate(ph):
        spans = []
        for j, w in enumerate(p["words"]):
            c = f"c{w['accent']}" if w.get("accent") else "cw"
            spans.append(f"<span id='p{i}w{j}' class='w {c}'>{html.escape(w['w']).replace(NNBSP, THIN)}</span>")
        cap_divs.append(f"<div id='p{i}' class='ph'><span class='pin'>{p['joiner'].join(spans)}</span></div>")
    cap_left = cs["cx"] - W / 2
    cap_html = (f"<div id='cap' style='left:{cap_left:.1f}px;top:{cap_top:.1f}px;font-size:{cap_size}px;"
                f"line-height:{cap_size}px'>" + "".join(cap_divs) + "</div>")
    cap_anim = [{"id": f"p{i}", "start": p["start"], "end": p["end"],
                 "words": [round(max(p["start"], w["s"] - 0.06), 3) for w in p["words"]]} for i, p in enumerate(ph)]

    script = """
(function(){
  var A = __ANIMS__, C = __CAPS__;
  function fit(){
    // RTL text: shrink to the allowed width as shaped by the browser, then set the top from the baseline
    document.querySelectorAll('.ev[data-maxw]').forEach(function(el){
      var mw = parseFloat(el.dataset.maxw), fs = parseFloat(el.style.fontSize), lh = parseFloat(el.dataset.lh);
      var w = el.querySelector('.in').getBoundingClientRect().width;
      if (w > mw) { fs = fs * mw / w; el.style.fontSize = fs + 'px'; el.style.lineHeight = (fs * lh) + 'px'; }
      el.style.top = (parseFloat(el.dataset.base) - ((lh - 1) / 2 + parseFloat(el.dataset.r)) * fs) + 'px';
    });
    document.querySelectorAll('.ph .pin').forEach(function(pin){
      var w = pin.getBoundingClientRect().width, mw = __CAPMAXW__;
      if (w > mw) { pin.style.fontSize = (100 * mw / w) + '%'; }
    });
  }
  function go(){
    fit();
    var tl = gsap.timeline({paused:true});
    Object.keys(A).forEach(function(id){
      var el = document.getElementById(id), a = A[id];
      if (a.vcenter) { el.style.top = (parseFloat(el.style.top) - el.offsetHeight/2) + 'px'; }
      a.keys.forEach(function(k){ tl.set(el, {opacity:k[1], x:k[2], y:k[3]}, k[0]); });
    });
    C.forEach(function(p){
      var el = document.getElementById(p.id);
      tl.set(el, {opacity:1}, p.start);
      tl.set(el, {opacity:0}, p.end);
      p.words.forEach(function(t, j){
        tl.to('#' + p.id + 'w' + j, {opacity:1, duration:0.1, ease:'none'}, t);
      });
    });
    tl.set({}, {}, __DUR__);
    window.__timelines = window.__timelines || {};
    window.__timelines["main"] = tl;
  }
  document.fonts.ready.then(go);
})();
""".replace("__ANIMS__", json.dumps(anims)).replace("__CAPS__", json.dumps(cap_anim)).replace("__DUR__", f"{dur:.4f}") \
      .replace("__CAPMAXW__", str(cs["maxw"]))
    fps_attr = str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"
    page = f"""<!doctype html>
<html lang="{lang}"{' dir="rtl"' if rtl else ''}>
<head><meta charset="UTF-8"><meta name="viewport" content="width={W}, height={H}"><title>{vp['tag']} text overlay</title>
<script src="gsap.min.js"></script>
<style>{css}</style></head>
<body><div id="root" data-composition-id="main" data-start="0" data-width="{W}" data-height="{H}" data-fps="{fps_attr}" data-duration="{dur:.4f}">
{''.join(divs)}
{cap_html}
</div>
<script>{script}</script></body></html>
"""
    (proj / "index.html").write_text(page, encoding="utf-8")
    save_json(vp["layout"], {"events": report, "fonts": {r: {k: v for k, v in s.items() if k != "kind"}
                                                         for r, s in roles.items()},
                             "captions": [{"text": p["joiner"].join(w["w"] for w in p["words"]), "start": p["start"],
                                           "end": p["end"]} for p in ph]})
    shr = {k: v["shrunk"] for k, v in report.items() if "shrunk" in v}
    print(f"built {proj / 'index.html'}: {len(divs)} events, {len(ph)} caption phrases; shrunk: {shr}")
    too = {k: v for k, v in shr.items() if v < MAX_SHRINK}
    if too:
        print(f"WARN shrink below {MAX_SHRINK} (reword or rebalance these): {too}")
    if rtl:
        print("note: RTL text is fitted in the browser; check snapshots (--snapshot) for fit")
    return proj


def hf(args: list, cwd: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ, NO_COLOR="1", PYTHONUTF8="1", HYPERFRAMES_SKIP_SKILLS="1")
    return subprocess.run(HF + [str(x) for x in args], cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--snapshot", default="", help="comma list of seconds: render|source pairs to work/<lang>/overlay_snap")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--only-build", action="store_true")
    ap.add_argument("--lang", "--variant", dest="variant", default="en", help="target language tag (work/<lang>/)")
    a = ap.parse_args()
    ensure(VISION_PY)
    job = job_paths(a.job)
    proj = build(job, a)
    if a.only_build:
        return
    r = hf(["lint", "."], proj)
    print("lint:", (r.stdout + r.stderr).strip().splitlines()[-3:])
    vp = variant_paths(job, a.variant)
    if a.snapshot:
        sd = vp["dir"] / "overlay_snap"
        shutil.rmtree(sd, ignore_errors=True)
        r = hf(["snapshot", ".", "--at", a.snapshot, "--no-end", "--describe", "false", "-o", sd, "--timeout", "20000",
                "--against", source_video(job)], proj)
        print("snapshot:", r.returncode, (r.stdout + r.stderr).strip().splitlines()[-2:])
    if a.render:
        # MOV (ProRes 4444 + alpha) streams frames at --workers 1; a png-sequence would park every frame on disk
        probe = load_json(job["work"] / "probe.json")
        need = probe["duration_s"] * probe["width"] * probe["height"] / (1080 * 1920) * 0.0150
        disk_guard(vp["dir"], need, label="overlay render (ProRes 4444)")
        out = vp["overlay"]
        with heavy("overlay render"):
            r = hf(["render", ".", "--format", "mov", "--workers", "1", "-o", out, "--quiet"], proj)
        print("render:", r.returncode, (r.stdout + r.stderr).strip()[-1500:])
        if r.returncode != 0:
            raise SystemExit("overlay render failed")
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames",
                             "-of", "json", str(out)], capture_output=True, text=True).stdout
        print(f"overlay frames: {pr}")


if __name__ == "__main__":
    main()
