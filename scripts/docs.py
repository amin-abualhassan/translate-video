"""Readable scripts: work/source_script.md (timed source transcript + on-screen text) and work/<lang>/script.md
(source | target side by side with timings, slot fit and the on-screen texts).

Usage: python docs.py --job <job> --lang es [--cross en]     # --cross adds another language's column
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import job_paths, load_json, source_end, source_text, target_text, variant_paths  # noqa: E402


def plain(s: str) -> str:
    s = re.sub(r"\{[a-z]\}", "", s or "")
    s = re.sub(r"<br\s*/?>", " / ", s)
    return re.sub(r"<[^>]+>", "", s).replace("|", "\\|").strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--lang", "--variant", dest="variant", default="en")
    ap.add_argument("--cross", default=None, help="another language tag to show alongside")
    a = ap.parse_args()
    job = job_paths(a.job)
    W = job["work"]
    vp = variant_paths(job, a.variant)
    sc = load_json(vp["script"])["segments"]
    inv = load_json(vp["inventory"])["events"]
    segs = load_json(W / "segments.json")["segments"] if (W / "segments.json").exists() else sc
    L = ["# Source script", "", "## Speech (timed)", "", "| id | start | end | speaker | text |", "|---|---|---|---|---|"]
    for s in segs:
        L.append(f"| {s['id']} | {s['start']:.2f} | {source_end(s):.2f} | {s.get('speaker', '')} | {plain(source_text(s))} |")
    L += ["", "## On-screen text", "", "| id | visible (s) | box | font | text |", "|---|---|---|---|---|"]
    for e in inv:
        L.append(f"| {e['id']} | {e.get('t0', 0):.2f}–{e.get('t1', 0):.2f} | {e.get('box')} | {e.get('font')} | "
                 f"{plain(source_text(e))} |")
    (W / "source_script.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    man = {c["id"]: c for c in load_json(vp["tts"] / "manifest.json")["clips"]} if (vp["tts"] / "manifest.json").exists() else {}
    cross = {}
    if a.cross:
        cp = variant_paths(job, a.cross)
        if cp["script"].exists():
            cross = {x["id"]: x for x in load_json(cp["script"])["segments"]}
    T = vp["tag"]
    hdr = f"| id | src start–end | {T} start–end | source | {T} |" + (f" {a.cross.upper()} |" if cross else "") + " fit |"
    L = [f"# Script — source / {T}", "", "Each clip starts at its source segment's start.", "", "## Speech", "", hdr,
         "|" + "---|" * (hdr.count("|") - 1)]
    for x in sc:
        c = man.get(x["id"], {})
        fit = []
        if c.get("tempo", 1.0) != 1.0:
            fit.append(f"atempo {c['tempo']}")
        if c.get("speed", 1.0) != 1.0:
            fit.append(f"speed {c['speed']}")
        if c.get("over", 0) > 0:
            fit.append(f"OVER {c['over']:.2f}s")
        row = (f"| {x['id']} | {x['start']:.2f}–{source_end(x):.2f} | {c.get('start', 0):.2f}–{c.get('end', 0):.2f} | "
               f"{plain(source_text(x))} | {plain(target_text(x))} |")
        if cross:
            row += f" {plain(target_text(cross.get(x['id'], {})))} |"
        L.append(row + f" {', '.join(fit)} |")
    L += ["", "## On-screen text", "", f"| id | visible (s) | source | {T} |", "|---|---|---|---|"]
    for e in inv:
        tx = target_text(e)
        tx = "(sources list)" if tx == "SOURCES_HTML" else plain(tx)
        L.append(f"| {e['id']} | {e.get('t0', 0):.2f}–{e.get('t1', 0):.2f} | {plain(source_text(e))} | {tx} |")
    vp["md"].write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {W / 'source_script.md'} and {vp['md']}")


if __name__ == "__main__":
    main()
