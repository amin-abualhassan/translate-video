"""Step 6a: remove every original text event with LaMa (big-lama TorchScript, GPU), frame by frame.

Masks per frame come from work/inventory.json + work/tracks.json:
  rect = (box U ink_box) + pad, shifted by the event's tracked (dx, dy); active while the text is visible
  (alpha > --on, +-3 frames); minus `keepout` rects (shifted with the event); limited to `clip`
  (a box interior, so borders survive). Caption band: OCR caption windows -> one band rect.
Each connected mask region is filled on a crop with --margin px of context; only masked pixels
(feathered 2 px) are written back. Method per region: if the 6 px ring around the mask is flat and dark
(max luma < --flat-max, std < --flat-std) a smooth push-pull membrane fill (exact boundary match, no
texture, temporally stable); otherwise LaMa. Colour path: bt709 yuv -> rgb24 -> bt709 yuv (x264 crf 12).

Full run (no --start/--end/--out) is memory-safe: --chunk frames at a time into work/clean_chunks/, each chunk
written to disk before the next; resumable (finished chunks are skipped); waits while free RAM < --min-free-gb;
the --overlap frames before each chunk are re-processed and compared with the previous chunk (decode alignment
+ seam check) but not written twice; chunks are concatenated (stream copy) into work/clean.mp4, frame count verified.

Usage:
  python ${CLAUDE_SKILL_DIR}/scripts/inpaint.py [--job <folder>]                                  # full run, chunked + resumable
  python ${CLAUDE_SKILL_DIR}/scripts/inpaint.py --start 13 --end 20 --out work/clean_test.mp4      # test range, single stream
  python ${CLAUDE_SKILL_DIR}/scripts/inpaint.py --masks-only --start 15.6 --end 15.6   # write the mask PNG for one frame
Writes work/clean.mp4 (default) and work/clean_masks.json (per-frame active events, for QA).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from fractions import Fraction
from pathlib import Path

from common import VISION_PY, disk_guard, ensure, hold_heavy, job_paths, load_json, run, save_json, source_video

LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"


def smooth_shift(tr: dict, min_score=0.55, min_alpha=0.15):
    import numpy as np
    f = np.array(tr["f"]); dx = np.array(tr["dx"], float); dy = np.array(tr["dy"], float)
    ok = (np.array(tr["score"]) >= min_score) & (np.array(tr["alpha"]) >= min_alpha)
    if ok.any():
        idx = np.where(ok)[0]
        near = idx[np.abs(np.arange(len(f))[:, None] - idx[None, :]).argmin(1)]
        dx, dy = dx[near], dy[near]
    else:
        dx[:] = 0; dy[:] = 0
    from scipy.ndimage import median_filter
    dx = median_filter(dx, 3, mode="nearest"); dy = median_filter(dy, 3, mode="nearest")
    return {int(a): (int(round(b)), int(round(c))) for a, b, c in zip(f, dx, dy)}


def pushpull(crop, fill):
    """Smooth membrane fill: unknown pixels (fill=1) get a mask-weighted pyramid interpolation of the known ones."""
    import cv2
    import numpy as np
    K = (1 - fill).astype(np.float32)
    img = crop.astype(np.float32) * K[..., None]
    imgs, ws = [img], [K]
    while min(imgs[-1].shape[:2]) > 6:
        imgs.append(cv2.pyrDown(imgs[-1]))
        ws.append(cv2.pyrDown(ws[-1]))
    cur = imgs[-1] / np.maximum(ws[-1], 1e-6)[..., None]
    for lv in range(len(imgs) - 2, -1, -1):
        h, w = imgs[lv].shape[:2]
        up = cv2.pyrUp(cur, dstsize=(w, h))
        wl = ws[lv]
        norm = imgs[lv] / np.maximum(wl, 1e-6)[..., None]
        a = np.clip(wl * 1.0, 0, 1)[..., None]
        cur = norm * a + up * (1 - a)
    return cur


def rowfill(crop, sb, known, side: int = 8) -> bool:
    """Fill the masked pixels (sb) of a solid box row by row: linear blend between the box tone just left and just
    right of the mask in the same row (darker half of the known pixels within `side` px), smoothed over 7 rows.
    Keeps the box's vertical light profile (inner glow near the border) and meets both edges seamlessly."""
    import numpy as np
    from scipy.ndimage import median_filter
    Hc = sb.shape[0]
    rows = np.where(sb.any(1))[0]
    if not len(rows):
        return False
    L = np.full((Hc, 3), np.nan); R = np.full((Hc, 3), np.nan)
    XA = np.zeros(Hc, int); XB = np.zeros(Hc, int)

    def tone(px):
        if len(px) < 2:
            return None
        lum = px.mean(1)
        return np.median(px[lum <= np.median(lum)], axis=0)

    for y in rows:
        xs = np.where(sb[y])[0]
        xa, xb = xs.min(), xs.max()
        XA[y], XB[y] = xa, xb
        lt = tone(crop[y, max(0, xa - side):xa][known[y, max(0, xa - side):xa]])
        rt = tone(crop[y, xb + 1:xb + 1 + side][known[y, xb + 1:xb + 1 + side]])
        if lt is not None:
            L[y] = lt
        if rt is not None:
            R[y] = rt
    for A in (L, R):  # rows without samples take the nearest row that has one
        ok = ~np.isnan(A[rows, 0])
        if not ok.any():
            continue
        idx = rows[ok]
        for y in rows[~ok]:
            A[y] = A[idx[np.abs(idx - y).argmin()]]
    if np.isnan(L[rows, 0]).all() and np.isnan(R[rows, 0]).all():
        return False
    L = np.where(np.isnan(L), R, L); R = np.where(np.isnan(R), L, R)
    L[rows] = median_filter(L[rows], size=(7, 1), mode="nearest")
    R[rows] = median_filter(R[rows], size=(7, 1), mode="nearest")
    for y in rows:
        xa, xb = XA[y], XB[y]
        t = (np.arange(xa, xb + 1) - xa) / max(1, xb - xa)
        vals = L[y][None, :] * (1 - t[:, None]) + R[y][None, :] * t[:, None]
        sel = sb[y, xa:xb + 1] > 0
        crop[y, xa:xb + 1][sel] = np.clip(vals[sel], 0, 255).round().astype(np.uint8)
    return True


def build_masker(inv: dict, tracks: dict, W: int, H: int, fps: float, on: float):
    import numpy as np
    ev = []
    for e in inv["events"]:
        tr = tracks.get(e["id"])
        if not tr or e.get("cover") or e.get("skip"):
            continue  # cover: a styled box in the overlay hides the original; skip: left untouched
        al = np.array(tr["alpha"])
        act = (al > on) & (np.array(tr["score"]) >= 0.5)  # score gate: the tracked thing must be this text
        k = 3
        act = np.convolve(act.astype(int), np.ones(2 * k + 1, int), mode="same") > 0
        active = {int(f) for f, a in zip(tr["f"], act) if a}
        box = e["box"]
        ib = tr.get("ink_box") or box
        u = [min(box[0], ib[0]), min(box[1], ib[1]), max(box[2], ib[2]), max(box[3], ib[3])]
        ev.append({"id": e["id"], "rect": u, "pad": e.get("pad", 8), "active": active, "shift": smooth_shift(tr),
                   "keepout": e.get("keepout", []), "clip": e.get("clip"), "fill": e.get("fill")})
    caps = sorted(tracks.get("captions", {}).get("windows", []) + inv.get("caption_windows_extra", [])
                  + (inv.get("caption") or {}).get("windows_extra", []))
    # close gaps < 1.2 s between caption windows: the band is masked continuously through speech, so a faint
    # phrase the OCR missed (fades, transitions) can't survive
    merged = []
    for w in caps:
        if merged and w[0] - merged[-1][1] < 1.2:
            m = merged[-1]
            m[1] = max(m[1], w[1])
            m[2] = [min(m[2][0], w[2][0]), min(m[2][1], w[2][1]), max(m[2][2], w[2][2]), max(m[2][3], w[2][3])]
        else:
            merged.append([w[0], w[1], list(w[2])])
    caps = merged

    def mask_for(f: int, split: bool = False):
        """-> (mask, ids); with split=True -> (mask, ids, flats) where events with fill='flat' (text on a solid
        box) are returned separately as their own masks instead of joining the inpaint mask."""
        m = np.zeros((H, W), np.uint8)
        ids, flats = [], []
        t = f / fps
        for e in ev:
            if f not in e["active"]:
                continue
            dx, dy = e["shift"].get(f, (0, 0))
            p = e["pad"]
            x0, y0, x1, y1 = e["rect"]
            r = [max(0, x0 - p + dx), max(0, y0 - p + dy), min(W, x1 + p + dx), min(H, y1 + p + dy)]
            sub = np.zeros((H, W), np.uint8)
            sub[r[1]:r[3], r[0]:r[2]] = 1
            if e["clip"]:
                c = e["clip"]
                cm = np.zeros_like(sub)
                cm[max(0, c[1] + dy):c[3] + dy, max(0, c[0] + dx):c[2] + dx] = 1
                sub &= cm
            for k in e["keepout"]:
                sub[max(0, k[1] + dy):k[3] + dy, max(0, k[0] + dx):k[2] + dx] = 0
            if split and e["fill"] == "flat":
                flats.append((sub, cm if e["clip"] else None))
            else:
                m |= sub
            ids.append(e["id"])
        bands = [w for w in caps if w[0] <= t <= w[1]]
        if bands:
            x0 = min(w[2][0] for w in bands) - 14
            x1 = max(w[2][2] for w in bands) + 14
            y0 = min(w[2][1] for w in bands) - 12
            y1 = max(w[2][3] for w in bands) + 14
            m[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 1
            ids.append("captions")
        return (m, ids, flats) if split else (m, ids)
    return mask_for


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=None)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--margin", type=int, default=48)
    ap.add_argument("--on", type=float, default=0.04, help="alpha above which an event counts as visible")
    ap.add_argument("--masks-only", action="store_true")
    ap.add_argument("--flat-max", type=float, default=16.0, help="ring max luma for the smooth fill")
    ap.add_argument("--flat-std", type=float, default=1.2, help="ring luma std for the smooth fill")
    ap.add_argument("--chunk", type=int, default=300, help="full run: frames per chunk")
    ap.add_argument("--overlap", type=int, default=6, help="full run: frames re-processed before each chunk (seam check)")
    ap.add_argument("--min-free-gb", type=float, default=4.0, help="full run: wait before a chunk while free RAM is lower")
    a = ap.parse_args()
    ensure(VISION_PY)
    if not (a.out or a.masks_only or a.start or a.end):
        pr = load_json(job_paths(a.job)["work"] / "probe.json")
        disk_guard(job_paths(a.job)["work"], pr["duration_s"] * pr["width"] * pr["height"] / (1080 * 1920) * 0.004,
                   label="clean plate (chunks + concat)")
        hold_heavy("inpaint")
    import cv2
    import numpy as np
    import torch
    from torch.hub import download_url_to_file, get_dir

    job = job_paths(a.job)
    Wd = job["work"]
    probe = load_json(Wd / "probe.json")
    W, H = probe["width"], probe["height"]
    fr = Fraction(probe["fps"])
    fps = float(fr)
    nfr = probe["nb_frames"]
    inv = load_json(Wd / "inventory.json")
    tracks = load_json(Wd / "tracks.json")
    mask_for = build_masker(inv, tracks, W, H, fps, a.on)
    f0 = int(round(a.start * fps))
    f1 = int(round(a.end * fps)) if a.end else nfr - 1
    if a.masks_only:
        m, ids = mask_for(f0)
        p = Wd / f"mask_{f0}.png"
        cv2.imwrite(str(p), m * 255)
        print(p, ids)
        return

    mp = Path(get_dir()) / "checkpoints" / "big-lama.pt"
    if not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(LAMA_URL, str(mp))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = torch.jit.load(str(mp), map_location=dev).eval().to(dev)

    def lama(img: np.ndarray, msk: np.ndarray) -> np.ndarray:
        h, w = msk.shape
        H8, W8 = (h + 7) // 8 * 8, (w + 7) // 8 * 8
        im = np.pad(img, ((0, H8 - h), (0, W8 - w), (0, 0)), mode="symmetric")
        mk = np.pad(msk, ((0, H8 - h), (0, W8 - w)), mode="symmetric")
        ti = torch.from_numpy(im).permute(2, 0, 1)[None].float().div(255).to(dev)
        tm = torch.from_numpy((mk > 0).astype(np.float32))[None, None].to(dev)
        with torch.inference_mode():
            o = model(ti, tm)[0].permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()
        return o[:h, :w]

    stats_m = {"smooth": 0, "lama": 0}
    ker3 = np.ones((3, 3), np.uint8)
    ker13 = np.ones((13, 13), np.uint8)

    def process(img: np.ndarray, f: int):
        """Remove the text active at frame f from img (in place) -> (img, active ids)."""
        m, ids, flats = mask_for(f, split=True)
        if not ids:
            return img, ids
        for sub, cm in flats:
            # text on a solid box: repaint with the box's own fill. Smooth push-pull from the box's dark pixels only
            # (inside the box interior `clip`; text, arrows and borders are brighter and excluded), so the fill matches
            # the box tone and any gentle gradient. LaMa invents arrow fragments here.
            ys, xs = np.where(sub > 0)
            if not len(ys):
                continue
            X0, Y0 = max(0, xs.min() - 16), max(0, ys.min() - 16)
            X1, Y1 = min(W, xs.max() + 17), min(H, ys.max() + 17)
            crop = img[Y0:Y1, X0:X1]
            sb = sub[Y0:Y1, X0:X1]
            known = (sb == 0) & (crop.mean(2) < 45)
            if cm is not None:
                known &= cm[Y0:Y1, X0:X1] > 0
            if known.sum() >= 20 and rowfill(crop, sb, known):
                stats_m["flat"] = stats_m.get("flat", 0) + 1
            else:
                m |= sub
        if not m.any():
            return img, ids
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        boxes = [list(stats[i][:4]) for i in range(1, nlab)]
        # merge boxes closer than the margin so each LaMa call sees whole regions
        merged = True
        while merged:
            merged = False
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    x, y, w, h = boxes[i]; X, Y, Ww, Hh = boxes[j]
                    if x - a.margin < X + Ww and X - a.margin < x + w and y - a.margin < Y + Hh and Y - a.margin < y + h:
                        nx, ny = min(x, X), min(y, Y)
                        boxes[i] = [nx, ny, max(x + w, X + Ww) - nx, max(y + h, Y + Hh) - ny]
                        boxes.pop(j); merged = True
                        break
                if merged:
                    break
        soft = cv2.GaussianBlur(cv2.dilate(m, ker3).astype(np.float32), (5, 5), 0)
        soft = np.clip(np.maximum(soft, m.astype(np.float32)), 0, 1)
        for x, y, w, h in boxes:
            X0, Y0 = max(0, x - a.margin), max(0, y - a.margin)
            X1, Y1 = min(W, x + w + a.margin), min(H, y + h + a.margin)
            crop = img[Y0:Y1, X0:X1]
            mk = cv2.dilate(m[Y0:Y1, X0:X1], ker3)
            ring = cv2.dilate(mk, ker13) - mk
            rl = crop.mean(2)[ring > 0]
            flat = rl.size > 0 and float(rl.max()) < a.flat_max and float(rl.std()) < a.flat_std
            if flat:
                res = np.clip(pushpull(crop, mk), 0, 255)
                stats_m["smooth"] += 1
            else:
                res = lama(crop, mk)
                stats_m["lama"] += 1
            sm = soft[Y0:Y1, X0:X1, None]
            img[Y0:Y1, X0:X1] = (crop * (1 - sm) + res * sm).round().astype(np.uint8)
        return img, ids

    src = source_video(job)
    if a.start or a.end or a.out:
        single_stream(a, job, src, W, H, fr, fps, f0, f1, process, stats_m)
    else:
        chunked(a, job, src, W, H, fr, fps, nfr, process, stats_m, torch)


def _dec(src, W, H, fps, f_first, count):
    # seek half a frame early + fps_mode passthrough: frame f_first is the first frame out, bit-identical to a
    # continuous decode (without passthrough, cfr output duplicates the first frame -> whole chunk one frame late)
    return subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, (f_first - 0.5) / fps):.6f}", "-i", str(src),
                             "-frames:v", str(count), "-fps_mode", "passthrough",
                             "-vf", "scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
                             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)


def _enc(out, W, H, fr):
    return subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                             "-framerate", f"{fr.numerator}/{fr.denominator}", "-i", "-",
                             "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                             "-c:v", "libx264", "-preset", "medium", "-crf", "12", "-colorspace", "bt709",
                             "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(out)],
                            stdin=subprocess.PIPE)


def _count_frames(path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return int(r.stdout.strip().split(",")[0])
    except ValueError:
        return -1


def free_ram_gb() -> float:
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullAvailPhys / 2 ** 30
    return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30


def single_stream(a, job, src, W, H, fr, fps, f0, f1, process, stats_m):
    """Test mode (--start/--end/--out): one decode -> one encode, as before."""
    import numpy as np
    Wd = job["work"]
    out = Path(a.out) if a.out else Wd / "clean.mp4"
    dec = _dec(src, W, H, fps, f0, f1 - f0 + 1)
    enc = _enc(out, W, H, fr)
    n = W * H * 3
    log = {}
    t_start = time.time()
    f = f0
    while f <= f1:
        b = dec.stdout.read(n)
        if len(b) < n:
            break
        img, ids = process(np.frombuffer(b, np.uint8).reshape(H, W, 3).copy(), f)
        if ids:
            log[f] = ids
        enc.stdin.write(img.tobytes())
        f += 1
        if (f - f0) % 300 == 0:
            el = time.time() - t_start
            print(f"{f - f0}/{f1 - f0 + 1} frames, {el:.0f}s, {(f - f0) / el:.1f} fps", flush=True)
    enc.stdin.close()
    enc.wait()
    dec.wait()
    log["_methods"] = stats_m
    save_json(Wd / ("clean_masks.json" if not a.out else Path(a.out).with_suffix(".masks.json").name), log)
    print(f"wrote {out} ({f - f0} frames, {time.time() - t_start:.0f}s) regions: {stats_m}")


def chunked(a, job, src, W, H, fr, fps, nfr, process, stats_m, torch):
    """Full run, memory-safe: --chunk frames at a time into work/clean_chunks/, resumable, RAM-gated.

    Only one chunk's frames pass through memory at a time (decoder pipe -> process -> encoder pipe), plus the
    last --overlap processed frames kept for the seam check. Each chunk also re-processes the --overlap frames
    before its start: their source bytes (decode alignment) and results (seam) are compared with the previous
    chunk's tail; they are not written twice. Finished chunks are concatenated (stream copy) into work/clean.mp4.
    """
    import gc
    import hashlib
    import numpy as np
    Wd = job["work"]
    cd = Wd / "clean_chunks"
    cd.mkdir(exist_ok=True)
    n = W * H * 3
    nch = (nfr + a.chunk - 1) // a.chunk
    prev_tail = None   # {f: (sha1 of source bytes, processed frame)} of the previous chunk, if processed this run
    t_all = time.time()
    for c in range(nch):
        c0, c1 = c * a.chunk, min(nfr, (c + 1) * a.chunk) - 1
        final, meta = cd / f"chunk_{c:04d}.mp4", cd / f"chunk_{c:04d}.json"
        if final.exists() and meta.exists() and load_json(meta).get("frames") == c1 - c0 + 1:
            print(f"chunk {c + 1}/{nch} frames {c0}-{c1}: done earlier, skipped", flush=True)
            prev_tail = None
            continue
        waited = 0
        while True:
            g = free_ram_gb()
            if g >= a.min_free_gb:
                break
            if waited % 60 == 0:
                print(f"chunk {c + 1}/{nch}: free RAM {g:.1f} GB < {a.min_free_gb} GB, waiting", flush=True)
            time.sleep(10)
            waited += 10
        s0 = max(0, c0 - a.overlap)
        tmp = cd / f"chunk_{c:04d}.tmp.mp4"
        dec = _dec(src, W, H, fps, s0, c1 - s0 + 1)
        enc = _enc(tmp, W, H, fr)
        log, tail = {}, {}
        seam = {"checked": 0, "src_mismatch": 0, "max_diff": 0}
        t0 = time.time()
        written = 0
        for f in range(s0, c1 + 1):
            b = dec.stdout.read(n)
            if len(b) < n:
                break
            h = hashlib.sha1(b).hexdigest()
            img, ids = process(np.frombuffer(b, np.uint8).reshape(H, W, 3).copy(), f)
            if f < c0:  # overlap frame: compare with the previous chunk, don't write
                if prev_tail and f in prev_tail:
                    ph, pimg = prev_tail[f]
                    seam["checked"] += 1
                    seam["src_mismatch"] += int(ph != h)
                    seam["max_diff"] = max(seam["max_diff"], int(np.abs(pimg.astype(np.int16) - img).max()))
                continue
            if ids:
                log[f] = ids
            enc.stdin.write(img.tobytes())
            written += 1
            if f > c1 - a.overlap:
                tail[f] = (h, img.copy())
        enc.stdin.close()
        enc.wait()
        dec.stdout.close()
        dec.wait()
        got = _count_frames(tmp)
        if written != c1 - c0 + 1 or got != written:
            raise SystemExit(f"chunk {c}: wrote {written}, file has {got}, expected {c1 - c0 + 1}")
        os.replace(tmp, final)
        el = time.time() - t0
        save_json(meta, {"chunk": c, "f0": c0, "f1": c1, "frames": written, "overlap": a.overlap, "seam": seam,
                         "masks": log, "seconds": round(el, 1)})
        prev_tail = tail
        del log
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"chunk {c + 1}/{nch} frames {c0}-{c1}: {written / el:.1f} fps, seam {seam}, "
              f"free RAM {free_ram_gb():.1f} GB", flush=True)
    # concatenate (stream copy) and verify
    lst = cd / "list.txt"
    lst.write_text("".join(f"file '{(cd / f'chunk_{c:04d}.mp4').as_posix()}'\n" for c in range(nch)), encoding="utf-8")
    out = Wd / "clean.mp4"
    tmp = Wd / "clean.tmp.mp4"
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart",
         tmp], check=True)
    got = _count_frames(tmp)
    if got != nfr:
        raise SystemExit(f"concat has {got} frames, expected {nfr}")
    os.replace(tmp, out)
    logs, seams = {}, []
    for c in range(nch):
        m = load_json(cd / f"chunk_{c:04d}.json")
        logs.update(m["masks"])
        seams.append(m["seam"])
    logs["_methods"] = stats_m
    save_json(Wd / "clean_masks.json", logs)
    bad = [i for i, sm in enumerate(seams) if sm["src_mismatch"] or sm["max_diff"] > 2]
    print(f"wrote {out} ({got} frames, {nch} chunks, {time.time() - t_all:.0f}s this run); "
          f"seam problems in chunks: {bad}")


if __name__ == "__main__":
    main()
