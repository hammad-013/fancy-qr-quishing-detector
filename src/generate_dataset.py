#!/usr/bin/env python3
"""
Synthetic fancy-QR dataset generator for quishing research (defensive use).

Input : PhiUSIIL Phishing URL dataset CSV (UCI id 967). Columns used: URL, label
        NOTE: in PhiUSIIL label 1 = legitimate, 0 = phishing. We flip it:
        our `label` column is 1 = phishing, 0 = legitimate.
Output: <out>/
          images/clean/<id>.png         fancy QR, no degradation
          images/degraded/<id>_dN.jpg   camera-like degradations (N = 1..3)
          grids/<id>.npz                ground-truth module matrix + logo-covered mask
          metadata.csv                  one row per image (clean + degraded variants)
          preview.png                   contact sheet for eyeballing styles

The URLs are only ENCODED into images. Nothing is ever visited/fetched.

Design choices that matter for the research validity:
  * Class balancing is done per URL-length bin, so QR version/size cannot act
    as a shortcut (phishing URLs are much longer than legit ones in PhiUSIIL).
  * Style parameters (module shape, colours, logo, EC level) are drawn
    independently of the label, so style cannot leak the label either.
  * train/val/test split is by hostname hash (no host appears in 2 splits).
  * Ground-truth binary grid is saved -> lets you measure reconstruction
    success rate of your own grid-recovery code directly.

Usage:
  pip install segno opencv-python-headless pandas numpy pillow
  python generate_dataset.py --csv PhiUSIIL_Phishing_URL_Dataset.csv \
      --out fancy_qr_ds --n-per-class 2500 --degrade 1 2 3 --workers 8
"""
import argparse
import colorsys
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
import pandas as pd
import segno
from PIL import Image, ImageDraw, ImageFont

# ----------------------------------------------------------------------------
# 1. URL sampling
# ----------------------------------------------------------------------------

def load_urls(csv_path, min_len, max_len):
    df = pd.read_csv(csv_path, usecols=["URL", "label"]).dropna()
    df["url"] = df["URL"].astype(str).str.strip()
    df = df.drop_duplicates("url")
    df["orig_label"] = df["label"].astype(int)
    df["label"] = (df["orig_label"] == 0).astype(int)  # 1 = phishing
    df = df[df.url.str.len().between(min_len, max_len)]
    df["host"] = df.url.map(lambda u: (urlparse(u).hostname or "").lower())
    return df[["url", "host", "label", "orig_label"]]


def sample_balanced(df, n_per_class, max_per_host, bin_width, seed):
    """Equal class counts inside every URL-length bin (removes length shortcut)."""
    df = df.sample(frac=1, random_state=seed)
    df = df.groupby("host").head(max_per_host).copy()
    df["bin"] = df.url.str.len() // bin_width
    counts = df.groupby(["bin", "label"]).size().unstack(fill_value=0)
    m = counts.min(axis=1)
    total = int(m.sum())
    if total < n_per_class:
        print(f"[warn] only {total} matched pairs available (< {n_per_class}); using all.")
    scale = min(1.0, n_per_class / max(total, 1))
    if total == 0:
        raise SystemExit("No length bin contains both classes; raise --max-url-len or --len-bin.")
    parts = []
    for b, k in m.items():
        k = int(math.floor(k * scale))
        if k == 0:
            continue
        for y in (0, 1):
            parts.append(df[(df.bin == b) & (df.label == y)].sample(k, random_state=seed))
    out = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out.drop(columns="bin")

# ----------------------------------------------------------------------------
# 2. Fancy style sampling + rendering
# ----------------------------------------------------------------------------

MODULES = ["square", "dot", "rounded", "diamond", "vbar", "hbar"]
EYE_OUTER = ["square", "rounded", "circle"]
EYE_INNER = ["square", "rounded", "circle", "diamond"]
COLOR_MODES = ["solid", "grad_h", "grad_v", "grad_d", "radial"]


def pick(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def _hsv(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def rand_dark(rng):   # dark enough to keep strong contrast with the light bg
    return _hsv(rng.random(), rng.uniform(0.5, 1.0), rng.uniform(0.15, 0.45))


def rand_light(rng):
    return _hsv(rng.random(), rng.uniform(0.0, 0.12), rng.uniform(0.94, 1.0))


def rand_bright(rng):
    return _hsv(rng.random(), rng.uniform(0.6, 1.0), rng.uniform(0.7, 1.0))


def sample_style(rng, n_modules):
    st = dict(
        module=pick(rng, MODULES),
        scale=round(float(rng.uniform(0.78, 1.0)), 2),
        eye_outer=pick(rng, EYE_OUTER),
        eye_inner=pick(rng, EYE_INNER),
        color_mode=pick(rng, COLOR_MODES),
        fg1=rand_dark(rng), fg2=rand_dark(rng),
        eye_color=rand_dark(rng), eye_inner_color=rand_dark(rng),
        bg=rand_light(rng),
        box=int(rng.integers(10, 17)),
    )
    st["logo"] = bool(n_modules >= 29 and rng.random() < 0.5)
    st["logo_k"] = 0
    if st["logo"]:
        frac = rng.uniform(0.15, 0.28)          # covers <= ~8% of area (EC-H safe)
        k = max(3, int(n_modules * frac))
        st["logo_k"] = k if k % 2 == 1 else k + 1
    st["ec"] = "h" if st["logo"] else pick(rng, ["m", "q", "h"])
    st["logo_color"] = rand_bright(rng)
    st["logo_char"] = chr(int(rng.integers(65, 91)))
    return st


def color_at(st, r, c, n):
    mode = st["color_mode"]
    if mode == "solid":
        t = 0.0
    elif mode == "grad_h":
        t = c / (n - 1)
    elif mode == "grad_v":
        t = r / (n - 1)
    elif mode == "grad_d":
        t = (r + c) / (2 * (n - 1))
    else:
        t = min(1.0, math.hypot(r - (n - 1) / 2, c - (n - 1) / 2) / (n * 0.6))
    a, b = st["fg1"], st["fg2"]
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _shape(d, kind, box, fill):
    x0, y0, x1, y1 = box
    if kind == "square":
        d.rectangle(box, fill=fill)
    elif kind == "rounded":
        d.rounded_rectangle(box, radius=(x1 - x0) * 0.3, fill=fill)
    elif kind in ("circle", "dot"):
        d.ellipse(box, fill=fill)
    elif kind == "diamond":
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        d.polygon([(cx, y0), (x1, cy), (cx, y1), (x0, cy)], fill=fill)


def render(matrix, st):
    """Return (PIL image, bool mask of logo-covered modules)."""
    dark = np.array(matrix, dtype=bool)
    n = dark.shape[0]
    Q, SS = 4, 3
    B = st["box"]
    b = B * SS
    W = (n + 2 * Q) * b
    img = Image.new("RGB", (W, W), st["bg"])
    d = ImageDraw.Draw(img)

    eye = np.zeros_like(dark)
    corners = [(0, 0), (0, n - 7), (n - 7, 0)]
    for r0, c0 in corners:
        eye[r0:r0 + 7, c0:c0 + 7] = True
    covered = np.zeros_like(dark)
    if st["logo"]:
        k = st["logo_k"]
        o = (n - k) // 2
        covered[o:o + k, o:o + k] = True
    body = dark & ~eye & ~covered

    pad = b * (1 - st["scale"]) / 2
    kind = st["module"]
    if kind in ("vbar", "hbar"):
        arr = body if kind == "vbar" else body.T
        for i in range(n):                      # i = column (vbar) / row (hbar)
            j = 0
            while j < n:
                if not arr[j, i]:
                    j += 1
                    continue
                s = j
                while j < n and arr[j, i]:
                    j += 1
                e = j                           # run [s, e)
                mid = (s + e) // 2
                r, c = (mid, i) if kind == "vbar" else (i, mid)
                col = color_at(st, r, c, n)
                if kind == "vbar":
                    box = [(i + Q) * b + pad, (s + Q) * b, (i + Q + 1) * b - pad, (e + Q) * b]
                else:
                    box = [(s + Q) * b, (i + Q) * b + pad, (e + Q) * b, (i + Q + 1) * b - pad]
                d.rounded_rectangle(box, radius=b * st["scale"] / 2, fill=col)
    else:
        for r, c in zip(*np.nonzero(body)):
            x, y = (c + Q) * b, (r + Q) * b
            _shape(d, kind, [x + pad, y + pad, x + b - pad, y + b - pad], color_at(st, r, c, n))

    for r0, c0 in corners:                      # finder patterns (custom "eyes")
        x, y = (c0 + Q) * b, (r0 + Q) * b
        _shape(d, st["eye_outer"], [x, y, x + 7 * b, y + 7 * b], st["eye_color"])
        _shape(d, st["eye_outer"], [x + b, y + b, x + 6 * b, y + 6 * b], st["bg"])
        _shape(d, st["eye_inner"], [x + 2 * b, y + 2 * b, x + 5 * b, y + 5 * b], st["eye_inner_color"])

    if st["logo"]:
        k = st["logo_k"]
        o = (n - k) // 2
        x0, y0 = (o + Q) * b, (o + Q) * b
        x1, y1 = x0 + k * b, y0 + k * b
        d.rounded_rectangle([x0, y0, x1, y1], radius=b, fill=st["bg"])
        m = 0.12 * k * b
        d.ellipse([x0 + m, y0 + m, x1 - m, y1 - m], fill=st["logo_color"])
        try:
            font = ImageFont.load_default(size=int(k * b * 0.45))
            d.text(((x0 + x1) / 2, (y0 + y1) / 2), st["logo_char"], fill="white", font=font, anchor="mm")
        except Exception:
            pass

    img = img.resize(((n + 2 * Q) * B,) * 2, Image.LANCZOS)
    return img, covered

# ----------------------------------------------------------------------------
# 3. Degradations (blur, noise, perspective, lighting, JPEG) + decode check
# ----------------------------------------------------------------------------

LEVELS = {
    1: dict(blur=0.8, noise=4,  rot=3,  persp=0.02, illum=0.15, jpeg=85, scale=0.80),
    2: dict(blur=1.5, noise=10, rot=8,  persp=0.05, illum=0.30, jpeg=60, scale=0.60),
    3: dict(blur=2.5, noise=18, rot=15, persp=0.09, illum=0.50, jpeg=35, scale=0.45),
}


def degrade(rgb, level, rng):
    p = LEVELS[level]
    img = np.array(rgb)
    h, w = img.shape[:2]
    pad = int(0.12 * max(h, w))
    surf = int(rng.integers(90, 200))
    prm = dict(surface=surf)
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(surf,) * 3)
    h, w = img.shape[:2]
    ang = rng.uniform(-p["rot"], p["rot"])
    prm["rot_deg"] = round(float(ang), 2)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jit = rng.uniform(-p["persp"], p["persp"], (4, 2)).astype(np.float32)
    prm["persp_jitter"] = np.round(jit, 3).tolist()
    dst = src + jit * np.float32([w, h])
    img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (w, h),
                              borderMode=cv2.BORDER_REPLICATE)
    th = rng.uniform(0, 2 * math.pi)            # uneven lighting
    prm["light_angle"] = round(float(th), 2)
    yy, xx = np.mgrid[0:h, 0:w]
    ramp = ((xx / w - .5) * math.cos(th) + (yy / h - .5) * math.sin(th)) + .5
    field = 1 - p["illum"] * ramp
    img = np.clip(img.astype(np.float32) * field[..., None] * rng.uniform(0.85, 1.1), 0, 255)
    nw, nh = int(w * p["scale"]), int(h * p["scale"])
    img = cv2.resize(img.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), p["blur"])
    img = np.clip(img.astype(np.float32) + rng.normal(0, p["noise"], img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]])
    prm.update(level_params=p)
    return buf.tobytes(), prm


def try_decode(bgr):
    det = getattr(cv2, "QRCodeDetectorAruco", cv2.QRCodeDetector)()
    try:
        val, _, _ = det.detectAndDecode(bgr)
    except cv2.error:
        val = ""
    return val

# ----------------------------------------------------------------------------
# 4. Worker
# ----------------------------------------------------------------------------

def split_of(host):
    h = int(hashlib.md5(host.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else "val" if h < 85 else "test"


def process(t):
    rng = np.random.default_rng([t["seed"], t["idx"]])
    uid = f"q{t['idx']:06d}"
    out = Path(t["out"])
    try:
        probe = segno.make(t["url"], error="h", micro=False, boost_error=False)
    except Exception:
        return []
    n0 = len(probe.matrix)
    st = sample_style(rng, n0)
    try:
        qr = segno.make(t["url"], error=st["ec"], micro=False, boost_error=False)
    except Exception:
        return []
    matrix = qr.matrix
    n = len(matrix)
    if n != n0:                                  # EC level changed the version; redo style
        st = sample_style(rng, n)
        qr = segno.make(t["url"], error=st["ec"], micro=False, boost_error=False)
        matrix, n = qr.matrix, len(qr.matrix)
    assert str(qr.error).lower() == st["ec"], "encoder changed the EC level"
    img, covered = render(matrix, st)

    clean_path = out / "images/clean" / f"{uid}.png"
    img.save(clean_path)
    np.savez_compressed(out / "grids" / f"{uid}.npz",
                        grid=np.array(matrix, dtype=np.uint8), logo_mask=covered.astype(np.uint8))

    base = dict(
        id=uid, url=t["url"], host=t["host"], label=t["label"], url_len=len(t["url"]),
        version=qr.version, n_modules=n, mask=qr.mask, ec=st["ec"], module_style=st["module"],
        module_scale=st["scale"], eye_outer=st["eye_outer"], eye_inner=st["eye_inner"],
        color_mode=st["color_mode"], logo=int(st["logo"]),
        logo_cover=round(float(covered.mean()), 4), box_px=st["box"], split=split_of(t["host"]),
    )
    rows = []
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    dec = try_decode(bgr)
    rows.append({**base, "variant": "clean", "path": str(clean_path.relative_to(out)),
                 "decoded_ok": int(dec == t["url"])})
    for lv in t["degrade"]:
        buf, prm = degrade(img, lv, rng)
        p = out / "images/degraded" / f"{uid}_d{lv}.jpg"
        p.write_bytes(buf)
        dec = try_decode(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR))
        rows.append({**base, "variant": f"d{lv}", "path": str(p.relative_to(out)), "deg_params": json.dumps(prm),
                     "decoded_ok": int(dec == t["url"])})
    return rows

# ----------------------------------------------------------------------------
# 5. Main
# ----------------------------------------------------------------------------

def make_preview(out, meta, k=24):
    clean = meta[meta.variant == "clean"].head(k)
    cols, th = 6, 200
    rows = math.ceil(len(clean) / cols)
    sheet = Image.new("RGB", (cols * th, rows * th), "white")
    for i, p in enumerate(clean.path):
        im = Image.open(out / p).convert("RGB").resize((th, th), Image.LANCZOS)
        sheet.paste(im, ((i % cols) * th, (i // cols) * th))
    sheet.save(out / "preview.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="fancy_qr_ds")
    ap.add_argument("--n-per-class", type=int, default=2500)
    ap.add_argument("--min-url-len", type=int, default=15)
    ap.add_argument("--max-url-len", type=int, default=120)
    ap.add_argument("--max-per-host", type=int, default=3)
    ap.add_argument("--len-bin", type=int, default=10)
    ap.add_argument("--degrade", type=int, nargs="*", default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out)
    for sub in ("images/clean", "images/degraded", "grids"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    df = load_urls(a.csv, a.min_url_len, a.max_url_len)
    print(f"[info] {len(df)} candidate URLs after length filter")
    df = sample_balanced(df, a.n_per_class, a.max_per_host, a.len_bin, a.seed)
    print(f"[info] sampled {len(df)} URLs ({df.label.value_counts().to_dict()})")

    tasks = [dict(idx=i, url=r.url, host=r.host, label=int(r.label), out=str(out),
                  seed=a.seed, degrade=a.degrade) for i, r in enumerate(df.itertuples())]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, res in enumerate(ex.map(process, tasks, chunksize=16), 1):
            rows.extend(res)
            if i % 500 == 0:
                print(f"  {i}/{len(tasks)}")
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    make_preview(out, meta)

    clean = meta[meta.variant == "clean"]
    print("\n=== summary ===")
    print("images:", len(meta), "| unique QR:", len(clean))
    print("class balance:", clean.label.value_counts().to_dict())
    print("mean version by class:\n", clean.groupby("label").version.mean().round(2).to_string())
    print("mean url_len by class:\n", clean.groupby("label").url_len.mean().round(1).to_string())
    print("split sizes:", clean.split.value_counts().to_dict())
    print("standard-decoder success by variant:\n", meta.groupby("variant").decoded_ok.mean().round(3).to_string())


if __name__ == "__main__":
    main()
