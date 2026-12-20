#!/usr/bin/env python3
"""
Dataset designed to EVALUATE FAST (controlled experiment, not just "more fancy codes").

Every code is assigned ONE condition; each condition attacks specific FAST components:

  C0_control   : square eyes, normal alignment/timing, no frame      -> FAST should change nothing
  F_finder     : whole-shape eyes (circle/rounded ring, odd cores)   -> damages Finder cells
  A_align      : alignment patterns restyled (rings / centre-only)   -> damages Alignment cells
  S_separator  : decorative frame drawn around each eye              -> damages Separator cells
  T_timing     : timing line drawn as small faint dots (part/all)    -> damages Timing cells
  ALL          : F + A + S + T together

Every code is also saved as clean + degraded variants (d1,d2,d3), so the effect of FAST can be measured
per condition x degradation. Conditions are assigned stratified by class and URL length, so every condition has
the same class balance and the same length/version distribution (no condition can leak the label).

NO decode filter is applied (an OpenCV-decodes filter would remove exactly the codes FAST is meant for);
`decodes_ok` is stored as a column instead. Ground-truth grid + logo mask are saved for every code.
URLs are only encoded into images; nothing is ever visited.

Inputs (either):
  --csv PhiUSIIL_Phishing_URL_Dataset.csv                (columns URL,label ; label 1 = legitimate)
  --legit legit_urls.csv --phish phishing_urls.csv       (column: url)
"""
import argparse, json, math, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import urlparse
import cv2
import numpy as np
import pandas as pd
import segno
from PIL import Image, ImageDraw
import qr_tables as T
import generate_dataset as G

CONDITIONS = ["C0_control", "F_finder", "A_align", "S_separator", "T_timing", "ALL"]
DAMAGE = {"C0_control": "", "F_finder": "F", "A_align": "A", "S_separator": "S", "T_timing": "T", "ALL": "FAST"}


# ----------------------------------------------------------------------------- URLs
def load_two_csv(legit, phish, min_len, max_len):
    parts = []
    for path, lab in ((legit, 0), (phish, 1)):
        df = pd.read_csv(path)
        col = "url" if "url" in df.columns else "URL"
        df = pd.DataFrame({"url": df[col].astype(str).str.strip()})
        df["label"] = lab
        parts.append(df)
    df = pd.concat(parts).drop_duplicates("url")
    df = df[df.url.str.len().between(min_len, max_len) & df.url.map(str.isascii)]
    df["host"] = df.url.map(lambda u: (urlparse(u).hostname or "").lower())
    return df


def assign_conditions(df, seed):
    """Stratified: within each class, sort by URL length and cycle conditions -> equal length distribution."""
    rng = np.random.default_rng(seed)
    out = []
    for lab, g in df.groupby("label"):
        g = g.assign(_len=g.url.str.len()).sort_values("_len", kind="stable")
        k = (len(g) // len(CONDITIONS)) * len(CONDITIONS)
        g = g.iloc[:k].copy()
        off = int(rng.integers(len(CONDITIONS)))
        g["condition"] = [CONDITIONS[(i + off) % len(CONDITIONS)] for i in range(k)]
        out.append(g.drop(columns="_len"))
    return pd.concat(out).sample(frac=1, random_state=seed).reset_index(drop=True)


# ----------------------------------------------------------------------------- styling
def blend(c, bg, t):
    return tuple(int(c[i] * (1 - t) + bg[i] * t) for i in range(3))


def style_for(rng, n, cond):
    st = G.sample_style(rng, n)
    dm = DAMAGE[cond]
    st["dmg"] = dm
    if "F" in dm:
        st["eye_outer"] = G.pick(rng, ["circle", "rounded"])
        st["eye_inner"] = G.pick(rng, ["circle", "rounded", "diamond"])
    else:
        st["eye_outer"], st["eye_inner"] = "square", "square"
    st["ap_style"] = G.pick(rng, ["circle", "rounded", "centre_only"]) if "A" in dm else ""
    st["frame"] = "S" in dm
    if "T" in dm:
        frac = float(rng.uniform(0.5, 1.0))
        st["t_seg"] = (8, 8 + max(1, int(math.ceil(frac * (n - 16)))) - 1)
        st["t_scale"], st["t_fade"] = 0.4, 0.55
    else:
        st["t_seg"] = None
    return st


def render_v2(matrix, st, version):
    dark = np.array(matrix, dtype=bool)
    n = dark.shape[0]
    Q, SS, B = 4, 3, st["box"]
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
    ap_all = np.zeros_like(dark)                  # every alignment cell (component A owns the AP/timing overlap)
    for cr, cc in T.alignment_centers(version):
        ap_all[cr - 2:cr + 3, cc - 2:cc + 3] = True
    ap_cells = ap_all if st["ap_style"] else np.zeros_like(dark)
    tim = np.zeros_like(dark)
    if st["t_seg"]:
        lo, hi = st["t_seg"]
        tim[6, lo:hi + 1] = True
        tim[lo:hi + 1, 6] = True
        tim &= ~ap_all                            # T damage never touches alignment cells
    body = dark & ~eye & ~covered & ~ap_cells & ~tim

    pad = b * (1 - st["scale"]) / 2
    kind = st["module"]
    if kind in ("vbar", "hbar"):
        arr = body if kind == "vbar" else body.T
        for i in range(n):
            j = 0
            while j < n:
                if not arr[j, i]:
                    j += 1
                    continue
                s = j
                while j < n and arr[j, i]:
                    j += 1
                e = j
                mid = (s + e) // 2
                r, c = (mid, i) if kind == "vbar" else (i, mid)
                col = G.color_at(st, r, c, n)
                if kind == "vbar":
                    box = [(i + Q) * b + pad, (s + Q) * b, (i + Q + 1) * b - pad, (e + Q) * b]
                else:
                    box = [(s + Q) * b, (i + Q) * b + pad, (e + Q) * b, (i + Q + 1) * b - pad]
                d.rounded_rectangle(box, radius=b * st["scale"] / 2, fill=col)
    else:
        for r, c in zip(*np.nonzero(body)):
            x, y = (c + Q) * b, (r + Q) * b
            G._shape(d, kind, [x + pad, y + pad, x + b - pad, y + b - pad], G.color_at(st, r, c, n))

    # T damage: small, faint timing dots
    tp = b * (1 - st.get("t_scale", 1)) / 2
    for r, c in zip(*np.nonzero(tim & dark & ~covered & ~ap_cells & ~eye)):
        x, y = (c + Q) * b, (r + Q) * b
        d.ellipse([x + tp, y + tp, x + b - tp, y + b - tp], fill=blend(G.color_at(st, r, c, n), st["bg"], st["t_fade"]))

    # A damage: restyled alignment patterns
    if st["ap_style"]:
        for cr, cc in T.alignment_centers(version):
            x, y = (cc - 2 + Q) * b, (cr - 2 + Q) * b
            col = G.color_at(st, cr, cc, n)
            if st["ap_style"] != "centre_only":
                G._shape(d, st["ap_style"], [x, y, x + 5 * b, y + 5 * b], col)
                G._shape(d, st["ap_style"], [x + b, y + b, x + 4 * b, y + 4 * b], st["bg"])
            G._shape(d, "circle", [x + 2.15 * b, y + 2.15 * b, x + 2.85 * b, y + 2.85 * b], col)

    # eyes (+ S damage: decorative frame running through the separator)
    for r0, c0 in corners:
        x, y = (c0 + Q) * b, (r0 + Q) * b
        G._shape(d, st["eye_outer"], [x, y, x + 7 * b, y + 7 * b], st["eye_color"])
        G._shape(d, st["eye_outer"], [x + b, y + b, x + 6 * b, y + 6 * b], st["bg"])
        G._shape(d, st["eye_inner"], [x + 2 * b, y + 2 * b, x + 5 * b, y + 5 * b], st["eye_inner_color"])
        if st["frame"]:
            m = 0.75 * b
            d.rounded_rectangle([x - m, y - m, x + 7 * b + m, y + 7 * b + m], radius=0.9 * b,
                                outline=st["eye_color"], width=max(2, int(0.5 * b)))

    if st["logo"]:
        k = st["logo_k"]
        o = (n - k) // 2
        x0, y0 = (o + Q) * b, (o + Q) * b
        x1, y1 = x0 + k * b, y0 + k * b
        d.rounded_rectangle([x0, y0, x1, y1], radius=b, fill=st["bg"])
        m = 0.12 * k * b
        d.ellipse([x0 + m, y0 + m, x1 - m, y1 - m], fill=st["logo_color"])
    img = img.resize(((n + 2 * Q) * B,) * 2, Image.LANCZOS)
    return img, covered


# ----------------------------------------------------------------------------- worker
def process(t):
    rng = np.random.default_rng([t["seed"], t["idx"]])
    uid, out = f"q{t['idx']:06d}", Path(t["out"])
    try:
        n0 = len(segno.make(t["url"], error="h", micro=False, boost_error=False).matrix)
        st = style_for(rng, n0, t["condition"])
        qr = segno.make(t["url"], error=st["ec"], micro=False, boost_error=False)
        if len(qr.matrix) != n0:
            st = style_for(rng, len(qr.matrix), t["condition"])
            qr = segno.make(t["url"], error=st["ec"], micro=False, boost_error=False)
    except Exception:
        return []
    assert str(qr.error).lower() == st["ec"]
    matrix, n, v = qr.matrix, len(qr.matrix), qr.version
    img, covered = render_v2(matrix, st, v)
    p = out / "images/clean" / f"{uid}.png"
    img.save(p)
    np.savez_compressed(out / "grids" / f"{uid}.npz", grid=np.array(matrix, np.uint8), logo_mask=covered.astype(np.uint8))
    base = dict(id=uid, url=t["url"], host=t["host"], label=t["label"], url_len=len(t["url"]), version=v, n_modules=n,
                ec=st["ec"], mask=qr.mask, condition=t["condition"], damage=DAMAGE[t["condition"]],
                dmg_F=int("F" in st["dmg"]), dmg_A=int("A" in st["dmg"]), dmg_S=int("S" in st["dmg"]),
                dmg_T=int("T" in st["dmg"]), module_style=st["module"], eye_outer=st["eye_outer"],
                eye_inner=st["eye_inner"], ap_style=st["ap_style"], color_mode=st["color_mode"],
                logo=int(st["logo"]), box_px=st["box"], split=G.split_of(t["host"]))
    rows = []
    dec = G.try_decode(cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR))
    rows.append({**base, "variant": "clean", "path": str(p.relative_to(out)), "decodes_ok": int(dec == t["url"])})
    for lv in t["degrade"]:
        buf, prm = G.degrade(img, lv, rng)
        q = out / "images/degraded" / f"{uid}_d{lv}.jpg"
        q.write_bytes(buf)
        dec = G.try_decode(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR))
        rows.append({**base, "variant": f"d{lv}", "path": str(q.relative_to(out)), "deg_params": json.dumps(prm),
                     "decodes_ok": int(dec == t["url"])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--legit")
    ap.add_argument("--phish")
    ap.add_argument("--out", default="fast_eval_ds")
    ap.add_argument("--n-per-class", type=int, default=3000)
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
    if a.csv:
        df = G.load_urls(a.csv, a.min_url_len, a.max_url_len)
    else:
        df = load_two_csv(a.legit, a.phish, a.min_url_len, a.max_url_len)
    df = G.sample_balanced(df, a.n_per_class, a.max_per_host, a.len_bin, a.seed)
    df = assign_conditions(df, a.seed)
    print(f"[info] {len(df)} URLs; per condition: {df.condition.value_counts().to_dict()}")
    tasks = [dict(idx=i, url=r.url, host=r.host, label=int(r.label), condition=r.condition, out=str(out),
                  seed=a.seed, degrade=a.degrade) for i, r in enumerate(df.itertuples())]
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(process, tasks, chunksize=16):
            rows.extend(res)
    meta = pd.DataFrame(rows)
    meta.to_csv(out / "metadata.csv", index=False)
    c = meta[meta.variant == "clean"]
    print("\n=== sanity (clean rows) ===")
    print("class x condition counts:\n", pd.crosstab(c.condition, c.label).to_string())
    print("\nmean url_len / version by condition:\n", c.groupby("condition")[["url_len", "version"]].mean().round(2).to_string())
    print("\nstandard decoder (OpenCV) success by condition [not used as a filter]:\n",
          meta.groupby(["condition", "variant"]).decodes_ok.mean().unstack().round(2).to_string())


if __name__ == "__main__":
    main()
