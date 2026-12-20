#!/usr/bin/env python3
"""
Structural reconstruction of (fancy) QR codes + FAST recovery.

Pipeline (reconstruct):
  1. colour-aware ink map   : darkness relative to the LOCAL paper level (handles gradients / tints / uneven light)
  2. finder detection       : shape-agnostic (nested ring -> hole -> core), so circle/rounded eyes work
  3. orientation + size     : TL = right-angle corner; module size from eye width; N from eye spacing
  4. version                : candidates around N, chosen by format-info (+version-info) validity
  5. geometry               : affine from 3 eyes, perspective refinement with the bottom-right alignment pattern
  6. timing fit             : sub-module sampling offset maximising timing/alignment contrast
  7. cell classification    : centre-window sampling; threshold calibrated on KNOWN timing/alignment cells
  8. logo detection         : large centred block with a clear ring -> cells marked UNKNOWN (value 2)
  9. FAST (F,A,S,T)         : overwrite finder/alignment/separator/timing (+dark module, format/version info)

Grid convention: uint8 N x N, 1 = dark, 0 = light, 2 = unknown (hidden by logo).
"""
import itertools
import time
from dataclasses import dataclass
import cv2
import numpy as np
import qr_tables as T

M_PX = 12          # pixels per module in the rectified image
INK_THRS = (0.30, 0.20, 0.42)   # ink thresholds tried (in order) for finder detection only


@dataclass
class Recon:
    ok: bool = False                 # a grid was produced
    fail_reason: str = ""
    version: int = 0
    grid: np.ndarray = None          # selected (fast or raw, see use_fast)
    grid_raw: np.ndarray = None
    grid_fast: np.ndarray = None
    confidence: np.ndarray = None
    logo_mask: np.ndarray = None
    fmt_ok: bool = False             # format info valid on the RAW grid (before any repair)
    fmt_dist: int = 99
    ec_bits: int = -1
    mask_id: int = -1
    refined: bool = False            # alignment-based perspective refinement used
    polarity: str = "dark_on_light"
    seconds: float = 0.0


# ------------------------------------------------------------------ 1. ink map
def _ink_map(bgr, invert=False):
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    if invert:
        g = 255.0 - g
    k = max(15, int(0.15 * min(g.shape[:2]))) | 1
    bg = cv2.dilate(g, np.ones((k, k), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
    return np.clip((bg - g) / np.maximum(bg, 20.0), 0, 1).astype(np.float32)


# ------------------------------------------------------------------ 2. finder detection
def _centroid(c):
    m = cv2.moments(c)
    if m["m00"] == 0:
        return None
    return np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])


def find_finder_candidates(binary):
    cnts, hier = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    out = []
    for i, c in enumerate(cnts):
        if hier[i][2] < 0:
            continue
        area_o = cv2.contourArea(c)
        if area_o < 150:
            continue
        (_, _), (w, h), _ = cv2.minAreaRect(c)
        so = (w + h) / 2
        if so < 14 or min(w, h) / max(w, h) < 0.7 or not (0.55 < area_o / so ** 2 < 1.08):
            continue
        co = _centroid(c)
        j = hier[i][2]
        while j >= 0:                                   # holes of the ring
            (_, _), (w2, h2), _ = cv2.minAreaRect(cnts[j])
            sh = (w2 + h2) / 2
            area_h = cv2.contourArea(cnts[j])
            if 0.58 < sh / so < 0.85 and area_h > 0:
                k = hier[j][2]
                while k >= 0:                           # cores inside the hole
                    ci = _centroid(cnts[k])
                    ar = cv2.contourArea(cnts[k]) / area_h
                    if ci is not None and co is not None and 0.12 < ar < 0.55 \
                            and np.linalg.norm(ci - co) < 0.12 * so:
                        out.append(dict(c=(co + ci) / 2, side=(so + sh * 7 / 5) / 2))
                    k = hier[k][0]
            j = hier[j][0]
    ded = []                                            # de-duplicate by centre
    for a in sorted(out, key=lambda d: -d["side"]):
        if all(np.linalg.norm(a["c"] - b["c"]) > 0.3 * a["side"] for b in ded):
            ded.append(a)
    return ded[:12]


def choose_triple(cands):
    best, best_err = None, 9e9
    for idx in itertools.combinations(range(len(cands)), 3):
        P = [cands[i]["c"] for i in idx]
        S = [cands[i]["side"] for i in idx]
        if max(S) / min(S) > 1.6:
            continue
        for corner in range(3):
            o = [x for x in range(3) if x != corner]
            v1, v2 = P[o[0]] - P[corner], P[o[1]] - P[corner]
            d1, d2 = np.linalg.norm(v1), np.linalg.norm(v2)
            if min(d1, d2) < 1.8 * np.mean(S) or abs(d1 - d2) / max(d1, d2) > 0.3:
                continue
            cosang = abs(v1 @ v2) / (d1 * d2)
            if cosang > 0.35:
                continue
            err = abs(d1 - d2) / max(d1, d2) + cosang
            if err < best_err:
                tl, a, b = P[corner], P[o[0]], P[o[1]]
                if (a - tl)[0] * (b - tl)[1] - (a - tl)[1] * (b - tl)[0] < 0:   # y-down: TR x BL must be > 0
                    a, b = b, a
                best, best_err = (np.array([tl, a, b], np.float32), float(np.mean(S))), err
    return best


# ------------------------------------------------------------------ 5. geometry
def _dst3(n, M=M_PX):
    return np.float32([[3.5 * M, 3.5 * M], [(n - 3.5) * M, 3.5 * M], [3.5 * M, (n - 3.5) * M]])


def _ap_template(M=M_PX):
    t = np.zeros((5 * M, 5 * M), np.float32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if max(abs(dx), abs(dy)) != 1:
                t[(dy + 2) * M:(dy + 3) * M, (dx + 2) * M:(dx + 3) * M] = 1
    return t


_TPL = _ap_template()


def _find_alignment(warped, A, n, M=M_PX):
    ec = (n - 6.5) * M
    half, pad = int(2.5 * M), int(1.8 * M)
    x0, y0 = max(0, int(round(ec)) - half - pad), max(0, int(round(ec)) - half - pad)
    x1, y1 = min(warped.shape[1], int(round(ec)) + half + pad + 1), min(warped.shape[0], int(round(ec)) + half + pad + 1)
    crop = warped[y0:y1, x0:x1]
    if crop.shape[0] < _TPL.shape[0] or crop.shape[1] < _TPL.shape[1]:
        return None
    res = cv2.matchTemplate(crop, _TPL, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    cx, cy = x0 + loc[0] + _TPL.shape[1] / 2, y0 + loc[1] + _TPL.shape[0] / 2
    if mx < 0.4 or np.hypot(cx - ec, cy - ec) > 1.8 * M:
        return None
    return cv2.invertAffineTransform(A) @ np.array([cx, cy, 1.0])


def _warp(ink, pts, n, refine=True, M=M_PX):
    dst3 = _dst3(n, M)
    A = cv2.getAffineTransform(pts, dst3)
    out = cv2.warpAffine(ink, A, (n * M, n * M), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if not refine or n < 25:
        return out, False
    ap = _find_alignment(out, A, n, M)
    if ap is None:
        return out, False
    src4 = np.vstack([pts, ap[None].astype(np.float32)]).astype(np.float32)
    dst4 = np.vstack([dst3, [[(n - 6.5) * M, (n - 6.5) * M]]]).astype(np.float32)
    H = cv2.getPerspectiveTransform(src4, dst4)
    return cv2.warpPerspective(ink, H, (n * M, n * M), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), True


# ------------------------------------------------------------------ 6-7. sampling / classification
def _box(ink_w, frac=0.4, M=M_PX):
    w = max(3, int(M * frac)) | 1
    return cv2.boxFilter(ink_w, -1, (w, w), normalize=True, borderType=cv2.BORDER_REPLICATE)


def _sample(blur, n, off=(0.0, 0.0), M=M_PX):
    idx = (np.arange(n) + 0.5) * M
    rows = np.clip(np.round(idx + off[1] * M).astype(int), 0, n * M - 1)
    cols = np.clip(np.round(idx + off[0] * M).astype(int), 0, n * M - 1)
    return blur[np.ix_(rows, cols)]


def _best_offset(blur, n, v):
    """Sub-module sampling offset. Scored on the WHOLE grid (variance of cell scores = crispness), so damage
    to a few function patterns (frames, faint timing dots, restyled alignment) cannot mislead it.
    Keeps (0,0) unless another offset is clearly crisper."""
    base = float(np.var(_sample(blur, n, (0.0, 0.0))))
    best, best_s = (0.0, 0.0), base * 1.02
    for oy in (-0.25, -0.125, 0, 0.125, 0.25):
        for ox in (-0.25, -0.125, 0, 0.125, 0.25):
            s = float(np.var(_sample(blur, n, (ox, oy))))
            if s > best_s:
                best, best_s = (ox, oy), s
    return best


CALIBRATION = "known_robust"   # threshold from KNOWN timing/alignment/separator cells, using robust quartiles
                               # (75th pct of known-dark, 25th pct of known-light) so partly damaged
                               # function patterns cannot drag it; falls back to Otsu if contrast is tiny.
                               # "otsu" alone splits strong colour gradients into two dark classes.


def _classify(scores, v):
    if CALIBRATION != "otsu":
        fm = T.function_masks(v)
        c, val = fm["calib"], fm["val"]
        dark = np.percentile(scores[c & (val == 1)], 75)
        light = np.percentile(scores[c & (val == 0)], 25)
        if dark - light >= 0.1:
            thr = float(np.clip((dark + light) / 2, 0.15, 0.45))
            half = max((dark - light) / 2, 1e-3)
            return (scores > thr).astype(np.uint8), np.clip(np.abs(scores - thr) / half, 0, 1)
    u8 = np.clip(scores * 255, 0, 255).astype(np.uint8).reshape(-1, 1)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = t / 255.0
    hi, lo = scores[scores > thr], scores[scores <= thr]
    half = max(((hi.mean() if hi.size else thr + .2) - (lo.mean() if lo.size else thr - .2)) / 2, 1e-3)
    return (scores > thr).astype(np.uint8), np.clip(np.abs(scores - thr) / half, 0, 1)


# ------------------------------------------------------------------ 8. logo
def detect_logo(grid, v):
    """Centred k x k block whose outer ring of cells is (almost) all light -> logo plate."""
    n = grid.shape[0]
    if n < 25:
        return np.zeros((n, n), bool)
    c, best = n // 2, 0
    for k in range(5, int(0.4 * n) + 1, 2):
        r0 = c - k // 2
        sub = grid[r0:r0 + k, r0:r0 + k]
        ring = np.concatenate([sub[0], sub[-1], sub[1:-1, 0], sub[1:-1, -1]])
        if (ring == 0).mean() >= 0.92:
            best = k
    m = np.zeros((n, n), bool)
    if best:
        r0 = c - best // 2
        m[r0:r0 + best, r0:r0 + best] = True
    return m


# ------------------------------------------------------------------ 9. FAST
def fast_recover(grid, version, fix_format=True, parts="FAST"):
    """FAST: Finder, Alignment, Separator, Timing correction. `parts` selects components (e.g. "F", "AT"),
    `fix_format` additionally repairs format/version information (reported separately in ablations)."""
    g = grid.copy()
    fm, cm = T.function_masks(version), T.component_masks(version)
    sel = np.zeros_like(fm["known"])
    for p in parts:
        sel |= cm[p]
    g[sel] = fm["val"][sel]
    if fix_format:
        info = T.read_format_info(grid)
        if info["dist"] <= T.FMT_TOL:
            T.write_format_info(g, info["ec_bits"], info["mask"])
        if version >= 7 and T.version_info_dist(grid, version) <= 4:
            T.write_version_info(g, version)
    return g


# ------------------------------------------------------------------ main entry
def reconstruct(img_bgr, use_fast=True, refine=True, version_hint=None):
    t0 = time.perf_counter()
    rec = Recon()
    tri = None
    for inv in (False, True):
        ink = _ink_map(img_bgr, inv)
        smooth = cv2.GaussianBlur(ink, (0, 0), 1.0)             # noise-robust copy for detection only
        for thr in INK_THRS:
            tri = choose_triple(find_finder_candidates(((smooth > thr).astype(np.uint8)) * 255))
            if tri is not None:
                break
        if tri is not None:
            rec.polarity = "light_on_dark" if inv else "dark_on_light"
            break
    if tri is None:
        rec.fail_reason, rec.seconds = "finders_not_found", time.perf_counter() - t0
        return rec
    pts, side = tri
    m = side / 7
    d = (np.linalg.norm(pts[1] - pts[0]) + np.linalg.norm(pts[2] - pts[0])) / 2
    n_est = d / m + 7
    v0 = int(round((n_est - 17) / 4))
    cands = [version_hint] if version_hint else [v for v in (v0 - 1, v0, v0 + 1) if 1 <= v <= 40]
    if not cands:
        rec.fail_reason, rec.seconds = "version_out_of_range", time.perf_counter() - t0
        return rec

    best = None
    for v in cands:
        n = T.size(v)
        ink_w, refined = _warp(ink, pts, n, refine)
        blur = _box(ink_w)
        grid, _ = _classify(_sample(blur, n), v)
        info = T.read_format_info(grid)
        key = (info["dist"] + T.version_info_dist(grid, v), abs(n - n_est))
        if best is None or key < best[0]:
            best = (key, v, blur, refined)
    _, v, blur, refined = best
    n = T.size(v)
    scores = _sample(blur, n, _best_offset(blur, n, v))          # timing-based sampling fit
    grid, conf = _classify(scores, v)
    logo = detect_logo(grid, v)
    fm = T.function_masks(v)
    unk = logo & fm["data"]
    grid = grid.copy()
    grid[unk] = 2
    conf = conf.copy()
    conf[unk] = 0

    info = T.read_format_info(grid)
    rec.ok, rec.version, rec.refined = True, v, refined
    rec.grid_raw, rec.grid_fast = grid, fast_recover(grid, v)
    rec.grid = rec.grid_fast if use_fast else rec.grid_raw
    rec.confidence, rec.logo_mask = conf, unk
    rec.fmt_dist, rec.fmt_ok = info["dist"], info["dist"] <= T.FMT_TOL
    rec.ec_bits, rec.mask_id = info["ec_bits"], info["mask"]
    if not rec.fmt_ok:
        rec.fail_reason = "format_invalid"
    rec.seconds = time.perf_counter() - t0
    return rec


def render_grid(grid, scale=10, border_modules=4):
    img = np.where(grid == 1, 0, np.where(grid == 2, 127, 255)).astype(np.uint8)
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    b = border_modules * scale
    return cv2.copyMakeBorder(img, b, b, b, b, cv2.BORDER_CONSTANT, value=255)
