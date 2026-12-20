"""Color channel, threshold and multipoint reconstruction."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np
import cv2 as cv

ROOT = Path(__file__).resolve().parent.parent
from scan import recover, template, pts, ref
from repair import positions, codes, bits
from format_words import WORDS
from extract import extract, KEYS
from qrcode.util import BCH_type_number

cv.setNumThreads(1)
DET = cv.QRCodeDetector()
CLAHE = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
METHODS = ("baseline", "C_channels", "D_thresholds", "E_multipoint")
VERSION_THRESHOLD = 0.27
CANDIDATE_CHANNELS = 2
MULTIPOINT_GEOMETRIES = 4
OFFSETS = (-0.18, 0.0, 0.18)


@dataclass
class Candidate:
    raw: np.ndarray
    channel: str
    threshold: str
    sampling: str
    h: np.ndarray | None = None
    binary: np.ndarray | None = None
    quality: float = 0.0
    repaired: np.ndarray | None = None

    @property
    def usable(self):
        return self.repaired is not None


def repair_grid(raw):
    """Exactly the grayscale baseline FAST+INFO logic, returning the repaired grid."""
    if raw is None:
        return None
    g = raw.copy()[None]
    n = len(raw)
    v = (n - 17) // 4
    a, b, c, h = positions(n)
    m, t = template(v)
    g[:, m] = t[m]
    left = g[:, *a]
    right = g[:, *b]
    dl = (left[:, None] != codes).sum(2)
    dr = (right[:, None] != codes).sum(2)
    dist = dl + dr
    dist[np.minimum(dl, dr) > 3] = 100
    j = dist.argmin(1)
    ok = (dist == dist.min(1)[:, None]).sum(1) == 1
    for u in (a, b):
        g[:, *u] = np.where(ok[:, None], codes[j], g[:, *u])
    if v >= 7:
        for u in (c, h):
            g[:, *u] = bits(BCH_type_number(int(v)), 18)
    ok = (g[:, *a] == g[:, *b]).all(1) & np.isin(
        g[:, *a] @ (1 << np.arange(15)), list(WORDS)
    )
    return g[0] if ok[0] else None


def vector(grid):
    if grid is None:
        return np.full(len(KEYS), np.nan)
    f = extract(grid[None])
    f.ecc = "LMQH".index(f.ecc.iloc[0])
    return f.to_numpy(dtype=float)[0]


def structural_quality(raw):
    """Lower is better; only QR standard patterns and fields, before repair."""
    n = len(raw)
    v = (n - 17) // 4
    m, t = template(v)
    fixed = float((raw[m] != t[m]).mean())
    a, b, c, h = positions(n)
    left, right = raw[a], raw[b]
    dl = (codes != left).sum(1)
    dr = (codes != right).sum(1)
    fmt = float((dl + dr).min() / 30)
    ver = 0.0
    if v >= 7:
        expected = bits(BCH_type_number(v), 18)
        ver = float(((raw[c] != expected).sum() + (raw[h] != expected).sum()) / 36)
    return 0.7 * fixed + 0.25 * fmt + 0.05 * ver


def make(raw, channel, threshold, sampling, h=None, binary=None):
    if raw is None:
        return None
    return Candidate(
        raw,
        channel,
        threshold,
        sampling,
        h,
        binary,
        structural_quality(raw),
        repair_grid(raw),
    )


def locate(a):
    ok, p = DET.detect(a)
    if not ok:
        return None
    return cv.getPerspectiveTransform(
        np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), p[0]
    )


def remap(binary, h, points):
    return cv.remap(
        binary, cv.perspectiveTransform(np.float32(points), h), None, cv.INTER_NEAREST
    )


def versions(binary, h):
    # Same template shortlist and threshold used by the existing sampler.
    score = (remap(binary, h, pts) != ref).mean(1)
    return [
        int(i) + 1
        for i in np.argsort(score, kind="stable")[:2]
        if score[i] <= VERSION_THRESHOLD
    ]


def sample(binary, h, v, multi=False, shift=(0.0, 0.0)):
    n = 17 + 4 * v
    p = (np.indices((n, n), dtype="f")[::-1].transpose(1, 2, 0) + 0.5) / n
    dx, dy = shift
    if not multi:
        return remap(binary, h, p + np.float32([dx / n, dy / n]))
    votes = np.zeros((n, n), np.uint8)
    for x in OFFSETS:
        for y in OFFSETS:
            votes += remap(binary, h, p + np.float32([(x + dx) / n, (y + dy) / n]))
    return (votes >= 5).astype(np.uint8)


def threshold(a, name):
    if name == "otsu":
        return cv.threshold(a, 0, 1, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
    if name == "gaussian":
        return cv.adaptiveThreshold(
            a, 1, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 31, 9
        )
    if name == "clahe_mean":
        a = CLAHE.apply(a)
    return cv.adaptiveThreshold(
        a, 1, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 31, 9
    )


def first(pool):
    for c in pool:
        if c.usable:
            return c
    return pool[0] if pool else None


def candidates_from(a, name, method, h, multi=False):
    binary = threshold(a, method)
    if h is None:
        if method == "clahe_mean":
            h = locate(CLAHE.apply(a))
        if h is None:
            h = locate((1 - binary) * 255)
    if h is None:
        return []
    versions_found = versions(binary, h)
    return [
        make(
            sample(binary, h, v, multi),
            name,
            method,
            "multi" if multi else "center",
            h,
            binary,
        )
        for v in versions_found[: (2 if multi else 1)]
    ]


def reconstruct(rgb, only_baseline=False, early_exit=False):
    """Return cumulative recovery candidates and elapsed milliseconds."""
    start = perf_counter()
    gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    base = make(recover(gray), "gray", "mean", "center")
    out = {"baseline": (base, (perf_counter() - start) * 1000)}
    if only_baseline:
        return out
    # E returns the earliest usable candidate. Stop once that choice is fixed.
    # Default behavior remains unchanged for full ablation and timing.
    if early_exit and base is not None and base.usable:
        out["E_multipoint"] = (base, (perf_counter() - start) * 1000)
        return out
    pool = [base] if base is not None else []
    lab = cv.cvtColor(rgb, cv.COLOR_RGB2LAB)
    hsv = cv.cvtColor(rgb, cv.COLOR_RGB2HSV)
    channels = {
        "gray": gray,
        "red": rgb[:, :, 0],
        "green": rgb[:, :, 1],
        "blue": rgb[:, :, 2],
        "lab_l": lab[:, :, 0],
        "hsv_v": hsv[:, :, 2],
    }
    channels = {k: np.ascontiguousarray(v) for k, v in channels.items()}
    geometries = {}
    channel_quality = {}
    # Baseline is kept verbatim. The second gray sample is only for its
    # geometry, which can then be reused for threshold and sampling stages.
    for k, a in channels.items():
        h = locate(a)
        geometries[k] = h
        if h is None:
            continue
        cs = candidates_from(a, k, "mean", h)
        if cs:
            channel_quality[k] = cs[0].quality
            pool.extend(cs)
            if early_exit and any(c.usable for c in cs):
                out["E_multipoint"] = (first(pool), (perf_counter() - start) * 1000)
                return out
    out["C_channels"] = (first(pool), (perf_counter() - start) * 1000)
    # At most two channels: gray plus the most structurally consistent
    # alternate channel (even if another produces no usable classifier input).
    alternate = sorted(
        [k for k in channels if k != "gray"],
        key=lambda k: channel_quality.get(k, float("inf")),
    )
    selected = ["gray"] + alternate[: CANDIDATE_CHANNELS - 1]
    for k in selected:
        for method in ("otsu", "gaussian", "clahe_mean"):
            cs = candidates_from(channels[k], k, method, geometries[k])
            pool.extend(cs)
            if early_exit and any(c.usable for c in cs):
                out["E_multipoint"] = (first(pool), (perf_counter() - start) * 1000)
                return out
    out["D_thresholds"] = (first(pool), (perf_counter() - start) * 1000)
    # Use up to four best distinct candidate geometries/thresholds.
    shortlist = sorted([c for c in pool if c.h is not None], key=lambda c: c.quality)
    seen = set()
    seeds = []
    for c in shortlist:
        key = (c.channel, c.threshold)
        if key not in seen:
            seen.add(key)
            seeds.append(c)
        if len(seeds) >= MULTIPOINT_GEOMETRIES:
            break
    for c in seeds:
        for v in versions(c.binary, c.h):
            pool.append(
                make(
                    sample(c.binary, c.h, v, True),
                    c.channel,
                    c.threshold,
                    "multi",
                    c.h,
                    c.binary,
                )
            )
    # Take first usable cumulative candidate; if none can be scored, retain
    # first recovered grid so error and unresolved cases remain measurable.
    out["E_multipoint"] = (first(pool), (perf_counter() - start) * 1000)
    return out


def describe(candidate, true, ms):
    """Ground truth is used here only, after reconstruction/selection."""
    if candidate is None:
        return dict(
            recovered=False,
            usable=False,
            right_dimension=False,
            raw_error=np.nan,
            repaired_error=np.nan,
            channel="",
            threshold="",
            sampling="",
            quality=np.nan,
            time_ms=ms,
        ), vector(None)
    good = candidate.raw.shape == true.shape
    return dict(
        recovered=True,
        usable=candidate.usable,
        right_dimension=good,
        raw_error=float((candidate.raw != true).mean()) if good else np.nan,
        repaired_error=float((candidate.repaired != true).mean())
        if good and candidate.usable
        else np.nan,
        channel=candidate.channel,
        threshold=candidate.threshold,
        sampling=candidate.sampling,
        quality=candidate.quality,
        time_ms=ms,
    ), vector(candidate.repaired)
