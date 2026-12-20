#!/usr/bin/env python3
"""
24 protocol-level + statistical features from a reconstructed (or true) grid.
Grid: uint8, 1 dark / 0 light / 2 unknown (logo-hidden).

Changes vs. the original:
  * protocol features (version, mask, EC level, #alignment, remainder bits) are DERIVED from the grid itself
    (size / format bits), never passed in from metadata;  unreadable format -> -1
  * statistical features are computed over DATA modules only (scope="data"); scope="full" includes function
    patterns (useful for the FAST ablation); unknown modules are always excluded
  * count-like features are normalised (normalize=True) so they do not scale with version / URL length
  * qr_density and qr_mean_density are intentionally kept as duplicates (24 features, as in the spec)
"""
import math
import numpy as np
import qr_tables as T


def calculate_entropy(p1):
    e = 0.0
    for p in (p1, 1.0 - p1):
        if p > 0:
            e -= p * math.log2(p)
    return e


def count_histogram_peaks(projections, threshold_ratio=0.5):
    if len(projections) == 0:
        return 0
    mx = np.max(projections)
    if mx == 0:
        return 0
    peaks, inside = 0, False
    for val in projections:
        if val >= mx * threshold_ratio and not inside:
            peaks, inside = peaks + 1, True
        elif val < mx * threshold_ratio:
            inside = False
    return peaks


def extract_features(grid, normalize=True, scope="data"):
    n = grid.shape[0]
    version = (n - 17) // 4
    fm = T.function_masks(version)
    use = (fm["data"] if scope == "data" else np.ones((n, n), bool)) & (grid != 2)
    g = grid == 1
    n_use = max(int(use.sum()), 1)

    info = T.read_format_info(grid)
    fmt_ok = info["dist"] <= T.FMT_TOL
    mask_id = info["mask"] if fmt_ok else -1
    ecc = T.EC_ORDINAL[info["ec_bits"]] if fmt_ok else -1

    black, white = int((g & use).sum()), int((~g & use).sum())
    density = black / n_use
    bw_ratio = black / white if white > 0 else 0.0

    hb, vb = use[:, :-1] & use[:, 1:], use[:-1, :] & use[1:, :]
    th, tv = (g[:, :-1] != g[:, 1:]) & hb, (g[:-1, :] != g[1:, :]) & vb
    row_trans, col_trans = int(th.sum()), int(tv.sum())
    row_proj, col_proj = th.sum(axis=1), tv.sum(axis=0)

    def region_density(sl):
        u = use[sl]
        return float((g[sl] & u).sum() / u.sum()) if u.sum() else 0.0

    h2 = n // 2
    tl, tr = region_density((slice(0, h2), slice(0, h2))), region_density((slice(0, h2), slice(h2, n)))
    bl, br = region_density((slice(h2, n), slice(0, h2))), region_density((slice(h2, n), slice(h2, n)))
    center = region_density((slice(n // 4, 3 * n // 4), slice(n // 4, 3 * n // 4)))

    def axis_std(axis):
        cnt = use.sum(axis=axis)
        ok = cnt > 0
        dens = (g & use).sum(axis=axis)[ok] / cnt[ok]
        return float(np.std(dens)) if dens.size else 0.0

    if normalize:
        black_f, white_f = black / n_use, white / n_use
        rt, ct = row_trans / max(int(hb.sum()), 1), col_trans / max(int(vb.sum()), 1)
    else:
        black_f, white_f, rt, ct = float(black), float(white), float(row_trans), float(col_trans)

    return {
        "qr_version": float(version),
        "qr_masking_pattern": float(mask_id),
        "qr_ecc_level": float(ecc),
        "qr_alignment_patterns": float(len(T.alignment_centers(version))),
        "qr_req_remainder_bits": float(T.remainder_bits(version)),
        "qr_no_of_white_modules": float(white_f),
        "qr_no_of_black_modules": float(black_f),
        "qr_black_white_ratio": float(bw_ratio),
        "qr_density": float(density),
        "qr_mean_density": float(density),               # duplicate of qr_density, kept on purpose
        "qr_row_transitions_total": float(rt),
        "qr_std_density_rows": axis_std(1),
        "qr_std_density_cols": axis_std(0),
        "qr_entropy": float(calculate_entropy(density)),
        "qr_vertical_asymmetry": abs(tl - tr) + abs(bl - br),
        "qr_horizontal_asymmetry": abs(tl - bl) + abs(tr - br),
        "qr_col_transitions_total": float(ct),
        "qr_center_density": center,
        "qr_top_left_density": tl,
        "qr_top_right_density": tr,
        "qr_bottom_left_density": bl,
        "qr_bottom_right_density": br,
        "qr_row_histogram_peaks": float(count_histogram_peaks(row_proj)),
        "qr_col_histogram_peaks": float(count_histogram_peaks(col_proj)),
    }


FEATURE_NAMES = [
    "qr_version", "qr_masking_pattern", "qr_ecc_level", "qr_alignment_patterns", "qr_req_remainder_bits",
    "qr_no_of_white_modules", "qr_no_of_black_modules", "qr_black_white_ratio", "qr_density", "qr_mean_density",
    "qr_row_transitions_total", "qr_std_density_rows", "qr_std_density_cols", "qr_entropy", "qr_vertical_asymmetry",
    "qr_horizontal_asymmetry", "qr_col_transitions_total", "qr_center_density", "qr_top_left_density",
    "qr_top_right_density", "qr_bottom_left_density", "qr_bottom_right_density", "qr_row_histogram_peaks",
    "qr_col_histogram_peaks",
]
