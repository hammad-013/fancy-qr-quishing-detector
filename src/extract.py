# Quishing project, structural analysis. NumPy/pandas. Independent QRïS reconstruction (arXiv 2510.17175).
import numpy as np
import pandas as pd
from format_words import WORDS

KEYS = "version ecc mask alignment remainder white black ratio density mean_density sd_rows sd_cols row_total col_total entropy vertical_asym horizontal_asym top_left top_right bottom_left bottom_right center row_peaks col_peaks".split()


def extract(g):
    g = np.asarray(g)
    if g.ndim != 3 or g.shape[1] != g.shape[2] or not np.isin(g, [0, 1]).all():
        raise ValueError("binary square batches required")
    n = g.shape[1]
    v = (n - 17) // 4
    if not 1 <= v <= 40 or n != 17 + 4 * v:
        raise ValueError("dimension")
    a = np.concatenate(
        [g[:, 8, :6], g[:, 8, 7:9], g[:, 7:8, 8], g[:, :6, 8][:, ::-1]], axis=1
    )
    b = np.concatenate([g[:, -7:, 8][:, ::-1], g[:, 8, -8:]], axis=1)
    if not np.array_equal(a, b):
        raise ValueError("format copies")
    words = a @ (1 << np.arange(14, -1, -1))
    em = [WORDS[int(w)] for w in words]
    black = g.sum((1, 2))
    white = n * n - black
    d = black / (n * n)

    def axis(x):
        s = x.sum(2)
        sd = s.std(1)
        up = (x[:, :, 1:] > x[:, :, :-1]).sum((1, 2))
        down = (x[:, :, 1:] < x[:, :, :-1]).sum((1, 2))
        return (
            sd / n,
            up + 255 * down,
            128 * (x != x[:, :, ::-1]).mean((1, 2)),
            (s > s.mean(1)[:, None] + sd[:, None]).sum(1),
        )

    r, c = axis(g), axis(g.transpose(0, 2, 1))
    k = n // 5
    lo = n // 3
    hi = 2 * n // 3
    h = -(d * np.log2(d) + (1 - d) * np.log2(1 - d))
    rem = (
        7
        if 2 <= v <= 6
        else 3
        if 14 <= v <= 20 or 28 <= v <= 34
        else 4
        if 21 <= v <= 27
        else 0
    )
    return pd.DataFrame(
        dict(
            zip(
                KEYS,
                [
                    v,
                    [e for e, m in em],
                    [m for e, m in em],
                    0 if v == 1 else (v // 7 + 2) ** 2 - 3,
                    rem,
                    white,
                    black,
                    black / white,
                    d,
                    d,
                    r[0],
                    c[0],
                    r[1],
                    c[1],
                    h,
                    r[2],
                    c[2],
                    g[:, :k, :k].mean((1, 2)),
                    g[:, :k, -k:].mean((1, 2)),
                    g[:, -k:, :k].mean((1, 2)),
                    g[:, -k:, -k:].mean((1, 2)),
                    g[:, lo:hi, lo:hi].mean((1, 2)),
                    r[3],
                    c[3],
                ],
            )
        )
    )
