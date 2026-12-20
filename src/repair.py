# Quishing project, structural analysis. FAST concept from Akram et al. (arXiv 2601.06768). INFO is a project extension using python-qrcode BCH.
from scan import template, recover
import numpy as np
from extract import extract
from format_words import WORDS
from qrcode.util import BCH_type_number


def positions(n):
    a = [(i, 8) for i in [0, 1, 2, 3, 4, 5, 7, 8]] + [
        (8, i) for i in [7, 5, 4, 3, 2, 1, 0]
    ]
    b = [(8, n - i - 1) for i in range(8)] + [(i, 8) for i in range(n - 7, n)]
    c = [(i, n - 11 + j) for i in range(6) for j in range(3)] if n >= 45 else []
    return [
        tuple(np.array(x, dtype=int).reshape(-1, 2).T)
        for x in (a, b, c, [(j, i) for i, j in c])
    ]


def bits(w, n):
    return (w >> np.arange(n)) & 1


codes = np.array([bits(w, 15) for w in WORDS])


def features(img):
    r = recover(img)
    if r is None:
        return
    g = r[None]
    n = len(r)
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
    if not ok[0]:
        return
    f = extract(g)
    f.ecc = "LMQH".index(f.ecc.iloc[0])
    return f.to_numpy(dtype=float)
