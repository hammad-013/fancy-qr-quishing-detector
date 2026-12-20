"""
QR Model-2 constants and helpers, DERIVED from the spec algorithms (no hand-typed tables).
Everything here is verified against segno for versions 1..40 by selfcheck.py.
"""
from functools import lru_cache
import numpy as np

FMT_TOL = 5                      # joint Hamming distance (2 copies) accepted as "format valid"
EC_BITS = {"m": 0, "l": 1, "h": 2, "q": 3}      # format-info EC indicator bits
EC_ORDINAL = {1: 0, 0: 1, 3: 2, 2: 3}           # indicator bits -> L,M,Q,H = 0..3


def size(v):
    return 17 + 4 * v


def popcount(a):
    a = np.asarray(a, dtype=np.int64)
    return sum(((a >> i) & 1) for i in range(32))


# ---------------------------------------------------------------- alignment / remainder
def alignment_positions(v):
    if v == 1:
        return []
    num = v // 7 + 2
    step = 26 if v == 32 else (v * 4 + num * 2 + 1) // (num * 2 - 2) * 2
    pos = [size(v) - 7 - i * step for i in range(num - 1)] + [6]
    return pos[::-1]


def alignment_centers(v):
    pos = alignment_positions(v)
    n = len(pos)
    return [(r, c) for i, r in enumerate(pos) for j, c in enumerate(pos)
            if not ((i == 0 and j == 0) or (i == 0 and j == n - 1) or (i == n - 1 and j == 0))]


def remainder_bits(v):
    if v == 1:
        return 0
    if v <= 6:
        return 7
    if v <= 13:
        return 0
    if v <= 20:
        return 3
    if v <= 27:
        return 4
    if v <= 34:
        return 3
    return 0


# ---------------------------------------------------------------- format information
def _fmt_codeword(ec_bits, mask):
    data = (ec_bits << 3) | mask
    rem = data
    for _ in range(10):
        rem = (rem << 1) ^ ((rem >> 9) * 0x537)
    return ((data << 10) | rem) ^ 0x5412


FORMAT_TABLE = [(_fmt_codeword(e, m), e, m) for e in range(4) for m in range(8)]
_CW = np.array([c for c, _, _ in FORMAT_TABLE], dtype=np.int64)


def format_positions(n):
    c1 = [(i, 8) for i in range(6)] + [(7, 8), (8, 8), (8, 7)] + [(8, 14 - i) for i in range(9, 15)]
    c2 = [(8, n - 1 - i) for i in range(8)] + [(n - 15 + i, 8) for i in range(8, 15)]
    return c1, c2


def _read(grid, pos):
    return sum((int(grid[r, c] == 1)) << i for i, (r, c) in enumerate(pos))


def read_format_info(grid):
    """Nearest-codeword decode of both format copies jointly."""
    c1, c2 = format_positions(grid.shape[0])
    r1, r2 = _read(grid, c1), _read(grid, c2)
    d = popcount(_CW ^ r1) + popcount(_CW ^ r2)
    i = int(np.argmin(d))
    return dict(dist=int(d[i]), ec_bits=FORMAT_TABLE[i][1], mask=FORMAT_TABLE[i][2])


def write_format_info(grid, ec_bits, mask):
    cw = _fmt_codeword(ec_bits, mask)
    for pos in format_positions(grid.shape[0]):
        for i, (r, c) in enumerate(pos):
            grid[r, c] = (cw >> i) & 1


# ---------------------------------------------------------------- version information (v>=7)
def _ver_codeword(v):
    rem = v
    for _ in range(12):
        rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
    return (v << 12) | rem


def version_info_positions(n):
    return ([(i // 3, n - 11 + i % 3) for i in range(18)],
            [(n - 11 + i % 3, i // 3) for i in range(18)])


def version_info_dist(grid, v):
    if v < 7:
        return 0
    c1, c2 = version_info_positions(grid.shape[0])
    cw = _ver_codeword(v)
    return int(min(popcount(_read(grid, c1) ^ cw), popcount(_read(grid, c2) ^ cw)))


def write_version_info(grid, v):
    if v < 7:
        return
    cw = _ver_codeword(v)
    for pos in version_info_positions(grid.shape[0]):
        for i, (r, c) in enumerate(pos):
            grid[r, c] = (cw >> i) & 1


# ---------------------------------------------------------------- function-pattern masks
@lru_cache(maxsize=None)
def function_masks(v):
    """known: cells whose value is fixed by the spec (finder, separator, timing, alignment, dark module)
       val  : their values            info : format/version-info cells (value depends on the symbol)
       data : everything else (data + EC + remainder)
       calib: known cells MINUS the 7x7 finder blocks (fancy eyes make those unreliable for calibration)"""
    n = size(v)
    known = np.zeros((n, n), bool)
    val = np.zeros((n, n), np.uint8)
    info = np.zeros((n, n), bool)

    def setk(r, c, x):
        known[r, c] = True
        val[r, c] = int(x)

    for i in range(n):
        setk(6, i, i % 2 == 0)
        setk(i, 6, i % 2 == 0)
    for cy, cx in ((3, 3), (3, n - 4), (n - 4, 3)):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                rr, cc = cy + dy, cx + dx
                if 0 <= rr < n and 0 <= cc < n:
                    setk(rr, cc, max(abs(dx), abs(dy)) not in (2, 4))
    for cr, cc in alignment_centers(v):
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                setk(cr + dy, cc + dx, max(abs(dx), abs(dy)) != 1)
    for pos in format_positions(n):
        for r, c in pos:
            info[r, c] = True
    if v >= 7:
        for pos in version_info_positions(n):
            for r, c in pos:
                info[r, c] = True
    setk(n - 8, 8, 1)                       # dark module
    data = ~(known | info)
    calib = known.copy()
    calib[0:7, 0:7] = False
    calib[0:7, n - 7:] = False
    calib[n - 7:, 0:7] = False
    out = dict(known=known, val=val, info=info, data=data, calib=calib)
    for a in out.values():
        a.flags.writeable = False
    return out


@lru_cache(maxsize=None)
def component_masks(v):
    """FAST components. F: finder 7x7 blocks (+dark module) | S: separators | A: alignment patterns
       T: timing lines (cells not already in F/S/A)."""
    n = size(v)
    F = np.zeros((n, n), bool)
    S = np.zeros((n, n), bool)
    A = np.zeros((n, n), bool)
    T_ = np.zeros((n, n), bool)
    for cy, cx in ((3, 3), (3, n - 4), (n - 4, 3)):
        for dy in range(-4, 5):
            for dx in range(-4, 5):
                rr, cc = cy + dy, cx + dx
                if 0 <= rr < n and 0 <= cc < n:
                    (S if max(abs(dx), abs(dy)) == 4 else F)[rr, cc] = True
    F[n - 8, 8] = True
    for cr, cc in alignment_centers(v):
        A[cr - 2:cr + 3, cc - 2:cc + 3] = True
    T_[6, :] = True
    T_[:, 6] = True
    T_ &= ~(F | S | A)
    out = dict(F=F, S=S, A=A, T=T_)
    for a in out.values():
        a.flags.writeable = False
    return out
