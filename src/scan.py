# Quishing project, structural analysis. OpenCV and python-qrcode implement localization and standard pattern placement.
import cv2 as cv, numpy as np, qrcode
from functools import lru_cache

cv.setNumThreads(1)
det = cv.QRCodeDetector()


@lru_cache(None)
def template(v):
    n = 17 + 4 * v
    q = qrcode.QRCode(version=v)
    q.modules_count = n
    q.modules = [[None] * n for _ in range(n)]
    for y, x in [(0, 0), (0, n - 7), (n - 7, 0)]:
        q.setup_position_probe_pattern(y, x)
    q.setup_position_adjust_pattern()
    q.setup_timing_pattern()
    q.modules[n - 8][8] = True
    a = np.array(q.modules, object)
    return a != None, a.astype(bool)


def render(g, s):
    n = len(g)
    y, x = np.indices((8, 8))
    x = abs(x - 3.5)
    y = abs(y - 3.5)
    tile = [
        x < 4,
        x * x + y * y < 15,
        x + y <= 4,
        x * x + y * y <= 19,
        (x < 3) & (y < 3),
        x * x + y * y <= 19,
        x < 4,
        x < 4,
    ][s]
    a = (g[:, :, None, None] & tile).transpose(0, 2, 1, 3).reshape(n * 8, n * 8)
    for i, j in [(0, 0), (0, n - 7), (n - 7, 0)]:
        r = a[i * 8 : i * 8 + 56, j * 8 : j * 8 + 56]
        r[:] = g[i : i + 7, j : j + 7].repeat(8, 0).repeat(8, 1)
        if s == 5:
            Y, X = np.indices(r.shape)
            R = (
                np.maximum(abs(Y - 27.5) - 17, 0) ** 2
                + np.maximum(abs(X - 27.5) - 17, 0) ** 2
            )
            r[R > 121] = 0
    if s >= 6:
        c = n * 4
        h = round(c * (0.13 if s == 6 else 0.23))
        a[c - h : c + h, c - h : c + h] = 0
        cv.circle(a.view("uint8"), (c, c), h // 2, 1, -1)
        cv.line(a.view("uint8"), (c - h // 3, c), (c + h // 3, c), 0, 2)
    a = np.pad(a, 32)
    if s in [3, 5]:
        colors = np.linspace([95, 30, 10], [105, 35, 125], len(a)).astype("uint8")
        return cv.cvtColor(
            np.where(a[:, :, None], colors[None], np.uint8(255)), cv.COLOR_BGR2GRAY
        )
    return np.where(a, 45 if s == 4 else 0, 255).astype("uint8")


def degrade(a, k, b, seed):
    n = len(a)
    r = np.random.default_rng(seed)
    if k in (0, 7):
        a = cv.GaussianBlur(a, (0, 0), 1.05 * b)
    if k in (1, 7):
        a = np.clip(a + r.normal(0, 13 * b, a.shape), 0, 255).astype("uint8")
    if k in (2, 7):
        a = cv.warpAffine(
            a,
            cv.getRotationMatrix2D((n / 2, n / 2), 6 * b, 0.89),
            (n, n),
            borderValue=255,
        )
    if k in (3, 7):
        u = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
        a = cv.warpPerspective(
            a,
            cv.getPerspectiveTransform(
                u,
                u
                + np.float32(
                    [[0.05, 0.01], [-0.02, 0.07], [-0.04, -0.02], [0.01, -0.06]]
                )
                * n
                * b,
            ),
            (n, n),
            borderValue=255,
        )
    if k in (4, 7):
        a = (a * np.linspace(1 - 0.33 * b, 1, n)).astype("uint8")
    if k in (5, 7):
        a = cv.resize(a, None, fx=0.55 / b, fy=0.55 / b, interpolation=cv.INTER_AREA)
    if k in (6, 7):
        a = cv.imdecode(cv.imencode(".jpg", a, [1, 65 - 25 * b])[1], 0)
    return a


def candidates():
    points = []
    ref = []
    for v in range(1, 41):
        n = 17 + 4 * v
        mask, g = template(v)
        y, x = np.where(mask)
        i = np.linspace(0, len(x) - 1, 160).astype(int)
        points.append(np.stack([x[i] + 0.5, y[i] + 0.5], 1) / n)
        ref.append(g[y[i], x[i]])
    return np.float32(points), np.array(ref)


pts, ref = candidates()


def recover(a):
    ok, p = det.detect(a)
    if not ok:
        return
    H = cv.getPerspectiveTransform(np.float32([[0, 0], [1, 0], [1, 1], [0, 1]]), p[0])
    binary = cv.adaptiveThreshold(
        a, 1, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 31, 9
    )

    def sample(x):
        return cv.remap(
            binary, cv.perspectiveTransform(np.float32(x), H), None, cv.INTER_NEAREST
        )

    score = (sample(pts) != ref).mean(1)
    v = score.argmin() + 1
    if score.min() > 0.27:
        return
    n = 17 + 4 * v
    return sample((np.indices((n, n), dtype="f")[::-1].transpose(1, 2, 0) + 0.5) / n)
