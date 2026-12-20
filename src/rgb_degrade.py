"""Apply the original eight synthetic damage recipes to RGB before conversion.
Uses the same geometric, illumination and shared-noise rules as grayscale;
JPEG compression now preserves color channels. OpenCV uses BGR for file codecs.
"""

import numpy as np
import cv2 as cv


def degrade_rgb(rgb, k, b, seed):
    assert rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.uint8
    assert k in range(8) and b in (1, 2)
    a = rgb.copy()
    n = len(a)
    r = np.random.default_rng(seed)
    if k in (0, 7):
        a = cv.GaussianBlur(a, (0, 0), 1.05 * b)
    if k in (1, 7):
        a = np.clip(a + r.normal(0, 13 * b, a.shape[:2])[..., None], 0, 255).astype(
            np.uint8
        )
    if k in (2, 7):
        a = cv.warpAffine(
            a,
            cv.getRotationMatrix2D((n / 2, n / 2), 6 * b, 0.89),
            (n, n),
            borderValue=(255, 255, 255),
        )
    if k in (3, 7):
        u = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
        dest = (
            u
            + np.float32([[0.05, 0.01], [-0.02, 0.07], [-0.04, -0.02], [0.01, -0.06]])
            * n
            * b
        )
        a = cv.warpPerspective(
            a, cv.getPerspectiveTransform(u, dest), (n, n), borderValue=(255, 255, 255)
        )
    if k in (4, 7):
        a = (a * np.linspace(1 - 0.33 * b, 1, n)[None, :, None]).astype(np.uint8)
    if k in (5, 7):
        a = cv.resize(a, None, fx=0.55 / b, fy=0.55 / b, interpolation=cv.INTER_AREA)
    if k in (6, 7):
        ok, enc = cv.imencode(
            ".jpg",
            cv.cvtColor(a, cv.COLOR_RGB2BGR),
            [cv.IMWRITE_JPEG_QUALITY, 65 - 25 * b],
        )
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        a = cv.cvtColor(cv.imdecode(enc, cv.IMREAD_COLOR), cv.COLOR_BGR2RGB)
    return a
