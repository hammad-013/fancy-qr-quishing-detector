"""Offline unit checks with inert QR payloads; no URL dataset is needed."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import cv2 as cv
import qrcode
from render_color import render_rgb, NAMES
from rgb_degrade import degrade_rgb
from reconstruct_enhanced import reconstruct, describe, KEYS, METHODS
from repair import features


def main():
    q = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=0)
    q.add_data("QUISHING RECONSTRUCTION TEST - INERT TEXT")
    q.make(fit=True)
    g = np.asarray(q.get_matrix(), dtype=np.uint8)
    for i, palette in enumerate(NAMES, 1):
        rgb = render_rgb(g, i, palette)
        assert rgb.ndim == 3 and rgb.shape[2] == 3
        assert np.any(rgb[:, :, 0] != rgb[:, :, 1])
        for damage in range(8):
            a = degrade_rgb(rgb, damage, 2, 42)
            assert np.array_equal(a, degrade_rgb(rgb, damage, 2, 42))
            assert a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3
        results = reconstruct(rgb)
        assert tuple(results) == METHODS
        base, ms = results["baseline"]
        _, x = describe(base, g, ms)
        original = features(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))
        expected = np.full(len(KEYS), np.nan) if original is None else original[0]
        np.testing.assert_array_equal(x, expected)
        fast, _ = reconstruct(rgb, early_exit=True)["E_multipoint"]
        original_e, _ = results["E_multipoint"]
        _, fast_vec = describe(fast, g, 0)
        _, base_vec = describe(original_e, g, 0)
        np.testing.assert_array_equal(fast_vec, base_vec)
        # Corruption exercises fallback choices, not only clean successes.
        stress = degrade_rgb(rgb, 7, 2, 42)
        old, _ = reconstruct(stress)["E_multipoint"]
        new, _ = reconstruct(stress, early_exit=True)["E_multipoint"]
        np.testing.assert_array_equal(describe(old, g, 0)[1], describe(new, g, 0)[1])
        b = results["baseline"][0]
        if b is not None and b.usable:
            for method in METHODS[1:4]:
                assert results[method][0] is b
    print(
        "PASS: genuine RGB, deterministic damage, original feature equivalence cumulative fallback and optimized E equivalence checks."
    )


if __name__ == "__main__":
    main()
