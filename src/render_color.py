"""RGB rendering: Recolor the existing fancy QR geometry. No URL parsing.
Original silhouette comes from Quishing's grayscale renderer (OpenCV/NumPy).
The only PNGs written by this module encode inert, non-URL demonstration text.
"""

from pathlib import Path
import argparse
import numpy as np
import cv2 as cv

ROOT = Path(__file__).resolve().parent.parent
from scan import render

# RGB tuples; all are fixed before evaluation. The foreground remains generally
# darker than the background. This is not a search for adversarial colors.
PALETTES = {
    "navy_white": ((16, 48, 96), (255, 255, 255), None, "solid"),
    "emerald_cream": ((14, 96, 69), (251, 246, 226), None, "solid"),
    "burgundy_blush": ((125, 28, 69), (255, 239, 245), None, "solid"),
    "violet_gradient": ((40, 35, 115), (255, 255, 255), (123, 38, 107), "gradient"),
    "ocean_gradient": ((7, 56, 128), (232, 249, 255), (14, 115, 101), "gradient"),
    "two_tone": ((23, 59, 111), (252, 249, 239), (126, 46, 97), "two_tone"),
    "accent_finders": ((47, 45, 82), (248, 244, 255), (20, 105, 84), "finders"),
}
NAMES = tuple(PALETTES)


def render_rgb(grid, style, palette):
    """Return an H x W x 3 uint8 RGB image; preserve module geometry."""
    base = render(grid, int(style))
    mask = base < 255
    fg, bg, accent, mode = PALETTES[palette]
    h, w = base.shape
    fg = np.asarray(fg, dtype=np.uint8)
    bg = np.asarray(bg, dtype=np.uint8)
    rgb = np.broadcast_to(bg, (h, w, 3)).copy()
    if mode == "gradient":
        ramp = np.rint(np.linspace(fg, np.asarray(accent), w)).astype(np.uint8)
        rgb[mask] = np.broadcast_to(ramp[None, :, :], rgb.shape)[mask]
    elif mode == "two_tone":
        r, c = np.indices((h, w))
        alternate = ((r // 16 + c // 16) % 2) == 0
        rgb[mask & alternate] = fg
        rgb[mask & ~alternate] = accent
    else:
        rgb[mask] = fg
        if mode == "finders":
            # Original renderer uses 8 pixels/module and four quiet modules.
            for r, c in [(32, 32), (32, w - 88), (h - 88, 32)]:
                region = rgb[r : r + 56, c : c + 56]
                region[mask[r : r + 56, c : c + 56]] = accent
    # Verify that no foreground or background pixels were added or removed.
    assert np.array_equal(np.any(rgb != bg, axis=2), mask)
    return rgb


def preview(out):
    """Create harmless examples to inspect the seven genuine RGB palettes."""
    import qrcode

    q = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, border=0)
    q.add_data("QUISHING COLOR TEST - INERT TEXT")
    q.make(fit=True)
    grid = np.asarray(q.get_matrix(), dtype=np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    n = len(grid)
    assert n == 17 + 4 * q.version
    for i, palette in enumerate(NAMES, 1):
        rgb = render_rgb(grid, i, palette)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        assert rgb.ndim == 3 and rgb.shape[-1] == 3 and gray.ndim == 2
        assert np.any(rgb[:, :, 0] != rgb[:, :, 1])
        file = out / f"{i:02d}_{palette}.png"
        if not cv.imwrite(str(file), cv.cvtColor(rgb, cv.COLOR_RGB2BGR)):
            raise OSError(f"Cannot write {file}")
    print(f"Saved {len(NAMES)} inert RGB examples to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "output" / "previews")
    preview(p.parse_args().out)
