"""Draw Lumen's app icon (the brand mark: a rounded square in the brand gradient with a white ring)
and save it as icon.png, icon.ico (Windows) and icon.icns (macOS) next to this file.

    python packaging/make_icon.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
STOPS = [(0.0, (0xFF, 0xB4, 0x54)), (0.5, (0xFF, 0x6F, 0x91)), (1.0, (0x7C, 0x9C, 0xFF))]


def gradient(n):
    # 120deg CSS gradient: along the direction (sin 120, -cos 120) = (0.87, 0.5)
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    t = np.clip((0.866 * x + 0.5 * y) / 1.366, 0, 1)
    out = np.zeros((n, n, 3))
    for (t0, c0), (t1, c1) in zip(STOPS, STOPS[1:]):
        m = (t >= t0) & (t <= t1)
        f = ((t - t0) / (t1 - t0))[m][:, None]
        out[m] = (1 - f) * np.array(c0) + f * np.array(c1)
    return Image.fromarray(out.astype(np.uint8))


def icon(size=1024):
    big = size * 4                      # draw large, then shrink, for smooth edges
    g = gradient(big).convert("RGBA")
    mask = Image.new("L", (big, big), 0)
    pad = int(big * 0.08)
    ImageDraw.Draw(mask).rounded_rectangle((pad, pad, big - pad, big - pad), radius=int(big * 0.24), fill=255)
    g.putalpha(mask)
    d = ImageDraw.Draw(g)
    r_out, w = big * 0.22, big * 0.085
    c = big / 2
    d.ellipse((c - r_out, c - r_out, c + r_out, c + r_out), outline=(255, 255, 255, 255), width=int(w))
    return g.resize((size, size), Image.LANCZOS)


if __name__ == "__main__":
    im = icon()
    im.save(HERE / "icon.png")
    im.save(HERE / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    im.save(HERE / "icon.icns")
    print("wrote", [p.name for p in HERE.glob("icon.*")])
