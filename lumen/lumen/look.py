"""Colour harmony and negative space, measured on the pixels (roadmap milestone 9.1).

Deterministic and cheap (a few milliseconds on a preview), stored per photo at indexing time:
- monochrome: almost no colour (black and white, sepia, toned prints);
- high_contrast_bw: monochrome with deep blacks and bright whites;
- muted_tones: some colour, but soft and desaturated;
- vibrant: strong, saturated colour over much of the frame;
- complementary: two strong colour families on opposite sides of the colour wheel (teal and orange,
  blue and yellow, red and green);
- heavy_negative_space: at least 40% of the frame is plain, empty area (sky, snow, a bare wall) measured
  in 8x8-pixel blocks of a 96 px copy; on 300 everyday photos this picks out about the top 1-2%.
Searches that ask for these ("black and white", "muted", "negative space") get a bounded boost.
"""
import threading
import time

import numpy as np
from PIL import Image

from . import db
from .vectors import index

LABELS = ("monochrome", "high_contrast_bw", "muted_tones", "vibrant", "complementary", "heavy_negative_space")
WORDS = {"monochrome": "black and white", "high_contrast_bw": "high-contrast black and white",
         "muted_tones": "muted colours", "vibrant": "vibrant colour", "complementary": "complementary colours",
         "heavy_negative_space": "a plain, open frame"}
FAMILY = {"heavy_negative_space": "comp"}          # the rest are written as color:<label>
BONUS = {"monochrome": 0.6, "high_contrast_bw": 0.5}
DEFAULT_BONUS = 0.35                                # z-score units, like the other slot boosts
NEGATIVE_SPACE = 0.40     # share of plain 8x8 blocks; the spec's 65% is never reached by real photos this way


def measure(im: Image.Image) -> str:
    """Comma-separated labels for one preview-sized image ('' when none apply)."""
    small = im.convert("RGB").resize((96, 96))
    hsv = np.asarray(small.convert("HSV"), dtype=np.float32) / 255.0
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Saturation means little in near-black pixels; judge colour where there's light.
    lit = v > 0.15
    sat = s[lit] if lit.mean() > 0.05 else s.ravel()
    chroma = s * v                                   # how much colour a pixel visibly carries
    out = []
    # Black and white allows a toned print, not a colourful subject on a white background.
    grey = float(np.percentile(chroma, 99.5)) < 0.12 and float((chroma > 0.15).mean()) < 0.003 and float(sat.mean()) < 0.12
    # A toned print (sepia, cyanotype): one hue throughout, gently coloured.
    tinted = s > 0.06
    if tinted.mean() > 0.3:
        ang = h[tinted] * 2 * np.pi
        one_hue = float(np.hypot(np.cos(ang).mean(), np.sin(ang).mean())) > 0.95
    else:
        one_hue = False
    toned = one_hue and float(np.percentile(chroma, 99.5)) < 0.2 and float(sat.mean()) < 0.35
    mono = grey or toned
    if mono:
        out.append("monochrome")
        lum = np.asarray(small.convert("L"), dtype=np.float32)
        lo, hi = np.percentile(lum, (5, 95))
        if hi - lo >= 170 and (lum < 40).mean() >= 0.08 and (lum > 215).mean() >= 0.05:
            out.append("high_contrast_bw")
    else:
        if float(sat.mean()) < 0.22 and float(np.percentile(sat, 90)) < 0.38:
            out.append("muted_tones")
        strong = (s > 0.45) & (v > 0.3)
        if strong.mean() >= 0.35:
            out.append("vibrant")
        colourful = (s > 0.3) & (v > 0.2)
        if colourful.mean() >= 0.3:
            bins = np.bincount((h[colourful] * 12).astype(int) % 12, minlength=12).astype(float)
            bins /= bins.sum()
            smooth = bins + 0.5 * (np.roll(bins, 1) + np.roll(bins, -1))       # a hue family spans neighbours
            a = int(np.argmax(smooth))
            opp = [(a + 5) % 12, (a + 6) % 12, (a + 7) % 12]
            b = max(opp, key=lambda k: smooth[k])
            if smooth[a] >= 0.35 and smooth[b] >= 0.25:
                out.append("complementary")
    if _empty_share(small) >= NEGATIVE_SPACE:
        out.append("heavy_negative_space")
    return ",".join(out)


def _empty_share(im: Image.Image) -> float:
    """Share of the frame in plain blocks: little texture, and the same tone as their neighbours."""
    a = np.asarray(im.convert("L").resize((96, 96)), dtype=np.float32)
    blocks = a.reshape(12, 8, 12, 8).swapaxes(1, 2)          # 12x12 blocks of 8x8 pixels
    texture = blocks.std(axis=(2, 3))
    mean = blocks.mean(axis=(2, 3))
    # neighbour difference: an even sky or wall changes slowly from block to block
    pad = np.pad(mean, 1, mode="edge")
    step = np.max(np.stack([np.abs(mean - pad[1:-1, :-2]), np.abs(mean - pad[1:-1, 2:]),
                            np.abs(mean - pad[:-2, 1:-1]), np.abs(mean - pad[2:, 1:-1])]), axis=0)
    plain = (texture < 7) & (step < 10)
    return float(plain.mean())


def labels_of(value):
    return [x for x in (value or "").split(",") if x]


def tags(value):
    """Keyword tags for one photo's stored labels: 'color:monochrome', 'comp:heavy_negative_space'."""
    return [f"{FAMILY.get(x, 'color')}:{x}" for x in labels_of(value)]


_cache = {"key": None, "checked": 0.0}
_lock = threading.Lock()


def _arrays():
    """{label: bool array aligned with the index snapshot}, refreshed when the index changes or every
    few seconds while photos are still being measured."""
    with _lock:
        ids, _ = index.snapshot()
        if _cache["key"] == (index.version, len(ids)) and time.time() - _cache["checked"] < 5:
            return _cache["arrays"]
        rows = dict(db.q("SELECT id, look FROM photos WHERE status='ready' AND look IS NOT NULL AND look != ''"))
        arrays = {lab: np.zeros(len(ids), dtype=bool) for lab in LABELS}
        for k, pid in enumerate(ids.tolist()):
            for lab in labels_of(rows.get(int(pid))):
                if lab in arrays:
                    arrays[lab][k] = True
        _cache.update(key=(index.version, len(ids)), checked=time.time(), arrays=arrays)
        return arrays


# Slots of a search that a measured label backs up, besides the label's own words.
SUPPORTS = {("framing", "negative_space"): "heavy_negative_space", ("style", "fine_art_minimalist"): "heavy_negative_space",
            ("style", "night_noir"): "high_contrast_bw"}


def wanted(slots):
    """The labels a parsed search asks for."""
    if not slots:
        return []
    out = list(slots.get("look") or [])
    for fam in ("framing", "style"):
        for lab in slots.get(fam) or []:
            x = SUPPORTS.get((fam, lab))
            if x and x not in out:
                out.append(x)
    return out


def bonus(ids, labels):
    """(bonus array or None, set of labels applied)."""
    if not labels:
        return None, set()
    arrays = _arrays()
    if not arrays or len(next(iter(arrays.values()))) != len(ids):
        return None, set()
    total = np.zeros(len(ids))
    for lab in labels:
        total += BONUS.get(lab, DEFAULT_BONUS) * arrays[lab]
    return total, set(labels)
