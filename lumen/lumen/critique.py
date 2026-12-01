"""A photo critique with concrete fixes (roadmap milestone 15), measured, not guessed.

- Exposure: blown highlights and crushed shadows, unless the photo is meant to be dark or a
  silhouette (its low-key / silhouette / night signals stand out).
- Alignment: a horizon or vertical that is 1.2-4.5 degrees off (a small, probably unintended tilt),
  with the exact angle to straighten by.
- Shake: a shutter slower than 1/(35 mm focal length) together with a soft photo, unless motion blur
  is what the photo is about.
- Edges: bright spots or a cut-off face touching the outer 4% of the frame, with a crop box that
  removes them.

Each check gives a status (good / check / fix), a sentence, and where it helps a concrete edit:
{"straighten": degrees} or {"crop": [x, y, w, h]} in fractions of the photo. Results are kept in the
database per photo and recomputed when the critique logic changes (VERSION).
"""
import json

import numpy as np
from PIL import Image

from . import db, signals

VERSION = 2
TILT_MIN, TILT_MAX = 1.2, 4.5          # degrees: smaller is noise, larger is a deliberate angle
AGREEMENT = 0.6                        # share of line length that must agree on the angle
STRONG_AGREEMENT = 0.85                # ... for it to be called a fix rather than a check
CLIP_HIGH, CLIP_LOW = 0.04, 0.10       # share of the frame blown out / crushed before it's worth a word
EDGE = 0.04                            # the outer margin that counts as "the edge"
SOFT_SHARPNESS = 4.0                   # log1p(Laplacian variance) of the preview below which a photo is soft


def _tilt(gray):
    """Angle (degrees, positive = rotate counter-clockwise to fix) of the dominant near-horizontal or
    near-vertical straight lines, or None if there are no clear long lines."""
    import cv2

    g = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(g, 60, 160)
    h, w = gray.shape
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=60, minLineLength=int(0.25 * min(h, w)), maxLineGap=6)
    if lines is None:
        return None
    angles, weights = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):    # (N, 1, 4) or (N, 4) by OpenCV version
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        a = (a + 90) % 180 - 90                        # -90..90
        if abs(a) <= 10:                               # near horizontal
            dev = a
        elif abs(abs(a) - 90) <= 10:                   # near vertical
            dev = a - 90 if a > 0 else a + 90
        else:
            continue
        angles.append(dev)
        weights.append(np.hypot(x2 - x1, y2 - y1))
    # Several long lines, or one line spanning most of the frame (a clear horizon).
    if sum(weights) < 1.0 * min(h, w) or (len(angles) < 3 and max(weights) < 0.6 * max(h, w)):
        return None
    angles, weights = np.array(angles), np.array(weights)
    # the weighted median of the deviations
    order = np.argsort(angles)
    cum = np.cumsum(weights[order])
    med = float(angles[order][np.searchsorted(cum, cum[-1] / 2)])
    # Only trust it when most of the line length agrees (within 0.75 degrees): a real horizon or real
    # verticals line up; ropes, roofs and diagonal shapes scatter.
    agree = weights[np.abs(angles - med) <= 0.75].sum() / weights.sum()
    if agree < AGREEMENT:
        return None
    _tilt.agreement = float(agree)
    return med


def _edge_distraction(arr):
    """(fraction of edge pixels much brighter than the photo, which sides) on the outer margin."""
    lum = arr.mean(axis=2)
    h, w = lum.shape
    m = max(2, int(EDGE * min(h, w)))
    thr = max(235, np.percentile(lum, 99))
    sides = {"top": lum[:m], "bottom": lum[-m:], "left": lum[:, :m], "right": lum[:, -m:]}
    inner = lum[m:-m, m:-m]
    hot = {k: float((v >= thr).mean()) for k, v in sides.items()}
    inner_hot = float((inner >= thr).mean())
    return {k: v for k, v in hot.items() if v > 0.08 and v > 4 * inner_hot}


def _crop_without(sides, faces_cut):
    x0 = y0 = 0.0
    x1 = y1 = 1.0
    for s in set(sides) | set(faces_cut):
        if s == "left":
            x0 = 2 * EDGE
        if s == "right":
            x1 = 1 - 2 * EDGE
        if s == "top":
            y0 = 2 * EDGE
        if s == "bottom":
            y1 = 1 - 2 * EDGE
    return [round(x0, 3), round(y0, 3), round(x1 - x0, 3), round(y1 - y0, 3)]


def analyse(arr, meta, sig=None, faces=()):
    """The critique of one photo. arr: RGB uint8 array (a preview is enough). meta: photo row fields
    (exposure, focal35, sharpness). sig: its signals (signals.of_photo) or None. faces: face boxes."""
    import cv2

    sig = sig or {}
    mood, comp, motion = sig.get("mood", {}), sig.get("comp", {}), sig.get("motion", {})
    out = []
    lum = arr.astype(np.float32).mean(axis=2)
    high, low = float((lum >= 250).mean()), float((lum <= 5).mean())
    dark_on_purpose = max(mood.get("low_key", 0), mood.get("night", 0), comp.get("silhouette", 0)) >= 2.0
    if high > CLIP_HIGH:
        out.append({"check": "exposure", "status": "fix" if high > 3 * CLIP_HIGH else "check",
                    "text": f"{high * 100:.0f}% of the photo is blown out to pure white.",
                    "advice": "Lower the exposure or highlights; next time expose for the brightest part you care about."})
    if low > CLIP_LOW and not dark_on_purpose:
        out.append({"check": "exposure", "status": "check",
                    "text": f"{low * 100:.0f}% of the photo is crushed to pure black.",
                    "advice": "Lift the shadows if detail there matters; leave them if the darkness is the point."})
    if not any(c["check"] == "exposure" for c in out):
        out.append({"check": "exposure", "status": "good", "text": "No large areas lost to pure white or black."})

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    tilt = _tilt(gray)
    if tilt is not None and TILT_MIN <= abs(tilt) <= TILT_MAX:
        # tilt < 0: the picture leans anticlockwise and needs turning clockwise. "straighten" is the
        # rotation that fixes it, in degrees clockwise (negative = anticlockwise), as CSS rotate() uses.
        lean = "anticlockwise" if tilt < 0 else "clockwise"
        turn = "clockwise" if tilt < 0 else "anticlockwise"
        # Firm when the lines agree almost entirely; a gentler "check" when perspective or a deliberate
        # angle could explain it (on 300 Flickr photos, 3% were flagged, about half of them real tilts).
        out.append({"check": "alignment", "status": "fix" if getattr(_tilt, "agreement", 0) >= STRONG_AGREEMENT else "check",
                    "text": f"The horizon or verticals lean {abs(tilt):.1f}° {lean}.",
                    "advice": f"Rotate {abs(tilt):.1f}° {turn} to straighten.", "edit": {"straighten": round(-tilt, 1)}})
    else:
        out.append({"check": "alignment", "status": "good",
                    "text": "Lines are level." if tilt is not None else "No strong straight lines to judge by."})

    e, f, sharp = meta.get("exposure"), meta.get("focal35"), meta.get("sharpness")
    blur_meant = motion.get("blur", 0) >= 2.0
    soft = sharp is not None and np.log1p(sharp) < SOFT_SHARPNESS
    if e and f and e > 1 / max(f, 1) and soft and not blur_meant:
        out.append({"check": "sharpness", "status": "fix",
                    "text": f"Soft, and 1/{round(1 / e)} s is slower than 1/{round(f)} s for a {f:.0f} mm lens: likely camera shake.",
                    "advice": f"Use 1/{int(2 * f)} s or faster at this focal length, or stabilisation."})
    elif soft and not blur_meant:
        out.append({"check": "sharpness", "status": "check", "text": "The photo looks soft overall.",
                    "advice": "Check focus; if the softness is a choice, ignore this."})
    else:
        out.append({"check": "sharpness", "status": "good",
                    "text": "Motion blur looks intentional." if blur_meant else "Sharp enough."})

    sides = _edge_distraction(arr)
    cut = []
    for fx, fy, fw, fh in faces:
        if fw < 0.04:
            continue
        if fx <= EDGE * 0.5:
            cut.append("left")
        if fx + fw >= 1 - EDGE * 0.5:
            cut.append("right")
        if fy <= EDGE * 0.5:
            cut.append("top")
        if fy + fh >= 1 - EDGE * 0.5:
            cut.append("bottom")
    if sides or cut:
        what = []
        if sides:
            what.append(f"bright spots on the {' and '.join(sorted(sides))} edge")
        if cut:
            what.append(f"a face cut off at the {' and '.join(sorted(set(cut)))}")
        out.append({"check": "edges", "status": "check", "text": f"Distracting edges: {'; '.join(what)}.",
                    "advice": "A tighter crop removes them.", "edit": {"crop": _crop_without(sides, cut)}})
    else:
        out.append({"check": "edges", "status": "good", "text": "The edges are clean."})
    return out


def of_photo(photo_id):
    """The cached critique of a photo, computing it from the preview if needed."""
    from .indexer import preview_path

    row = db.one("SELECT critique, critique_v, exposure, focal35, sharpness FROM photos WHERE id=?", (photo_id,))
    if row is None:
        return None
    if row["critique"] and row["critique_v"] == VERSION:
        return json.loads(row["critique"])
    try:
        with Image.open(preview_path(photo_id)) as im:
            arr = np.asarray(im.convert("RGB"))
    except OSError:
        return None
    faces = [(r["x"], r["y"], r["w"], r["h"]) for r in db.q("SELECT x, y, w, h FROM faces WHERE photo_id=? AND kind='person'", (photo_id,))]
    result = analyse(arr, dict(row), signals.of_photo(photo_id), faces)
    with db.tx() as c:
        c.execute("UPDATE photos SET critique=?, critique_v=? WHERE id=?", (json.dumps(result), VERSION, photo_id))
    return result
