"""How good does each photo look? A blend of the image model's taste and measured sharpness/exposure.

The aesthetic half is zero-shot: we compare every photo's embedding with descriptions of great
photos versus poor ones (the CLIP-IQA idea), so it needs no extra model and works with any of
Lumen's models. The technical half is measured on the preview while indexing.
"""
import threading

import numpy as np
from PIL import Image

from . import db, embedder
from .vectors import index

GOOD = [
    "a beautiful, stunning photograph",
    "an award-winning photo with great composition",
    "a sharp, well exposed, professional photo",
    "a moody, cinematic fine art photograph",
]
BAD = [
    "a blurry, out of focus photo",
    "a badly composed, boring snapshot",
    "a dark, noisy, low quality photo",
]
AESTHETIC_WEIGHT, SHARPNESS_WEIGHT = 0.65, 0.35
# The faces in a photo (facecheck.py): closed eyes on a main face count against it, a sharp face for
# it, and a smile a little. Main faces are those at least this share as wide as the widest in the
# photo, and not tiny in the frame.
EYES_WEIGHT, FACE_SHARP_WEIGHT, SMILE_WEIGHT = 1.5, 0.4, 0.3
MAIN_FACE_SHARE, MIN_MAIN_FACE = 0.6, 0.04
TASTE_WEIGHT = 0.4          # how much your favourites shape the score, once there are enough

_cache = {"key": None, "data": None}
_lock = threading.Lock()


def measure(im: Image.Image) -> dict:
    """Technical measurements on a preview-sized image."""
    a = np.asarray(im.convert("L"), dtype=np.float32)
    # Focus is judged on a contrast-stretched copy, so dark low-key or night photos aren't
    # mistaken for blurry ones just because their detail is dim.
    lo, hi = np.percentile(a, (1, 99.5))
    s = np.clip((a - lo) * (255.0 / max(hi - lo, 16.0)), 0, 255)
    lap = s[:-2, 1:-1] + s[2:, 1:-1] + s[1:-1, :-2] + s[1:-1, 2:] - 4 * s[1:-1, 1:-1]
    from .colors import palette
    from .look import measure as look

    return {
        "palette": palette(im),
        "look": look(im),
        "sharpness": _focus(lap),
        "brightness": float(a.mean()),
        "hi_clip": float((a >= 250).mean()),
        "lo_clip": float((a <= 5).mean()),
    }


def _focus(lap, grid=4, top=3):
    """Sharpness of the in-focus part: Laplacian variance of the sharpest few tiles of a 4x4 grid.
    A portrait with a soft background is still sharp; a busy texture doesn't win by being busy."""
    h, w = lap.shape
    if h < grid or w < grid:
        return float(lap.var()) if lap.size else 0.0
    tiles = [lap[r * h // grid:(r + 1) * h // grid, c * w // grid:(c + 1) * w // grid].var()
             for r in range(grid) for c in range(grid)]
    return float(np.mean(sorted(tiles)[-top:]))


def _robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826
    return (x - med) / max(mad, 1e-6)


RECHECK_SECONDS = 3.0      # how often a search may look for changes that affect the scores


def invalidate():
    """Something that affects best-shot scores changed (marks, faces, likes): look again on next use."""
    _cache["checked"] = 0.0


def scores():
    """{photo_id: (quality_z, percentile 0-100)} for every indexed photo; cached until the library changes."""
    import time

    with _lock:
        if _cache.get("data") is not None and _cache.get("version") == index.version \
                and time.time() - _cache.get("checked", 0.0) < RECHECK_SECONDS:
            return _cache["data"]
        _cache["checked"], _cache["version"] = time.time(), index.version
        key = (index.version, embedder.get().key, db.one("SELECT SUM(meta_v) s FROM photos")["s"],
               tuple(db.one("SELECT SUM(favorite), SUM(rating) FROM photos")),
               tuple(db.one("SELECT COUNT(*), MAX(at) FROM search_feedback")),
               tuple(db.one("SELECT COUNT(*), MAX(added_at) FROM collection_items")),
               tuple(db.one("SELECT COUNT(*), SUM(fq_v), SUM(expr_probs IS NOT NULL) FROM faces")))
        if _cache["key"] == key:
            return _cache["data"]
        ids, mat = index.snapshot()
        if not len(ids):
            return {}
        try:
            direction = embedder.embed_queries(GOOD).mean(0) - embedder.embed_queries(BAD).mean(0)
            aes = np.clip(_robust_z(mat @ direction), -3, 3)
        except embedder.ModelUnavailable:
            aes = None                                   # until the model loads: sharpness and faces only
        degraded = aes is None
        if degraded:
            aes = np.zeros(len(ids))
        tech = {r["id"]: r for r in db.q("SELECT id, sharpness, hi_clip, lo_clip FROM photos WHERE sharpness IS NOT NULL")}
        sharp = np.array([np.log1p(tech[i]["sharpness"]) if i in tech else np.nan for i in ids.tolist()])
        have = ~np.isnan(sharp)
        sharp_z = np.zeros(len(ids))
        if have.sum() > 2:
            sharp_z[have] = np.clip(_robust_z(sharp[have]), -3, 2)
        # Softness the image model likes is a choice (multiple exposures, motion, defocus, haze), so
        # it costs less the better the photo looks; a blurry snapshot still pays in full.
        soft = sharp_z < 0
        sharp_z[soft] *= 1 - np.clip(aes[soft], 0, 2) / 2
        # Blown-out highlights hurt. Deep shadows don't: low-key, silhouette and night photos are
        # deliberately mostly black.
        penalty = np.array([2 * max(0.0, (tech[i]["hi_clip"] or 0) - 0.15) if i in tech else 0.0
                            for i in ids.tolist()])
        q = AESTHETIC_WEIGHT * aes + SHARPNESS_WEIGHT * sharp_z - 4 * penalty + face_term(ids)
        taste = _taste(ids, mat)
        if taste is not None:
            q = (1 - TASTE_WEIGHT) * q + TASTE_WEIGHT * taste
        order = q.argsort().argsort()
        pct = np.round(100 * order / max(len(q) - 1, 1)).astype(int)
        data = {int(i): (float(qq), int(pp)) for i, qq, pp in zip(ids, q, pct)}
        _cache.update(key=None if degraded else key, data=data)
        return data


def face_detail(photo_ids=None):
    """{photo_id: {"closed": min eye openness of main faces or None, "sharp_z": mean face sharpness z or
    None, "smile": max happiness}} for photos with people."""
    from . import faces as faces_mod, facecheck

    rows = db.q("SELECT photo_id, w, sharp, eyes, expr_probs FROM faces WHERE kind='person'")
    by_photo = {}
    for r in rows:
        by_photo.setdefault(r["photo_id"], []).append(r)
    out = {}
    for pid, fs in by_photo.items():
        widest = max(f["w"] or 0 for f in fs)
        main = [f for f in fs if (f["w"] or 0) >= max(MAIN_FACE_SHARE * widest, MIN_MAIN_FACE)]
        if not main:
            continue
        eyes = [f["eyes"] for f in main if f["eyes"] is not None]
        sharp = [f["sharp"] for f in main if f["sharp"] is not None]
        out[pid] = {
            "eyes": min(eyes) if eyes else None,
            "sharp_z": float(np.mean(facecheck.sharpness_z(sharp))) if sharp else None,
            "smile": max(faces_mod.probability(f["expr_probs"], "happiness") for f in main),
        }
    return out


def face_term(ids):
    """Best-shot points from the faces in each photo (0 for photos without people)."""
    from . import facecheck

    detail = face_detail()
    out = np.zeros(len(ids))
    for k, pid in enumerate(ids.tolist()):
        d = detail.get(int(pid))
        if not d:
            continue
        if d["eyes"] is not None and d["eyes"] < facecheck.EYES_CLOSED:
            out[k] -= EYES_WEIGHT * (facecheck.EYES_CLOSED - d["eyes"]) / facecheck.EYES_CLOSED
        if d["sharp_z"] is not None:
            out[k] += FACE_SHARP_WEIGHT * np.clip(d["sharp_z"], -2, 1.5)
        out[k] += SMILE_WEIGHT * np.clip(d["smile"] - 0.3, 0, 0.7)
    return out


def _taste(ids, mat):
    """Your taste, learned from what you favourite, rate, collect and 👍 (see taste.py)."""
    from . import taste

    return taste.scores(ids, mat)


_bonus = {"data": None, "ids": None, "arr": None}


def bonus(ids, weight=0.3):
    """Small ranking nudge (in z-score units) towards better-looking photos."""
    s = scores()
    if _bonus["data"] is not s or _bonus["ids"] is not ids:
        _bonus.update(data=s, ids=ids, arr=np.clip(np.array([s.get(int(i), (0.0, 50))[0] for i in ids]), -2, 2))
    return weight * _bonus["arr"]


def best(limit=24, min_gap=0.92):
    """The library's best-looking photos, skipping near-repeats of ones already picked."""
    s = scores()
    if not s:
        return []
    ids, mat = index.snapshot()
    pos = {int(i): k for k, i in enumerate(ids)}
    picked, vecs = [], []
    for pid, _ in sorted(s.items(), key=lambda kv: -kv[1][0]):
        k = pos.get(pid)
        if k is None:
            continue
        v = mat[k]
        if vecs and max(float(v @ w) for w in vecs) >= min_gap:
            continue
        picked.append(pid)
        vecs.append(v)
        if len(picked) >= limit:
            break
    return picked


def sort_by_quality(ids):
    s = scores()
    return sorted(ids, key=lambda i: -s.get(i, (0.0, 50))[0])
