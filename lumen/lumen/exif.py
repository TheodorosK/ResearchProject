"""Camera settings as evidence (roadmap milestone 5): a long exposure suggests motion blur, a fast
shutter frozen action, a wide lens isolation and space, a long lens a compressed portrait, a late hour
a nocturnal mood. These only ever nudge a search that already asks for the matching thing, by a
small bounded amount, and photos without the setting are simply unaffected.
"""
import threading
import time
from datetime import datetime

import numpy as np

from . import db
from .vectors import index

LONG_EXPOSURE = 1 / 15       # seconds: slower than this
FAST_SHUTTER = 1 / 1000      # faster than this
WIDE_MM, TELE_MM = 35, 85    # 35 mm-equivalent focal lengths
BONUS = 0.2                  # z-score units: a tie-breaker, smaller than any slot or feeling weight

FLAGS = {
    "long_exposure": "Long exposure", "fast_shutter": "Fast shutter", "wide": "Wide lens",
    "telephoto": "Long lens", "late_night": "Late at night",
}
# Which slot a camera setting backs up: (family, label) of intent/signals -> flag.
SUPPORTS = {
    ("motion", "blur"): "long_exposure", ("motion", "dynamic"): "fast_shutter",
    ("framing", "solo_subject"): "wide", ("framing", "negative_space"): "wide", ("framing", "empty_scene"): "wide",
    ("style", "environmental_portrait"): "telephoto", ("mood", "night"): "late_night", ("style", "night_noir"): "late_night",
}
FEELING_SUPPORTS = {"melancholy": "late_night", "fear": "late_night"}   # nocturnal solitude

_cache = {"key": None, "checked": 0.0}
_lock = threading.Lock()


def _late(ts):
    if ts is None:
        return False
    t = datetime.fromtimestamp(ts)
    return t.hour >= 22 or t.hour < 4 or (t.hour == 4 and t.minute <= 30)


def flags_of(row):
    """Flags for one photo row (exposure, focal35, taken_at, date_source)."""
    out = []
    e, f = row["exposure"], row["focal35"]
    if e and e > LONG_EXPOSURE:
        out.append("long_exposure")
    if e and e < FAST_SHUTTER:
        out.append("fast_shutter")
    if f and f <= WIDE_MM:
        out.append("wide")
    if f and f >= TELE_MM:
        out.append("telephoto")
    if row["date_source"] == "camera" and _late(row["taken_at"]):
        out.append("late_night")
    return out


def _arrays():
    """{flag: bool array aligned with the index snapshot}; refreshed when the index changes, or every
    few seconds when new camera settings may have been read."""
    with _lock:
        if _cache["key"] == index.version and time.time() - _cache["checked"] < 5:
            return _cache["arrays"]
        ids, _ = index.snapshot()
        key = (index.version, len(ids))
        rows = {r["id"]: r for r in db.q("SELECT id, exposure, focal35, taken_at, date_source FROM photos "
                                          "WHERE status='ready' AND (exposure IS NOT NULL OR focal35 IS NOT NULL "
                                          "OR date_source='camera')")}
        arrays = {f: np.zeros(len(ids), dtype=bool) for f in FLAGS}
        for k, pid in enumerate(ids.tolist()):
            r = rows.get(int(pid))
            if r:
                for f in flags_of(r):
                    arrays[f][k] = True
        _cache.update(key=index.version, checked=time.time(), arrays=arrays, ids=ids, n=key)
        return arrays


def bonus(ids, slot_labels, feelings=()):
    """(bonus array, {photo index: [reason]}) for camera settings that back up a search's slots."""
    flags = {SUPPORTS[(fam, lab)] for fam, lab, _ in slot_labels if (fam, lab) in SUPPORTS}
    flags |= {FEELING_SUPPORTS[f] for f in feelings if f in FEELING_SUPPORTS}
    if not flags:
        return None, set()
    arrays = _arrays()
    if len(_cache["ids"]) != len(ids):
        return None, set()
    total = np.zeros(len(ids))
    for f in flags:
        total += BONUS * arrays[f]
    return total, flags


def describe(row):
    """'35 mm · f/2.8 · 1/60 s · ISO 400' for a photo row, or None."""
    parts = []
    if row["focal35"]:
        parts.append(f"{row['focal35']:.0f} mm")
    if row["fnumber"]:
        parts.append(f"f/{row['fnumber']:.1f}".replace(".0", ""))
    e = row["exposure"]
    if e:
        parts.append(f"1/{round(1 / e)} s" if e < 0.5 else f"{e:.1f} s".replace(".0 s", " s"))
    if row["iso"]:
        parts.append(f"ISO {row['iso']}")
    return " · ".join(parts) or None


def tags(row):
    return [f"exif:{f}" for f in flags_of(row)]
