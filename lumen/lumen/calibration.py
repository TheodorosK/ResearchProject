"""Personal calibration of feelings (roadmap milestone 7.1).

What "melancholy" looks like was learned from EmoSet; what it looks like to you shows in the
results you approve. A 👍 on a result of a search that names a feeling (and a favourite, a 4-5 star
rating or adding the photo to a collection from such a search, which the app records as a 👍) is an
approval for that feeling; a 👎 a rejection. Each feeling's prototype moves toward your approved photos:

    v_personal = normalize((1 - beta) * v_emoset + beta * v_you)
    beta = min(0.05 * approvals, 0.20)

where v_you is the mean of the approved photos minus the library's mean (minus half the rejected
photos' mean, when there are any). Nothing is stored but your 👍/👎, so a reset only records the
moment after which approvals count again.
"""
import threading
import time

import numpy as np

from . import db
from .vectors import index

STEP = 0.05          # weight each approval adds
MAX_DRIFT = 0.20     # the personal part never weighs more than this

_cache = {"key": None}
_lock = threading.Lock()


def _reset_at() -> float:
    try:
        return float(db.get_setting("calibration_reset_at", "0") or 0)
    except ValueError:
        return 0.0


def _state():
    """{feeling: {"approved": n, "rejected": n, "beta": b, "vector": unit or None}}, cached."""
    from . import feelings

    with _lock:
        since = _reset_at()
        stat = db.one("SELECT COUNT(*) n, MAX(at) m FROM search_feedback WHERE at > ?", (since,))
        key = (index.version, stat["n"], stat["m"], since)
        if _cache["key"] == key:
            return _cache["data"]
        ids, mat = index.snapshot()
        pos = {int(i): k for k, i in enumerate(ids)}
        votes = {}
        for r in db.q("SELECT photo_id, query, verdict FROM search_feedback WHERE at > ?", (since,)):
            k = pos.get(int(r["photo_id"]))
            if k is None:
                continue
            for f, _ in feelings.found(r["query"]):
                votes.setdefault(f, ([], []))[0 if r["verdict"] > 0 else 1].append(k)
        mu = mat.mean(0) if len(ids) else None
        data = {}
        for f, (up, down) in votes.items():
            vec = None
            if up and mu is not None:
                v = mat[up].mean(0) - mu
                if down:
                    v = v - 0.5 * (mat[down].mean(0) - mu)
                n = np.linalg.norm(v)
                vec = (v / n).astype(np.float32) if n > 1e-6 else None
            data[f] = {"approved": len(up), "rejected": len(down), "beta": min(STEP * len(up), MAX_DRIFT), "vector": vec}
        _cache.update(key=key, data=data)
        return data


def personalise(feeling: str, base):
    """The feeling's prototype with your approvals mixed in (or `base` unchanged)."""
    st = _state().get(feeling)
    if base is None or not st or st["vector"] is None or len(st["vector"]) != len(base):
        return base
    v = (1 - st["beta"]) * base + st["beta"] * st["vector"]
    return v / (np.linalg.norm(v) or 1.0)


def status():
    """[{feeling, approved, rejected, drift %}] for the settings page, most approved first."""
    rows = [{"feeling": f, "approved": s["approved"], "rejected": s["rejected"], "drift": round(s["beta"] * 100)}
            for f, s in _state().items()]
    return sorted(rows, key=lambda r: (-r["approved"], r["feeling"]))


def reset():
    db.set_setting("calibration_reset_at", str(time.time()))
    _cache["key"] = None
