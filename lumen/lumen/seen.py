"""Your corrections to 'What Lumen sees': tags you removed or added, and captions you rewrote.

A correction does three things:
  1. the photo shows what you said (a removed tag is gone, an added tag is there, your caption replaces
     Lumen's);
  2. search believes you: a photo you tagged "church" rises for "church", one you said isn't a church
     sinks;
  3. Lumen learns from it. Each of Lumen's own tags moves towards the photos you confirmed and away
     from those you corrected (at most LEARN_MAX of the way), so other photos are tagged better too;
     a tag of your own, once given to MIN_EXAMPLES photos, is suggested on photos that look like them.

Style labels ('style:still_life') can be removed too: the style spectrum then leaves them out.
"""
import re
import threading
import time

import numpy as np

from . import db
from .vectors import index

LEARN_STEP = 0.15          # how far one example moves a tag (of its length), before the cap
LEARN_MAX = 0.6
MIN_EXAMPLES = 3           # photos you gave a tag of your own before Lumen suggests it elsewhere
OWN_Z = 3.5                # how clearly a photo must look like your examples to be suggested
SEARCH_YES, SEARCH_NO = 2.0, -4.0

_lock = threading.Lock()
_cache = {"key": None}


def norm(tag: str) -> str:
    return " ".join((tag or "").strip().lower().split())[:60]


def version():
    r = db.one("SELECT COUNT(*) n, MAX(at) m FROM seen_fixes")
    c = db.one("SELECT COUNT(*) n, MAX(at) m FROM seen_captions")
    return (r["n"], r["m"], c["n"], c["m"])


def fixes(photo_id: int) -> dict:
    """{tag: +1 or -1} for one photo."""
    return {r["tag"]: r["verdict"] for r in db.q("SELECT tag, verdict FROM seen_fixes WHERE photo_id=?", (photo_id,))}


def caption(photo_id: int):
    r = db.one("SELECT text FROM seen_captions WHERE photo_id=?", (photo_id,))
    return r["text"] if r else None


def set_fix(photo_id: int, tag: str, verdict: int):
    """+1: the photo shows this; -1: it doesn't; 0: forget what I said."""
    t = norm(tag)
    if not t:
        raise ValueError("empty tag")
    with db.tx() as c:
        if verdict == 0:
            c.execute("DELETE FROM seen_fixes WHERE photo_id=? AND tag=?", (photo_id, t))
        else:
            c.execute("INSERT OR REPLACE INTO seen_fixes(photo_id, tag, verdict, at) VALUES(?,?,?,?)",
                      (photo_id, t, 1 if verdict > 0 else -1, time.time()))
    return t


def set_caption(photo_id: int, text):
    text = " ".join((text or "").split())[:300]
    with db.tx() as c:
        if text:
            c.execute("INSERT OR REPLACE INTO seen_captions(photo_id, text, at) VALUES(?,?,?)", (photo_id, text, time.time()))
        else:
            c.execute("DELETE FROM seen_captions WHERE photo_id=?", (photo_id,))


def _examples():
    """{tag: (positive ids, negative ids)} over the whole library."""
    out = {}
    for r in db.q("SELECT photo_id, tag, verdict FROM seen_fixes"):
        pos, neg = out.setdefault(r["tag"], ([], []))
        (pos if r["verdict"] > 0 else neg).append(r["photo_id"])
    return out


def _state():
    """The library mean and each corrected tag's examples, cached until the index or the fixes change."""
    with _lock:
        key = (index.version, version())
        if _cache["key"] != key:
            ids, mat = index.snapshot()
            pos = {int(i): k for k, i in enumerate(ids)}
            mean = mat.mean(0) if len(ids) else None
            ex = {}
            for tag, (p, n) in _examples().items():
                P = [mat[pos[i]] for i in p if i in pos]
                N = [mat[pos[i]] for i in n if i in pos]
                ex[tag] = (np.mean(P, 0) - mean if P else None, len(P), np.mean(N, 0) - mean if N else None, len(N))
            own = {}
            for tag, (pv, npos, _, _) in ex.items():
                if npos >= MIN_EXAMPLES and pv is not None and len(ids) >= 20:
                    s = mat @ (pv / (np.linalg.norm(pv) + 1e-8))
                    med = np.median(s)
                    mad = max(np.median(np.abs(s - med)) * 1.4826, 1e-6)
                    own[tag] = (s - med) / mad
            _cache.update(key=key, ex=ex, own=own, pos=pos)
        return _cache


def adjust(tag: str, vec):
    """A tag's text vector, moved towards the photos you confirmed and away from those you corrected."""
    st = _state()
    e = st["ex"].get(norm(tag))
    if e is None or st["pos"] is None:
        return vec
    pv, npos, nv, nneg = e
    v = vec / (np.linalg.norm(vec) + 1e-8)
    step = np.zeros_like(v)
    if pv is not None:
        step += min(LEARN_MAX, LEARN_STEP * npos) * pv / (np.linalg.norm(pv) + 1e-8)
    if nv is not None:
        step -= min(LEARN_MAX, LEARN_STEP * nneg) * nv / (np.linalg.norm(nv) + 1e-8)
    out = v + step
    return out / (np.linalg.norm(out) + 1e-8)


def suggested(photo_id: int, have=()):
    """Your own tags (given to MIN_EXAMPLES+ photos) that this photo looks like, best first."""
    st = _state()
    k = st["pos"].get(int(photo_id))
    if k is None:
        return []
    got = [(t, float(z[k])) for t, z in st["own"].items() if z[k] >= OWN_Z and t not in have]
    return [t for t, _ in sorted(got, key=lambda x: -x[1])]


def search_bonus(ids, query: str):
    """Bonus per photo (aligned with ids) from tags you confirmed or removed that the search asks for,
    and the tags that matched. A tag matches when its words (without 'a', 'an', 'the') are in the query."""
    q = " " + " ".join(re.findall(r"[\w'&]+", (query or "").lower())) + " "
    used = []
    if not q.strip():
        return None, used
    rows = db.q("SELECT photo_id, tag, verdict FROM seen_fixes")
    if not rows:
        return None, used
    pos = {int(i): k for k, i in enumerate(ids)}
    b = np.zeros(len(ids), np.float32)
    seen_tags = set()
    for r in rows:
        core = re.sub(r"^(a|an|the|style:)\s*", "", r["tag"])
        core = core.replace("_", " ")
        if not core or f" {core} " not in q:
            continue
        k = pos.get(r["photo_id"])
        if k is None:
            continue
        b[k] += SEARCH_YES if r["verdict"] > 0 else SEARCH_NO
        seen_tags.add(r["tag"])
    used = sorted(seen_tags)
    return (b if used else None), used
