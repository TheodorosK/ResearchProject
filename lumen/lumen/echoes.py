"""Visual echoes across time (roadmap milestone 18): the same spot and framing photographed again
weeks, seasons or years apart.

Two photos echo each other when they were taken within 50 m of each other (GPS), at least 14 days
apart (camera or file-name dates only), and look alike in layout and content (image-embedding
cosine at least 0.78, or the library's 99.5th percentile if that is higher, so a library of very
similar photos doesn't link everything).
"""
import math
import threading
from collections import defaultdict
from datetime import datetime

import numpy as np

from . import db
from .vectors import index

MAX_METERS = 50.0
MIN_DAYS = 14
MIN_SIM = 0.78
MAX_SIM_BAR = 0.92          # the adaptive bar never goes above this
PER_PHOTO = 8
SERIES_MAX = 12

_cache = {"key": None}
_lock = threading.Lock()


def _meters(lat1, lon1, lat2, lon2):
    dy = (lat2 - lat1) * 111_320.0
    dx = (lon2 - lon1) * 111_320.0 * math.cos(math.radians((lat1 + lat2) / 2))
    return math.hypot(dx, dy)


def _threshold(mat):
    if len(mat) < 50:
        return MIN_SIM
    rng = np.random.default_rng(0)
    a = rng.integers(0, len(mat), 4000)
    b = rng.integers(0, len(mat), 4000)
    keep = a != b
    sims = np.einsum("ij,ij->i", mat[a[keep]], mat[b[keep]])
    return max(MIN_SIM, min(float(np.percentile(sims, 99.5)), MAX_SIM_BAR))


def _graph():
    """{photo_id: [(other_id, similarity, metres, days), ...]} best first, cached."""
    with _lock:
        rows = db.q("SELECT id, lat, lon, taken_at FROM photos WHERE status='ready' AND kind='photo' AND lat IS NOT NULL "
                    "AND lon IS NOT NULL AND taken_at IS NOT NULL AND date_source IN ('camera', 'filename')")
        key = (index.version, len(rows), sum(r["id"] for r in rows))
        if _cache["key"] == key:
            return _cache["graph"]
        ids, mat = index.snapshot()
        pos = {int(i): k for k, i in enumerate(ids)}
        rows = [r for r in rows if r["id"] in pos]
        thr = _threshold(mat)
        cell = 0.0005                                   # ~55 m of latitude
        grid = defaultdict(list)
        for r in rows:
            grid[(int(r["lat"] // cell), int(r["lon"] // (cell / max(math.cos(math.radians(r["lat"])), 0.1))))].append(r)
        graph = defaultdict(list)
        seen = set()
        for (gy, gx), members in grid.items():
            near = [m for dy in (-1, 0, 1) for dx in (-1, 0, 1) for m in grid.get((gy + dy, gx + dx), ())]
            if len(near) < 2:
                continue
            A = mat[[pos[m["id"]] for m in members]]
            B = mat[[pos[m["id"]] for m in near]]
            S = A @ B.T
            for i, j in zip(*np.nonzero(S >= thr)):
                a, b = members[i], near[j]
                if a["id"] >= b["id"] or (a["id"], b["id"]) in seen:
                    continue
                days = abs(a["taken_at"] - b["taken_at"]) / 86400
                if days < MIN_DAYS:
                    continue
                m = _meters(a["lat"], a["lon"], b["lat"], b["lon"])
                if m > MAX_METERS:
                    continue
                seen.add((a["id"], b["id"]))
                s = float(S[i, j])
                graph[a["id"]].append((b["id"], s, m, days))
                graph[b["id"]].append((a["id"], s, m, days))
        for k in graph:
            graph[k].sort(key=lambda e: -e[1])
            graph[k] = graph[k][:PER_PHOTO]
        _cache.update(key=key, graph=dict(graph))
        return _cache["graph"]


def of_photo(photo_id):
    """Echoes of one photo: [{"id", "similarity", "meters", "days"}], most alike first."""
    return [{"id": o, "similarity": round(s, 3), "meters": round(m), "days": round(d)}
            for o, s, m, d in _graph().get(int(photo_id), [])]


def counts():
    return {k: len(v) for k, v in _graph().items()}


def series(limit=40):
    """Groups of photos of the same spot across time, longest time span first:
    [{"photo_ids": [...] oldest first, "span_days": n}]."""
    g = _graph()
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, edges in g.items():
        for b, *_ in edges[:3]:                 # strongest links only, so big places don't merge into one blob
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for a in g:
        groups[find(a)].append(a)
    when = dict(db.q(f"SELECT id, taken_at FROM photos WHERE id IN ({','.join('?' * len(g))})", list(g))) if g else {}
    out = []
    for members in groups.values():
        if len(members) < 2:
            continue
        if len(members) > SERIES_MAX:            # keep the best-connected
            members = sorted(members, key=lambda m: -sum(s for _, s, *_ in g[m]))[:SERIES_MAX]
        members.sort(key=lambda m: when.get(m) or 0)
        span = ((when.get(members[-1]) or 0) - (when.get(members[0]) or 0)) / 86400
        out.append({"photo_ids": members, "span_days": round(span),
                    "from": datetime.fromtimestamp(when[members[0]]).strftime("%b %Y") if when.get(members[0]) else None,
                    "to": datetime.fromtimestamp(when[members[-1]]).strftime("%b %Y") if when.get(members[-1]) else None})
    out.sort(key=lambda s: -s["span_days"])
    return out[:limit]
