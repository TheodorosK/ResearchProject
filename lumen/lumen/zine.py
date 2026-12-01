"""Sequence a set of photos into a zine or series (roadmap milestone 8.2).

Each photo gets coordinates: movement (still -> moving), feeling (calm/melancholy -> joy/energy) and
brightness. Arcs:
- "rising": from quiet and calm to energetic and joyful;
- "calm_resolution": the reverse, ending quietly;
- "smooth_flow": each next photo as close as possible to the last (greedy nearest neighbour from the
  calmest photo), so nothing jumps.
Each step between neighbours gets a smoothness: 1 = seamless, 0 = a big jump in feeling, movement or light.
"""
import numpy as np

from . import db, insights
from .vectors import index

ARCS = ("rising", "calm_resolution", "smooth_flow")


def coordinates(photo_ids):
    """{photo_id: (movement, feeling, brightness)} each roughly -3..3."""
    ids, mat = index.snapshot()
    pos = {int(i): k for k, i in enumerate(ids)}
    x, y = insights._axes(ids, mat)
    bright = dict(db.q(f"SELECT id, brightness FROM photos WHERE id IN ({','.join('?' * len(photo_ids))})", list(photo_ids)))
    vals = np.array([b for b in bright.values() if b is not None] or [128.0])
    med, spread = float(np.median(vals)), float(max(np.std(vals), 1.0))
    out = {}
    for p in photo_ids:
        k = pos.get(int(p))
        if k is None:
            continue
        b = bright.get(p)
        out[int(p)] = (float(x[k]), float(y[k]), float(np.clip(((b if b is not None else med) - med) / spread, -3, 3)))
    return out


def smoothness(a, b):
    d = np.linalg.norm(np.array(a) - np.array(b)) / 3.0
    return round(float(np.exp(-d)), 2)


def sequence(photo_ids, arc="smooth_flow"):
    """(ordered photo ids, [smoothness between each neighbour pair])."""
    if arc not in ARCS:
        raise ValueError(f"arc must be one of {', '.join(ARCS)}")
    co = coordinates(photo_ids)
    ids = [int(p) for p in photo_ids if int(p) in co]
    if len(ids) < 2:
        return ids, []
    energy = {p: co[p][0] + co[p][1] + 0.5 * co[p][2] for p in ids}     # quiet -> lively
    if arc == "rising":
        order = sorted(ids, key=lambda p: energy[p])
    elif arc == "calm_resolution":
        order = sorted(ids, key=lambda p: -energy[p])
    else:
        rest = set(ids)
        cur = min(rest, key=lambda p: energy[p])
        order = [cur]
        rest.discard(cur)
        while rest:
            cur = min(rest, key=lambda p: np.linalg.norm(np.array(co[p]) - np.array(co[order[-1]])))
            order.append(cur)
            rest.discard(cur)
    return order, [smoothness(co[a], co[b]) for a, b in zip(order, order[1:])]
