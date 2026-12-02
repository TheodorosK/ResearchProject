"""Insights: your photographic DNA, blind spots, and photo essays hidden in your archive
(roadmap milestones 11 and 19).

- signature(): what the photos you love (favourites, 4-5 stars, collections, 👍) have in common,
  compared with the whole library: focal lengths, shutter speeds, hours, light, framing, movement,
  style. Only differences that are both large and based on enough photos are reported.
- archive_map(): every photo placed by stillness <-> movement and calm/melancholy <-> joy/energy.
- blind_spots(): parts of that map your favourites rarely visit, with good unrated photos from there.
- essays(): groups of 8-25 photos from different days that share a look and a feeling.
"""
from collections import Counter
from datetime import datetime

import numpy as np

from . import db, quality, signals, taste, vibe
from .vectors import index

MIN_LOVED = 10           # liked photos needed before a signature means anything
FOCAL_BUCKETS = [(0, 24, "ultra-wide (under 24 mm)"), (24, 36, "24–35 mm"), (36, 60, "35–60 mm"),
                 (60, 110, "60–105 mm"), (110, 10000, "telephoto (over 105 mm)")]
HOUR_BUCKETS = [(5, 9, "early morning"), (9, 17, "daytime"), (17, 21, "evening"), (21, 29, "night")]


def _loved():
    liked, _ = taste.examples()
    return set(liked)


def _share(rows, key, buckets):
    c = Counter()
    for r in rows:
        v = key(r)
        if v is None:
            continue
        for lo, hi, name in buckets:
            if lo <= v < hi:
                c[name] += 1
                break
    n = sum(c.values())
    return {k: v / n for k, v in c.items()} if n else {}, n


def signature():
    """{"loved": n, "lines": [plain sentences], "facts": [...]} or a note when there's too little."""
    loved = _loved()
    if len(loved) < MIN_LOVED:
        return {"loved": len(loved), "needed": MIN_LOVED, "lines": [], "facts": []}
    rows = db.q("SELECT id, focal35, exposure, taken_at, date_source FROM photos WHERE status='ready'")
    mine = [r for r in rows if r["id"] in loved]
    facts = []

    def compare(what, key, buckets):
        a, na = _share(mine, key, buckets)
        b, nb = _share(rows, key, buckets)
        if na < 8 or nb < 20:
            return
        for name, share in a.items():
            base = b.get(name, 0)
            if share >= 0.3 and share - base >= 0.12:
                facts.append({"what": what, "value": name, "loved": round(share * 100), "all": round(base * 100),
                              "text": f"{round(share * 100)}% of the photos you love are {what} {name}, "
                                      f"against {round(base * 100)}% of your library."})

    compare("shot at", lambda r: r["focal35"], FOCAL_BUCKETS)
    compare("taken in the", lambda r: (lambda h: h if h >= 5 else h + 24)(datetime.fromtimestamp(r["taken_at"]).hour)
            if r["taken_at"] and r["date_source"] == "camera" else None, HOUR_BUCKETS)
    # Light, framing, movement, composition and style: how much more often the loved photos stand out.
    ids, _ = index.snapshot()
    sel = np.isin(ids, list(loved))
    if sel.sum() >= MIN_LOVED:
        for fam in ("mood", "framing", "motion", "comp", "style"):
            for lab in signals.labels(fam):
                z = signals.z_for(ids, fam, lab)
                a, b = float((z[sel] >= 1.5).mean()), float((z >= 1.5).mean())
                if a >= 0.25 and a >= 2 * b and a - b >= 0.1:
                    facts.append({"what": fam, "value": lab, "loved": round(a * 100), "all": round(b * 100),
                                  "text": f"{signals.WORDS[lab][0].upper() + signals.WORDS[lab][1:]}: in {round(a * 100)}% of "
                                          f"the photos you love, against {round(b * 100)}% of your library."})
    facts.sort(key=lambda f: -(f["loved"] - f["all"]))
    return {"loved": len(loved), "needed": MIN_LOVED, "facts": facts[:8], "lines": [f["text"] for f in facts[:8]]}


def _axes(ids, mat):
    """(x, y) for every photo: x stillness (-) to movement (+); y calm/melancholy (-) to joy/energy (+)."""
    x = np.nan_to_num(signals.z_for(ids, "motion", "dynamic")) - np.nan_to_num(signals.z_for(ids, "motion", "still"))
    st = vibe._state()
    from . import embedder, feelings

    feelings.prototype("", embedder.get().key)
    P = feelings._protos.get("data", {})
    key = embedder.get().key
    need = [f"{key}:{e}" for e in ("amusement", "excitement", "sadness", "contentment")]
    if all(n in P for n in need) and len(P[need[0]]) == mat.shape[1]:
        z = vibe._robust(mat @ np.stack([P[n] for n in need]).T)
        y = (z[:, 0] + z[:, 1]) - (z[:, 2] + z[:, 3])
    else:
        y = np.zeros(len(ids))
    del st
    return np.clip(x / 2, -3, 3), np.clip(y / 2, -3, 3)


def archive_map(sample=1500):
    ids, mat = index.snapshot()
    if not len(ids):
        return {"points": []}
    x, y = _axes(ids, mat)
    loved = _loved()
    k = np.arange(len(ids))
    if len(k) > sample:
        lov = np.isin(ids, list(loved))
        rest = np.random.default_rng(0).choice(np.nonzero(~lov)[0], size=max(0, sample - lov.sum()), replace=False) \
            if (~lov).sum() > sample - lov.sum() else np.nonzero(~lov)[0]
        k = np.concatenate([np.nonzero(lov)[0], rest])
    return {"points": [{"id": int(ids[i]), "x": round(float(x[i]), 2), "y": round(float(y[i]), 2),
                        "loved": int(ids[i]) in loved} for i in k]}


QUADRANTS = {("still", "calm"): "quiet and calm", ("still", "joy"): "still but joyful",
             ("moving", "calm"): "moving and melancholic", ("moving", "joy"): "energetic and joyful"}


def blind_spots(per=12):
    """Quadrants of the map where your loved photos are rarer than in your library, with good photos
    from there you haven't rated."""
    ids, mat = index.snapshot()
    loved = _loved()
    lov = np.isin(ids, list(loved))
    if len(ids) < 40 or lov.sum() < MIN_LOVED:
        return []                                         # no favourites yet: nothing is a blind spot
    x, y = _axes(ids, mat)
    q = quality.scores()
    out = []
    for (mx, my), name in QUADRANTS.items():
        inq = ((x >= 0) if mx == "moving" else (x < 0)) & ((y >= 0) if my == "joy" else (y < 0))
        share_all = inq.mean()
        share_loved = inq[lov].mean()
        if share_loved > 0.6 * share_all:
            continue                                       # you already go there
        cand = [int(i) for i in ids[inq & ~lov]]
        cand.sort(key=lambda i: -q.get(i, (0.0, 0))[0])
        if cand:
            out.append({"name": name, "share_all": round(float(share_all) * 100), "share_loved": round(float(share_loved) * 100),
                        "photo_ids": cand[:per]})
    return sorted(out, key=lambda b: b["share_loved"] - b["share_all"])


def _title(members, ids_pos, Z_cols):
    """A working title from what the group stands out for most: 'Lone subject · Overcast · Street'."""
    picks = []
    for fam in ("framing", "mood", "comp", "motion", "style"):
        best, score = None, 1.0
        for lab in signals.labels(fam):
            z = Z_cols[(fam, lab)][[ids_pos[m] for m in members]]
            s = float(np.median(z))
            if s > score:
                best, score = lab, s
        if best:
            picks.append((score, signals.WORDS[best]))
    picks.sort(reverse=True)
    # What the photos show, from 'What Lumen sees': tags most of the group shares.
    from . import describe

    seen = Counter(t for m in members for t in ((describe.describe(m) or {}).get("tags") or []))
    shown = [t for t, c in seen.most_common(3) if c >= 0.4 * len(members)][:2]
    words = [w[0].upper() + w[1:] for w in shown] + [w[0].upper() + w[1:] for _, w in picks[: 3 - len(shown)]]
    return " · ".join(words or ["Kindred photos"])


SAME_SCENE = 0.90          # image similarity above which two photos are copies or shots of one scene


def _distinct(order, mat, bar=SAME_SCENE):
    """Keep the first of each set of copies and near-identical shots (same scene, a burst, a photo
    imported twice): an essay is a sequence of different pictures."""
    kept = []
    for i in order:
        if not kept or float((mat[kept] @ mat[i]).max()) < bar:
            kept.append(i)
    return np.array(kept, dtype=int)


def essays(min_size=8, max_size=25, coherence=0.55, min_days=3):
    """Groups of photos from at least three different days that share a look and a feeling, not
    already in a collection. Each: {"title", "photo_ids", "days"}."""
    ids, mat = index.snapshot()
    n = len(ids)
    if n < 3 * min_size:
        return []
    st = vibe._state()
    V = st["V"]
    # what it looks like matters as much as what it feels like
    look = mat - mat.mean(0)
    look /= np.maximum(np.linalg.norm(look, axis=1, keepdims=True), 1e-6)
    F = np.concatenate([V, look], axis=1) / np.sqrt(2)
    k = max(4, min(n // 15, 400))
    rng = np.random.default_rng(0)
    C = F[rng.choice(n, size=k, replace=False)]
    for _ in range(12):                                   # k-means on unit vectors (cosine)
        assign = np.argmax(F @ C.T, axis=1)
        for j in range(k):
            m = F[assign == j]
            if len(m):
                c = m.mean(0)
                C[j] = c / max(np.linalg.norm(c), 1e-6)
    in_collections = {r["photo_id"] for r in db.q("SELECT DISTINCT photo_id FROM collection_items")}
    taken = dict(db.q("SELECT id, taken_at FROM photos WHERE status='ready' AND date_source IN ('camera', 'filename')"))
    pos = {int(i): j for j, i in enumerate(ids)}
    Zc = {(fam, lab): np.nan_to_num(signals.z_for(ids, fam, lab)) for fam in ("framing", "mood", "comp", "motion", "style")
          for lab in signals.labels(fam)}
    out = []
    for j in range(k):
        idx = np.nonzero(assign == j)[0]
        idx = idx[[int(ids[i]) not in in_collections for i in idx]]
        if len(idx) < min_size:
            continue
        sims = F[idx] @ C[j]
        idx = _distinct(idx[np.argsort(-sims)], mat)[:max_size]
        if len(idx) < min_size:
            continue
        sims = F[idx] @ C[j]
        if float(np.mean(sims)) < coherence:
            continue
        days = {datetime.fromtimestamp(taken[int(ids[i])]).date() for i in idx if taken.get(int(ids[i]))}
        if len(days) < min_days:
            continue                                      # one day's shoot is a memory, not an essay
        members = [int(ids[i]) for i in idx]
        out.append({"title": f"{_title(members, pos, Zc)} ({len(members)} photos)", "photo_ids": members,
                    "days": len(days), "coherence": round(float(np.mean(sims)), 3)})
    return sorted(out, key=lambda e: -e["coherence"])[:12]
