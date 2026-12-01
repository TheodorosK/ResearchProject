"""How well Lumen finds photographic genres (street, cinematic, fine art, landscape), and whether
prototypes learnt from labelled photos help. Data: Unsplash Lite (see build_genre_set.py).

Photographers are split in two by a hash of their username: prototypes are built from the "design"
half and everything is measured on the other, so no photographer is in both. For each genre, every
held-out photo is scored and ranked; positives are the held-out photos people labelled with that
genre, everything else counts as negative (so precision is a lower bound: unlabelled landscapes
exist).

    python tools/genre_eval.py MODEL_KEY VEC_PREFIX GENRES.json PHOTOS.tsv [--write]

--write stores the prototypes (built from ALL photographers) in lumen/data/style_prototypes.npz.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
csv.field_size_limit(10**9)

GENRES = ["street", "cinematic", "fine_art", "landscape"]
# The searches a person would type, and what Lumen's style signals currently look for.
QUERIES = {"street": "street photography", "cinematic": "cinematic photography",
           "fine_art": "fine art photography", "landscape": "landscape photography"}
OUT = Path(__file__).resolve().parent.parent / "lumen" / "data" / "style_prototypes.npz"


def robust(s):
    med = np.median(s)
    mad = np.median(np.abs(s - med)) * 1.4826
    return (s - med) / max(mad, 1e-6)


def ap(scores, pos):
    order = np.argsort(-scores)
    hits = pos[order]
    if not hits.any():
        return float("nan")
    prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(prec[hits].mean())


def p_at(scores, pos, k):
    return float(pos[np.argsort(-scores)[:k]].mean())


def proto(X, sel):
    v = X[sel].mean(0) - X.mean(0)
    return v / np.linalg.norm(v)


def main():
    key, prefix, gpath, ppath = sys.argv[1:5]
    write = "--write" in sys.argv
    ids = np.load(f"{prefix}_ids.npy")
    X = np.load(f"{prefix}_vecs.npy").astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    labels = json.load(open(gpath))
    who = {r["photo_id"]: r["photographer_username"] for r in csv.DictReader(open(ppath, encoding="utf-8"), delimiter="\t")}
    held = np.array([int(hashlib.md5(who.get(i, i).encode()).hexdigest(), 16) % 2 == 1 for i in ids])
    Y = {g: np.array([g in labels.get(i, {}).get("genres", []) for i in ids]) for g in GENRES}
    from lumen import embedder, signals

    sig = {"street": signals.FAMILIES["style"]["street"], "fine_art": signals.FAMILIES["style"]["fine_art_minimalist"],
           "landscape": signals.FAMILIES["style"]["landscape"], "cinematic": signals.FAMILIES["lineage"]["nocturne_cinema"]}
    print(f"model {key}: {len(ids)} photos, held-out {held.sum()}; positives held-out:",
          {g: int(Y[g][held].sum()) for g in GENRES})
    print(f"{'genre':10s} {'method':22s} {'AP':>6s} {'P@50':>6s} {'P@200':>6s}  (base rate)")
    Xh = X[held]
    results = {}
    for g in GENRES:
        pos = Y[g][held]
        tq = robust(Xh @ embedder._cached_query(key, QUERIES[g]))           # as search embeds a query
        ts = robust(Xh @ embedder._cached_phrases(key, tuple(sig[g])))      # as signals embeds labels
        pv = proto(X[~held], Y[g][~held])
        pz = robust(Xh @ pv)
        rows = {"search query (text)": tq, "style signal (text)": ts, "prototype": pz}
        for m in (0.25, 0.5, 0.75):
            rows[f"query+proto {m:.2f}"] = (1 - m) * tq + m * pz
        for name, s in rows.items():
            results[(g, name)] = (ap(s, pos), p_at(s, pos, 50), p_at(s, pos, 200))
            print(f"{g:10s} {name:22s} {results[(g, name)][0]:6.3f} {results[(g, name)][1]:6.2f} {results[(g, name)][2]:6.2f}  ({pos.mean():.3f})")
    if write:
        data = dict(np.load(OUT)) if OUT.exists() else {}
        for g in GENRES:
            data[f"{key}:{g}"] = proto(X, Y[g]).astype(np.float16)
        np.savez(OUT, **data)
        print("wrote", OUT, sorted(data))


if __name__ == "__main__":
    main()
