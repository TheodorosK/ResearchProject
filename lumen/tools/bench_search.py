"""How fast is search on a big library? Builds a synthetic library (default 50,000 photos, 768-dim
vectors like SigLIP 2) in a temporary folder and times full searches through Lumen's search code.

    python tools/bench_search.py [--photos 50000]
"""
import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("LUMEN_HOME", tempfile.mkdtemp(prefix="lumen-bench-"))
os.environ.setdefault("LUMEN_EMBEDDER", "fake")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

DIM = 768


def build(n, seed=0):
    from lumen import db, embedder
    from lumen.vectors import index

    db.init()
    rng = np.random.default_rng(seed)
    vecs = rng.normal(size=(n, DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    with db.tx() as c:
        c.execute("INSERT OR IGNORE INTO folders(id, path, added_at) VALUES(1, '/bench', 0)")
        c.executemany(
            "INSERT INTO photos(id, path, folder_id, status, embedding, model, width, height, taken_at, brightness) "
            "VALUES(?,?,1,'ready',?, 'siglip2', 4000, 3000, ?, ?)",
            [(i + 1, f"/bench/p{i}.jpg", vecs[i].astype(np.float16).tobytes(), 1.5e9 + i * 3600, float(rng.uniform(20, 230)))
             for i in range(n)])
    db.set_setting("model", "siglip2")
    index.load("siglip2")
    # Text queries become random vectors of the same size, so the maths is the real model's.
    cache = {}

    def fake_query(text):
        if text not in cache:
            v = np.random.default_rng(abs(hash(text)) % 2**32).normal(size=DIM).astype(np.float32)
            cache[text] = v / np.linalg.norm(v)
        return cache[text]

    embedder.embed_query = fake_query
    embedder.embed_phrases = lambda texts: fake_query("|".join(texts))
    return index


def timed(q, repeats=5):
    from lumen import search

    search.text_search(q, limit=300)               # warm caches (library statistics, signal scores)
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        search.text_search(q, limit=300)
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


QUERIES = ["a dog on the beach", "I want to find street photography photos that bring about melancholy?",
           "a lone figure walking away in the rain", "summer 2019"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=int, default=50000)
    a = ap.parse_args()
    t0 = time.time()
    build(a.photos)
    print(f"{a.photos:,} photos built in {time.time() - t0:.1f} s")
    for q in QUERIES:
        print(f"  {timed(q):7.1f} ms  {q}")


if __name__ == "__main__":
    main()
