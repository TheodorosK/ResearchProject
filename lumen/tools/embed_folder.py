"""Embed every image in a folder with one of Lumen's models, for offline evaluation and training.

    python tools/embed_folder.py FOLDER MODEL_KEY OUT_PREFIX

Writes OUT_PREFIX_ids.npy (file stems) and OUT_PREFIX_vecs.npy (float16, unit rows). Resumable:
an existing partial output is extended.
"""
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lumen import db, embedder  # noqa: E402


def main():
    folder, key, out = sys.argv[1], sys.argv[2], sys.argv[3]
    db.init()
    e = embedder.FastEmbedder(key)
    e._load()
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    ids, vecs = [], []
    if os.path.exists(f"{out}_ids.npy"):
        ids = list(np.load(f"{out}_ids.npy"))
        vecs = [np.load(f"{out}_vecs.npy").astype(np.float32)]
    done = set(ids)
    todo = [f for f in files if os.path.splitext(f)[0] not in done]
    for k in range(0, len(todo), 64):
        chunk = todo[k:k + 64]
        ims, ok = [], []
        for f in chunk:
            try:
                with Image.open(os.path.join(folder, f)) as im:
                    ims.append(im.convert("RGB"))
                ok.append(f)
            except OSError:
                print("skipped unreadable", f, flush=True)
        chunk = ok
        vecs.append(e.embed_images(ims))
        ids += [os.path.splitext(f)[0] for f in chunk]
        if (k // 64) % 20 == 0 or k + 64 >= len(todo):
            np.save(f"{out}_ids.npy", np.array(ids))
            np.save(f"{out}_vecs.npy", np.concatenate(vecs).astype(np.float16))
            print(f"{len(ids)}/{len(files)}", flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
