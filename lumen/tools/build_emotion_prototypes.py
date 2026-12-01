"""Build lumen/data/emotion_prototypes.npz: what each emotion looks like to an image model.

For every emotion in EmoSet (amusement, awe, contentment, excitement, anger, disgust, fear, sadness)
the prototype is the average image vector of photos labelled with it, minus the average of all of
them, normalised. Subtracting the overall average keeps what is particular to the emotion rather
than what all photos share. Search mixes the prototype in when a feeling is named (see search.py).

    python tools/build_emotion_prototypes.py MODEL_KEY VECTORS.npy LABELS.npy [MORE_VECTORS.npy MORE_LABELS.npy ...]

VECTORS.npy are image vectors from that model for EmoSet photos (one row per photo) and LABELS.npy
their emotion numbers (0-7, in EmoSet's order). Existing prototypes for other models are kept.
Source: EmoSet-118K (Yang et al., ICCV 2023), test split shards 0-1 as published on Hugging Face as
Woleek/EmoSet-118K; check its licence before distributing Lumen.
"""
import sys
from pathlib import Path

import numpy as np

EMOTIONS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
OUT = Path(__file__).resolve().parent.parent / "lumen" / "data" / "emotion_prototypes.npz"


def prototypes(X, labels):
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    mu = X.mean(0)
    out = {}
    for k, name in enumerate(EMOTIONS):
        sel = labels == k
        if sel.sum() < 20:
            raise SystemExit(f"only {sel.sum()} photos of {name}: not enough for a prototype")
        v = X[sel].mean(0) - mu
        out[name] = (v / np.linalg.norm(v)).astype(np.float16)
    return out


def main():
    if len(sys.argv) < 4 or len(sys.argv) % 2:
        raise SystemExit(__doc__)
    model, pairs = sys.argv[1], sys.argv[2:]
    X = np.concatenate([np.load(pairs[i]) for i in range(0, len(pairs), 2)])
    labels = np.concatenate([np.load(pairs[i + 1]) for i in range(0, len(pairs), 2)])
    if len(X) != len(labels):
        raise SystemExit("vectors and labels differ in length")
    data = dict(np.load(OUT)) if OUT.exists() else {}
    data = {k: v for k, v in data.items() if not k.startswith(model + ":")}
    data.update({f"{model}:{name}": v for name, v in prototypes(X, labels).items()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **data)
    print(f"{model}: {len(X)} photos, {X.shape[1]} dimensions -> {OUT}")


if __name__ == "__main__":
    main()
