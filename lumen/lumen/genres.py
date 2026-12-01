"""Learned looks of photographic genres: street, cinematic, fine art, landscape.

Each prototype is the average image vector of photos people labelled with the genre, minus the
average of all photos, for one image model. They come from Unsplash Lite (25k photos by thousands of
photographers; labels from the photographers' own keywords and other users' collections), built by
tools/genre_eval.py --write and measured there on photographers held out from the build.
The style signals (signals.py) and genre searches mix them with the text descriptions.
"""
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parent / "data" / "style_prototypes.npz"
# style label (signals.py) -> genre prototype
OF_LABEL = {"street": "street", "cinematic": "cinematic", "fine_art_minimalist": "fine_art", "landscape": "landscape"}
# Share of a genre's score that comes from its prototype, the rest from the text description.
# Measured on held-out photographers (tools/genre_eval.py, SigLIP 2 base, 11.8k test photos):
#   street     AP 0.11 -> 0.18, top-50 precision 14% -> 34% at 0.75
#   cinematic  AP 0.02 -> 0.04, top-50 precision  4% ->  8% at 0.75
#   fine art   AP 0.04 -> 0.13, top-50 precision 14% -> 28% at 0.5 (0.75 scores higher, but the
#              prototype's top is mostly floral still lifes, so the text keeps half the say)
#   landscape  AP 0.55 -> 0.57 (text already does well)
MIX = {"street": 0.75, "cinematic": 0.75, "fine_art": 0.5, "landscape": 0.5}
WITH_SUBJECT = 0.5    # scale the mix down when a search also names a subject ("street photography of dogs")

_data = {}


def prototype(label: str, model_key: str):
    """Unit vector for a style label and image model, or None."""
    if "v" not in _data:
        try:
            _data["v"] = {k: v.astype(np.float32) for k, v in np.load(FILE).items()}
        except (OSError, ValueError):
            _data["v"] = {}
    g = OF_LABEL.get(label)
    return _data["v"].get(f"{model_key}:{g}") if g else None


def mix(label: str) -> float:
    return MIX.get(OF_LABEL.get(label), 0.0)


def search_prototype(style_labels, model_key: str):
    """(mean prototype of the genres a search names, its mix) or (None, 0)."""
    found = [(prototype(lab, model_key), mix(lab)) for lab in style_labels]
    found = [(v, m) for v, m in found if v is not None]
    if not found:
        return None, 0.0
    v = np.mean([v for v, _ in found], axis=0)
    return v / (np.linalg.norm(v) or 1.0), float(np.mean([m for _, m in found]))
