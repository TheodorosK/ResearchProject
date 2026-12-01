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
SIGNAL_MIX = 0.75     # share of a style label's score from the prototype (measured: tools/genre_eval.py)
SEARCH_MIX = 0.75     # share of a pure genre search ("street photography") from the prototype
SEARCH_MIX_WITH_SUBJECT = 0.35   # when the search also names a subject ("street photography of dogs")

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


def search_prototype(style_labels, model_key: str):
    """Mean prototype of the genres a search names, or None."""
    vs = [prototype(lab, model_key) for lab in style_labels]
    vs = [v for v in vs if v is not None]
    if not vs:
        return None
    v = np.mean(vs, axis=0)
    return v / (np.linalg.norm(v) or 1.0)
