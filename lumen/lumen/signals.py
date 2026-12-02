"""Signals: how strongly each photo shows a movement, a framing, an atmosphere, a composition, a style
or a visual tradition, measured against the rest of your library.

Each label is described in a few phrases the image model understands; a photo's score for a label
is a robust z-score (0 = typical for your library, 2+ = it stands out). Nothing is stored per photo:
scores come from the image vectors Lumen already has, so new labels need no re-indexing.

They are used by search (a query that asks for stillness, a crowd, rain or a silhouette), by the
automatic keywords written to XMP sidecars (Lumen|motion:still, Lumen|comp:reflection, ...), by the
viewer, and by the style spectrum and visual-tradition pills.
"""
import threading

import numpy as np

from . import embedder, genres
from .vectors import index

FAMILIES = {
    "motion": {
        "still": ["a person standing still", "a person sitting alone, not moving", "a static, quiet scene"],
        "slow_walk": ["a lone figure walking slowly", "a person walking away from the camera", "people strolling"],
        "dynamic": ["people running and jumping", "a fast, energetic action scene", "a busy, hectic street full of motion"],
        "blur": ["motion blur of moving people", "a long exposure with blurred movement", "streaks of light from moving traffic"],
    },
    "framing": {
        "solo_subject": ["a single person alone in the frame", "one small figure in a large space", "a lone subject"],
        "crowd": ["a large crowd of people", "a packed, crowded scene", "many people together"],
        "empty_scene": ["an empty place with nobody around", "a deserted street", "an empty room"],
        "negative_space": ["a minimalist photo with lots of empty space", "a small subject surrounded by empty sky",
                           "a simple, uncluttered composition"],
    },
    "mood": {
        "overcast": ["a grey overcast day", "flat light under a cloudy sky"],
        "rain": ["a rainy day with wet streets", "rain drops and umbrellas"],
        "fog": ["fog and mist", "a misty, hazy morning"],
        "low_key": ["a low-key photo with deep shadows", "a dark photo lit by a single light"],
        "golden_hour": ["warm golden hour sunlight", "low sun with long shadows"],
        "night": ["a photo at night", "city lights at night"],
        "snow": ["snow falling", "a snowy landscape"],
    },
    "comp": {
        "silhouette": ["a dark silhouette against a bright sky", "a backlit silhouette of a person"],
        "reflection": ["a reflection in a window", "a reflection in water", "a reflection in a puddle"],
        "frame_within_frame": ["seen through a doorway", "framed by a window", "an arch framing the scene"],
        "leading_lines": ["strong leading lines towards the horizon", "a road or rails converging into the distance"],
        "symmetry": ["a perfectly symmetrical composition", "a symmetrical building facade"],
    },
    "style": {   # Milestone 16: the style spectrum
        "street": ["candid street photography in the city"],
        "cinematic": ["a cinematic film still with dramatic colour grading", "cinematic photography with moody light"],
        "documentary": ["documentary photojournalism of everyday life"],
        "fine_art_minimalist": ["minimalist fine art photography"],
        "architectural": ["architectural photography of buildings"],
        "environmental_portrait": ["an environmental portrait of a person in their surroundings"],
        "landscape": ["landscape photography of nature"],
        "night_noir": ["noir night photography with dramatic shadows"],
        "abstract": ["abstract photography of shapes and textures"],
        "still_life": ["a still life photograph of objects"],
        "action": ["action photography of sport and fast movement"],
    },
    "lineage": {  # Milestone 17: visual traditions (not individual photographers)
        "chiaroscuro": ["dramatic chiaroscuro light and shadow", "a beam of light in a dark room"],
        "layered_reflections": ["layered reflections in glass, rain-streaked window, muted colours"],
        "decisive_geometry": ["a person aligned with architectural lines and repeating patterns"],
        "new_topographics": ["deadpan, flat-light photograph of an ordinary suburban landscape"],
        "nocturne_cinema": ["cinematic night street, wet asphalt, neon and tungsten light"],
    },
}
# Plain words for a label, for reasons and the viewer.
WORDS = {
    "still": "stillness", "slow_walk": "walking slowly", "dynamic": "lots of movement", "blur": "motion blur",
    "solo_subject": "a lone subject", "crowd": "a crowd", "empty_scene": "an empty scene",
    "negative_space": "lots of empty space", "overcast": "overcast light", "rain": "rain", "fog": "fog",
    "low_key": "low-key light", "golden_hour": "golden hour", "night": "night", "snow": "snow",
    "silhouette": "a silhouette", "reflection": "a reflection", "frame_within_frame": "a frame within the frame",
    "leading_lines": "leading lines", "symmetry": "symmetry", "street": "Street", "documentary": "Documentary",
    "fine_art_minimalist": "Minimalist", "architectural": "Architectural", "environmental_portrait": "Portrait",
    "landscape": "Landscape", "cinematic": "Cinematic", "night_noir": "Noir", "abstract": "Abstract", "still_life": "Still life",
    "action": "Action", "chiaroscuro": "Chiaroscuro", "layered_reflections": "Layered reflections",
    "decisive_geometry": "Decisive geometry", "new_topographics": "New topographics",
    "nocturne_cinema": "Nocturne cinema",
}
TAG_FAMILIES = ("motion", "framing", "mood", "comp")   # written as Lumen|family:label keywords
# Still life is a photo of things, not people, paintings or screens. Measured against the library, a
# busy scene full of objects would otherwise pass for one whenever the library has no real still
# lifes, and a museum wall or a church interior often does. So it must also look, in absolute terms,
# more like "objects, nobody there" than like people, or like art on a wall, a screen, a church or a
# museum. Cut-offs (cosine margins: full penalty at t0 - width, none above t0) per image model,
# calibrated on Unsplash photos labelled still life / people / portrait / street / church / painting.
NOT_PEOPLE = ["a photo of objects with no people", "a still life of things on a table, nobody in the picture"]
GATES = {
    ("style", "still_life"): [
        (["a photo of a person", "a photo of people"], {"siglip2": (0.0, 0.04), "siglip2-large": (0.03, 0.05)}),
        (["a painting or a picture hanging on a wall", "a television or computer screen",
          "the inside of a church or a museum"], {"siglip2": (0.01, 0.03), "siglip2-large": (0.03, 0.03)}),
    ],
}
GATE_Z = 4.0               # at most this much (z units) is taken off

TAG_Z = 2.5                                             # a label is a tag when a photo stands out this much
STYLE_T = 0.5            # softmax temperature over style z-scores for the style spectrum (z units)
LINEAGE_Z = 2.0          # a visual tradition is shown when the photo stands out this much

_cache = {"key": None}
_lock = threading.Lock()


def labels(family):
    return list(FAMILIES[family])


def _vectors():
    """{(family, label): unit vector}; prompts of a label are averaged, then each family is centred
    (its mean label vector subtracted) so labels measure what sets them apart from their siblings."""
    out = {}
    for fam, labs in FAMILIES.items():
        vs = {lab: embedder.embed_phrases(prompts) for lab, prompts in labs.items()}
        mu = np.mean(list(vs.values()), axis=0)
        for lab, v in vs.items():
            c = v - mu
            out[(fam, lab)] = (c / (np.linalg.norm(c) or 1.0)).astype(np.float32)
    return out


def _gate_penalty(mat, key):
    """How much to take off a label's z-score where the photo fails its absolute checks (GATES)."""
    model = embedder.get().key
    checks = [(neg, cut[model]) for neg, cut in GATES.get(key, []) if model in cut]
    if not checks:
        return None
    yes = mat @ embedder.embed_phrases(NOT_PEOPLE)
    pen = np.zeros(len(mat), np.float32)
    for neg, (t0, width) in checks:
        margin = yes - mat @ embedder.embed_phrases(neg)
        pen += GATE_Z * np.clip((t0 - margin) / width, 0, 1)
    return np.minimum(pen, GATE_Z)


def _state():
    with _lock:
        key = (index.version, embedder.get().key)
        if _cache["key"] != key:
            ids, mat = index.snapshot()
            vecs = _vectors()
            keys = list(vecs)
            V = np.stack([vecs[k] for k in keys]) if keys else np.zeros((0, mat.shape[1] if len(ids) else 0))
            if len(ids):
                S = mat @ V.T
                med = np.median(S, 0)
                mad = np.maximum(np.median(np.abs(S - med), 0) * 1.4826, 1e-6)
                Z = ((S - med) / mad).astype(np.float32)
                # Genres learned from labelled photos (genres.py) sharpen the matching style labels.
                for j, (fam, lab) in enumerate(keys):
                    p = genres.prototype(lab, embedder.get().key) if fam == "style" else None
                    if p is not None and len(p) == mat.shape[1]:
                        s = mat @ p
                        pm = np.median(s)
                        pz = (s - pm) / max(np.median(np.abs(s - pm)) * 1.4826, 1e-6)
                        m = genres.mix(lab)
                        Z[:, j] = (1 - m) * Z[:, j] + m * pz
                    g = _gate_penalty(mat, (fam, lab))
                    if g is not None:
                        Z[:, j] -= g
            else:
                Z = np.zeros((0, len(keys)), np.float32)
            _cache.update(key=key, ids=ids, pos={int(i): k for k, i in enumerate(ids)}, keys=keys,
                          col={k: j for j, k in enumerate(keys)}, Z=Z, vecs=vecs)
        return _cache


def z(family, label, ids=None):
    """Robust z-scores of every photo (or of `ids`, NaN where unknown) for one label."""
    st = _state()
    col = st["Z"][:, st["col"][(family, label)]]
    if ids is None:
        return col
    return np.array([col[st["pos"][int(i)]] if int(i) in st["pos"] else np.nan for i in ids], dtype=np.float32)


def z_for(ids, family, label):
    """z-scores aligned with `ids` (the index snapshot search works on): the cached column when it is
    the same snapshot, else looked up photo by photo."""
    st = _state()
    if len(st["ids"]) == len(ids) and (st["ids"] is ids or np.array_equal(st["ids"], ids)):
        return st["Z"][:, st["col"][(family, label)]]
    return z(family, label, ids)


def of_photo(photo_id):
    """{family: {label: z}} for one photo, or None if it isn't indexed."""
    st = _state()
    k = st["pos"].get(int(photo_id))
    if k is None:
        return None
    out = {}
    for (fam, lab), j in st["col"].items():
        out.setdefault(fam, {})[lab] = float(st["Z"][k, j])
    return out


def tags(photo_id, min_z=TAG_Z):
    """Keyword tags for a photo: 'motion:still', 'comp:reflection', ... where it stands out."""
    sig = of_photo(photo_id)
    if not sig:
        return []
    found = [(z, f"{fam}:{lab}") for fam in TAG_FAMILIES for lab, z in sig[fam].items() if z >= min_z]
    return [t for _, t in sorted(found, reverse=True)]


def spectrum(photo_id, family="style", min_share=5):
    """Style spectrum: integer percentages over a family's labels summing to 100 (softmax of the
    photo's z-scores at temperature STYLE_T), keeping those of at least `min_share`%."""
    sig = of_photo(photo_id)
    if not sig:
        return []
    from . import seen

    # Styles you said this photo isn't are left out.
    gone = {t[len(family) + 1:] for t, x in seen.fixes(photo_id).items() if x < 0 and t.startswith(family + ":")}
    labs = [lab for lab in sig[family] if lab not in gone]
    if not labs:
        return []
    zs = np.array([sig[family][lab] for lab in labs])
    p = np.exp((zs - zs.max()) / STYLE_T)
    p /= p.sum()
    pct = np.floor(p * 100).astype(int)
    for k in np.argsort(-(p * 100 - pct))[: 100 - pct.sum()]:      # largest remainders get the leftover points
        pct[k] += 1
    out = [(labs[k], int(pct[k])) for k in np.argsort(-pct) if pct[k] >= min_share]
    return [{"label": lab, "name": WORDS.get(lab, lab), "percent": v} for lab, v in out]


def lineage(photo_id):
    sig = of_photo(photo_id)
    if not sig:
        return []
    return [{"label": lab, "name": WORDS[lab], "z": round(z, 2)}
            for lab, z in sorted(sig["lineage"].items(), key=lambda kv: -kv[1]) if z >= LINEAGE_Z]
