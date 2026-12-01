"""The vibe of a photo, and photos with the same or the opposite vibe (roadmap milestones 6 and 12).

A photo's vibe signature is how strongly it shows each emotion (the learned prototypes in
feelings.py), each kind of movement, framing, atmosphere and composition (signals.py), as z-scores
against the library. "More with this vibe" ranks photos whose signature is closest; with
"vibe and subject" the photos must also look alike. "Visual counterpoint" keeps what the photo is of
and turns the vibe around: the same kind of place or subject, with the opposite feeling and energy.
"""
import threading

import numpy as np

from . import db, embedder, feelings, signals
from .vectors import index

FAMILIES = ("motion", "framing", "mood", "comp")
EMOTIONS = ["amusement", "awe", "contentment", "excitement", "anger", "disgust", "fear", "sadness"]
# Emotions weigh more than the other labels in a signature. Chosen on EmoSet (55.8% visual similarity ->
# 61.0% of the 10 nearest sharing the emotion at 3; more barely helps) and checked on Emotion6 (README).
EMOTION_WEIGHT = 3.0
BURST_SECONDS = 300          # photos taken this close to the source are left out (same moment)

_cache = {"key": None}
_lock = threading.Lock()


def _robust(S):
    med = np.median(S, 0)
    mad = np.maximum(np.median(np.abs(S - med), 0) * 1.4826, 1e-6)
    return (S - med) / mad


def signature_matrix(mat, model_key, signal_vectors=None):
    """(n, d) vibe signatures for image vectors `mat`: emotion prototypes for this model (if any) and
    the signal labels, each as a robust z-score over `mat`, clipped, then each row unit-normalised."""
    cols = []
    proto = feelings._protos.get("data")
    if proto is None:
        feelings.prototype("", model_key)              # loads the file
        proto = feelings._protos.get("data", {})
    P = [proto[f"{model_key}:{e}"] for e in EMOTIONS if f"{model_key}:{e}" in proto]
    if P and len(P[0]) == mat.shape[1]:
        cols.append(_robust(mat @ np.stack(P).T) * EMOTION_WEIGHT)
    vecs = signal_vectors or signals._vectors()
    keys = [k for k in vecs if k[0] in FAMILIES]
    cols.append(_robust(mat @ np.stack([vecs[k] for k in keys]).T))
    V = np.clip(np.concatenate(cols, axis=1), -3 * EMOTION_WEIGHT, 3 * EMOTION_WEIGHT)
    V = V - V.mean(0)
    return V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)


def _state():
    with _lock:
        key = (index.version, embedder.get().key)
        if _cache["key"] != key:
            ids, mat = index.snapshot()
            V = signature_matrix(mat, embedder.get().key) if len(ids) else np.zeros((0, 1))
            _cache.update(key=key, ids=ids, pos={int(i): k for k, i in enumerate(ids)}, V=V)
        return _cache


def _taken(ids):
    # Only real capture times: a folder of copied or exported files shares one file date.
    rows = dict(db.q("SELECT id, taken_at FROM photos WHERE status='ready' AND date_source IN ('camera', 'filename')"))
    return np.array([rows.get(int(i)) or np.nan for i in ids], dtype=float)


def _rank(score, ids, src_k, limit):
    t = _taken(ids)
    near = np.abs(t - t[src_k]) < BURST_SECONDS if not np.isnan(t[src_k]) else np.zeros(len(ids), bool)
    score = np.where(near, -np.inf, score)
    score[src_k] = -np.inf
    top = np.argsort(-score)[:limit]
    return [{"id": int(ids[k]), "score": round(float(score[k]), 3)} for k in top if np.isfinite(score[k])]


def similar_vibe(photo_id, mode="vibe_only", limit=60):
    """Photos with the closest vibe. mode "vibe_and_subject" also asks that they look alike."""
    st = _state()
    k = st["pos"].get(int(photo_id))
    if k is None:
        return []
    ids, mat = index.snapshot()
    s = st["V"] @ st["V"][k]
    if mode == "vibe_and_subject":
        look = mat @ mat[k]
        s = 0.5 * _robust(s[:, None])[:, 0] + 0.5 * _robust(look[:, None])[:, 0]
    return _rank(s, ids, k, limit)


def counterpoint(photo_id, limit=60):
    """Same kind of subject or place, opposite vibe."""
    st = _state()
    k = st["pos"].get(int(photo_id))
    if k is None:
        return []
    ids, mat = index.snapshot()
    look = _robust((mat @ mat[k])[:, None])[:, 0]
    vibe = _robust((st["V"] @ st["V"][k])[:, None])[:, 0]
    # must look related (top of the library for content), then the more opposite the vibe the better
    s = np.where(look >= 1.5, np.clip(look, 0, 4) * 0.4 - vibe, -np.inf)
    return _rank(s, ids, k, limit)
