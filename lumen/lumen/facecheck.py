"""Are the faces in a photo sharp, and are their eyes open?

Measured once per face, on the face thumbnail Lumen already keeps (no need to reopen originals):

- sharpness: the detail in the face itself (variance of the Laplacian on the face, at a fixed
  size), so a photo whose background is sharp but whose subject is soft is caught;
- eyes: how open the eyes are, 0 (closed) to 1 (open), from MediaPipe's face landmarker
  (1 - its "eye blink" score). A downward glance lowers the lids as much as a blink, so "closed"
  means "eyes closed or looking down". Optional: without the mediapipe package, eyes stay unknown.

These feed the best-shot score (quality.py), the choice of the best photo in a burst, and the
viewer and culling view ("Eyes closed", "Face soft").
"""
import threading

import numpy as np

from . import config, db, faces

LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
                  "face_landmarker.task")
LANDMARKER_FILE = "face_landmarker.task"
# Openness below this reads as "eyes closed or looking down". MediaPipe can't tell a blink from a
# downward glance (both lower the lids), so the words say both. Measured (README): catches 92% of
# closed eyes, flags no open-eyed frontal faces, and 11% of real candid faces, nearly all looking down.
EYES_CLOSED = 0.4
FACE_SIZE = 96           # faces are compared at this size, so big and small faces are on one scale


class _Eyes:
    def __init__(self):
        self._lock = threading.Lock()
        self._lm = None
        self.state = "not loaded"

    def openness(self, im):
        """0 (closed) .. 1 (open) for the main face of a face thumbnail, or None if unknown."""
        lm = self._load()
        if lm is None:
            return None
        import mediapipe as mp

        rgb = np.ascontiguousarray(np.asarray(im.convert("RGB")))
        with self._lock:                      # the landmarker isn't thread-safe
            r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not r.face_blendshapes:
            return None
        b = {c.category_name: c.score for c in r.face_blendshapes[0]}
        return float(1 - max(b.get("eyeBlinkLeft", 0.0), b.get("eyeBlinkRight", 0.0)))

    def _load(self):
        with self._lock:
            if self._lm is not None or self.state.startswith("unavailable"):
                return self._lm
            try:
                from mediapipe.tasks.python import BaseOptions, vision

                path = config.FACE_DIR / LANDMARKER_FILE
                if not path.exists():
                    self.state = "downloading the eye model (first run only)"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".part")
                    faces.download(LANDMARKER_URL, tmp)
                    tmp.replace(path)
                self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(path)), output_face_blendshapes=True, num_faces=1))
                self.state = "ready"
            except Exception as e:     # no mediapipe, no network, unsupported system...
                self.state = f"unavailable: {type(e).__name__}: {e}"[:200]
            return self._lm


eyes = _Eyes()


@__import__("atexit").register
def _close():
    """Close the landmarker before Python shuts down, or MediaPipe complains while tearing down."""
    lm, eyes._lm = eyes._lm, None
    if lm is not None:
        try:
            lm.close()
        except Exception:
            pass


def face_crop(thumb):
    """The face itself inside a thumbnail (thumbnails show the face box enlarged by THUMB_MARGIN)."""
    w, h = thumb.size
    mx, my = w * (1 - 1 / faces.THUMB_MARGIN) / 2, h * (1 - 1 / faces.THUMB_MARGIN) / 2
    return thumb.crop((mx, my, w - mx, h - my))


def sharpness(thumb) -> float:
    """log(1 + variance of the Laplacian) of the face at a fixed size: higher is sharper."""
    import cv2

    g = np.asarray(face_crop(thumb).convert("L").resize((FACE_SIZE, FACE_SIZE)), dtype=np.float32)
    return float(np.log1p(cv2.Laplacian(g, cv2.CV_32F).var()))


def run_pending(limit=256, should_stop=lambda: False) -> int:
    """Check faces that haven't been checked yet. Returns how many were looked at."""
    from PIL import Image

    rows = db.q("SELECT id FROM faces WHERE kind='person' AND fq_v=0 LIMIT ?", (limit,))
    done = []
    for r in rows:
        if should_stop():
            break
        sharp = open_ = None
        try:
            with Image.open(faces.face_thumb_path(r["id"])) as im:
                im = im.convert("RGB")
            sharp = sharpness(im)
            open_ = eyes.openness(im)
        except OSError:
            pass                          # thumbnail gone: leave unknown, don't retry forever
        done.append((sharp, open_, r["id"]))
    if done:
        with db.tx() as c:
            c.executemany("UPDATE faces SET sharp=?, eyes=?, fq_v=1 WHERE id=?", done)
        from . import quality

        quality.invalidate()
    return len(done)


_stats = {"key": None, "med": 0.0, "mad": 1.0}


def sharpness_z(values):
    """Face sharpness as a robust z-score against all faces in the library (0 = typical)."""
    key = db.one("SELECT COUNT(*) n, SUM(sharp) s FROM faces WHERE sharp IS NOT NULL")
    key = (key["n"], key["s"])
    if _stats["key"] != key:
        s = np.array([r["sharp"] for r in db.q("SELECT sharp FROM faces WHERE sharp IS NOT NULL")], dtype=float)
        med = float(np.median(s)) if len(s) else 0.0
        mad = float(np.median(np.abs(s - med)) * 1.4826) if len(s) > 2 else 1.0
        _stats.update(key=key, med=med, mad=max(mad, 1e-3))
    return (np.asarray(values, dtype=float) - _stats["med"]) / _stats["mad"]


def verdict(sharp, eyes_open):
    """Plain words for one face: (sharpness word or None, eyes word or None)."""
    s = None
    if sharp is not None:
        z = float(sharpness_z([sharp])[0])
        s = "sharp" if z >= -0.5 else "slightly soft" if z >= -1.5 else "soft"
    e = None if eyes_open is None else ("eyes closed or looking down" if eyes_open < EYES_CLOSED else "eyes open")
    return s, e
