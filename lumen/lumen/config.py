"""Paths and tunables. Everything Lumen writes lives under LUMEN_HOME (default ~/.lumen)."""
import os
from pathlib import Path

HOME = Path(os.environ.get("LUMEN_HOME", Path.home() / ".lumen")).expanduser()
DB_PATH = HOME / "lumen.db"
THUMB_DIR = HOME / "previews"
MODEL_DIR = HOME / "models"

# Long edge of the smart previews shown in grids and collections.
PREVIEW_SIZE = 512
PREVIEW_QUALITY = 82

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff",
    ".heic", ".heif", ".avif",
}

# Photo-app libraries are folders full of caches; inside them only these subfolders hold originals.
LIBRARY_ORIGINALS = {
    ".photoslibrary": ("originals", "Masters"),   # Apple Photos (Masters: libraries from before macOS 10.15)
    ".photolibrary": ("Masters",),                # iPhoto
    ".aplibrary": ("Masters",),                   # Aperture
}
# Caches and system folders that only hold copies or thumbnails.
SKIP_DIRS = {"@eaDir", "$RECYCLE.BIN", "System Volume Information", "#recycle"}
SKIP_DIR_SUFFIXES = (".lrdata",)                  # Lightroom previews and smart previews

VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".3gp", ".webm", ".mkv", ".avi", ".mts", ".m2ts"}
from . import raw as _raw  # noqa: E402

if _raw.AVAILABLE:                      # camera RAW files, read through their embedded preview
    IMAGE_EXTENSIONS = IMAGE_EXTENSIONS | _raw.EXTENSIONS
MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
VIDEO_SAMPLE_SECONDS = 5     # one frame every this many seconds...
VIDEO_MAX_FRAMES = 12        # ...but no more than this many per video

# Models the user can choose between in Settings. Image and text halves must share a space.
MODELS = {
    "siglip2": {
        "label": "SigLIP 2 · multilingual",
        "description": "Best understanding, understands Greek and ~100 other languages. ~1.5 GB download.",
        "download_gb": 1.5,
        "image": "google/siglip2-base-patch16-224",
        "text": "google/siglip2-base-patch16-224",
    },
    # Not built into fastembed; embedder.register_models() adds it. "hf" is the onnx-community
    # export and *_file pick the weights. Keep these at fp16 or fp32: the int8 files lose several
    # points of accuracy (Large) or break completely (So400m), see tools/compare_models.py.
    "siglip2-large": {
        "label": "SigLIP 2 Large · a little sharper, much slower",
        "description": "About 2 points better at finding the right photo, but indexes roughly 4x slower than "
                       "SigLIP 2 base. Only worth it if you don't mind a long first index. ~1.8 GB download.",
        "image": "google/siglip2-large-patch16-256",
        "text": "google/siglip2-large-patch16-256",
        "hf": "onnx-community/siglip2-large-patch16-256-ONNX",
        "dim": 1024,
        "vision_file": "onnx/vision_model_fp16.onnx",
        "text_file": "onnx/text_model_fp16.onnx",
        "vision_gb": 0.63, "text_gb": 1.13,
        "download_gb": 1.8,
    },
    "clip": {
        "label": "CLIP ViT-B/32 · fast",
        "description": "Lighter and roughly 2x faster to index. English queries only. ~0.6 GB download.",
        "download_gb": 0.6,
        "image": "Qdrant/clip-ViT-B-32-vision",
        "text": "Qdrant/clip-ViT-B-32-text",
    },
}
DEFAULT_MODEL = os.environ.get("LUMEN_MODEL", "siglip2")

# Search shows the same picture saved several times once (LUMEN_COLLAPSE_COPIES=0 shows every copy).
COLLAPSE_COPIES = os.environ.get("LUMEN_COLLAPSE_COPIES", "1") != "0"

# "fastembed" for real use; "fake" is a deterministic stand-in used by the tests.
EMBEDDER = os.environ.get("LUMEN_EMBEDDER", "fastembed")

BATCH_SIZE = 16
PORT = int(os.environ.get("LUMEN_PORT", "8765"))

# Bumped when indexing starts extracting something new (faces, places, fingerprints), so
# photos indexed by an older version get a quick catch-up pass instead of a full re-index.
META_VERSION = 10

# Face grouping and expressions. Small ONNX models (~75 MB) fetched once on first use.
FACES = os.environ.get("LUMEN_FACES", "1") != "0"
FACE_DIR = MODEL_DIR / "faces"
FACE_MODELS = {
    "detector": {
        "file": "face_detection_yunet_2023mar.onnx",
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
               "face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    },
    "recognizer": {
        "file": "face_recognition_sface_2021dec.onnx",
        "url": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
               "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    },
    "expression": {  # FER+ facial expression classifier (ONNX Model Zoo)
        "file": "emotion-ferplus-8.onnx",
        "url": "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/"
               "body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        "sha256": "a2a2ba6a335a3b29c21acb6272f962bd3d47f84952aaffa03b60986e04efa61c",
    },
}
FACE_THUMB_DIR = THUMB_DIR / "faces"

# Reading text in photos. Latin-script languages (and Chinese/Japanese) come with the app; the
# Greek model (~10 MB) is fetched once on first use. LUMEN_OCR_GREEK=0 skips it.
OCR_DIR = MODEL_DIR / "ocr"
OCR_GREEK = os.environ.get("LUMEN_OCR_GREEK", "1") != "0"


def ensure_dirs():
    for d in (HOME, THUMB_DIR, MODEL_DIR, FACE_THUMB_DIR):
        d.mkdir(parents=True, exist_ok=True)
