"""Turns images and text into vectors in one shared space, entirely on this machine."""
import functools
import hashlib
import os
import threading

import numpy as np

from . import config

# Short queries work better phrased like a caption; we average a few phrasings.
TEMPLATES = ["a photo of {}.", "{}", "a picture showing {}."]


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


ACCELERATORS = [
    ("CUDAExecutionProvider", "NVIDIA GPU (CUDA)"),
    ("DmlExecutionProvider", "GPU (DirectML)"),
    ("CoreMLExecutionProvider", "Apple Neural Engine / GPU (Core ML)"),
]


def pick_device():
    """(onnxruntime providers, human label) for the fastest hardware available, honouring the
    'device' setting (auto | cpu)."""
    from . import db

    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
    except Exception:
        available = []
    if (db.get_setting("device") or os.environ.get("LUMEN_DEVICE", "auto")) != "cpu":
        for provider, label in ACCELERATORS:
            if provider in available:
                return [provider, "CPUExecutionProvider"], label
    return ["CPUExecutionProvider"], "CPU"


def register_models():
    """Teach fastembed the SigLIP 2 exports it doesn't list (Large, So400m). They use the same
    towers and output names as the built-in base model, so its classes handle them unchanged."""
    from fastembed.common.model_description import DenseModelDescription, ModelSource
    from fastembed.image import siglip_embedding as image_mod
    from fastembed.text import siglip_embedding as text_mod

    for spec in config.MODELS.values():
        if "hf" not in spec:
            continue
        for mod, name, file_key, gb_key, extra_key in (
                (image_mod, spec["image"], "vision_file", "vision_gb", "vision_extra"),
                (text_mod, spec["text"], "text_file", "text_gb", "text_extra")):
            if any(m.model == name for m in mod.supported_siglip_models):
                continue
            mod.supported_siglip_models.append(DenseModelDescription(
                model=name, dim=spec["dim"], license="apache-2.0", size_in_GB=spec[gb_key],
                description="SigLIP 2 (onnx-community export)",
                sources=ModelSource(hf=spec["hf"]), model_file=spec[file_key],
                additional_files=list(spec.get(extra_key, []))))


class ModelUnavailable(RuntimeError):
    """The image model couldn't be loaded (still downloading, or failed). Pages that need it say so."""


_downloads = {}          # model key -> bytes in the model folder when its download started


def _folder_bytes() -> int:
    total = 0
    for dirpath, _, files in os.walk(config.MODEL_DIR):
        for f in files:
            full = os.path.join(dirpath, f)
            try:
                if not os.path.islink(full):        # the cache links each file under a second name
                    total += os.path.getsize(full)
            except OSError:
                pass
    return total


def download_progress():
    """{key: MB fetched so far} for models being downloaded or loaded now."""
    if not _downloads:
        return {}
    now = _folder_bytes()
    return {k: max(0, round((now - start) / 1e6)) for k, start in list(_downloads.items())}


class FastEmbedder:
    def __init__(self, model_key: str):
        spec = config.MODELS[model_key]
        self.key = model_key
        self.spec = spec
        self._image = None
        self._text = None
        self._lock = threading.Lock()
        self.state = "not loaded"
        self.loading = False
        self.device = "CPU"
        self.batch_size = config.BATCH_SIZE

    def _ready(self):
        return self._image is not None and self._text is not None

    def _load(self, force_cpu=False):
        """Load both halves of the model. They are put in place together, so another thread never
        sees one without the other (a half-loaded model made every page that needs text fail)."""
        if self._ready() and not force_cpu:
            return
        with self._lock:
            if self._ready() and (not force_cpu or self.device.startswith("CPU")):
                return
            from fastembed import ImageEmbedding, TextEmbedding

            register_models()
            self.loading = True
            self.state = "downloading / loading model (first run only)"
            _downloads[self.key] = _folder_bytes()
            providers, label = (["CPUExecutionProvider"], "CPU") if force_cpu else pick_device()
            try:
                cache = str(config.MODEL_DIR)
                try:
                    image = ImageEmbedding(self.spec["image"], cache_dir=cache, providers=providers)
                    text = TextEmbedding(self.spec["text"], cache_dir=cache, providers=providers)
                except Exception:
                    if providers == ["CPUExecutionProvider"]:
                        raise
                    # The accelerator wouldn't take the model; the CPU always will.
                    providers, label = ["CPUExecutionProvider"], "CPU (accelerator unavailable)"
                    image = ImageEmbedding(self.spec["image"], cache_dir=cache, providers=providers)
                    text = TextEmbedding(self.spec["text"], cache_dir=cache, providers=providers)
                self._image, self._text = image, text
                self.device = label
                self.batch_size = config.BATCH_SIZE * (4 if providers[0] != "CPUExecutionProvider" else 1)
                self.state = "ready"
            except Exception as e:
                self.state = f"failed to load: {e}"
                raise ModelUnavailable(f"The image model couldn't be loaded ({type(e).__name__}: {e})") from e
            finally:
                self.loading = False
                _downloads.pop(self.key, None)

    def _retry_on_cpu(self, fn):
        try:
            return fn()
        except Exception:
            if self.device.startswith("CPU"):
                raise
            # Some accelerators fail on particular inputs at run time: fall back for good. The
            # working pair is swapped for a CPU one in a single step, never left empty.
            self._load(force_cpu=True)
            return fn()

    def embed_images(self, images) -> np.ndarray:
        self._load()
        images = list(images)
        return self._retry_on_cpu(
            lambda: _normalize(np.stack(list(self._image.embed(images, batch_size=self.batch_size)))))

    def embed_texts(self, texts) -> np.ndarray:
        """Vectors for texts. Lumen asks about the same few hundred phrases (tags, feelings, styles,
        quality) on every start, so what the model makes of each is kept on disk: pages open at once,
        even before the model has loaded, and new phrases are worked out together in one batch."""
        texts = list(texts)
        have = _text_store.get(self.key, texts)
        missing = [t for t in dict.fromkeys(texts) if t not in have]
        if missing:
            self._load()
            vecs = self._retry_on_cpu(
                lambda: _normalize(np.stack(list(self._text.embed(missing, batch_size=64)))))
            _text_store.put(self.key, missing, vecs)
            have.update(zip(missing, vecs))
        return np.stack([have[t] for t in texts])


class _TextStore:
    """Text vectors kept in the database between runs, with an in-memory copy per model."""

    def __init__(self):
        self._mem = {}
        self._lock = threading.Lock()

    def _model(self, key):
        from . import db

        with self._lock:
            if key not in self._mem:
                try:
                    rows = db.q("SELECT text, vec FROM text_vectors WHERE model=?", (key,))
                    self._mem[key] = {r["text"]: np.frombuffer(r["vec"], np.float32) for r in rows}
                except Exception:
                    self._mem[key] = {}
            return self._mem[key]

    def get(self, key, texts):
        m = self._model(key)
        return {t: m[t] for t in texts if t in m}

    def put(self, key, texts, vecs):
        from . import db

        m = self._model(key)
        vecs = np.asarray(vecs, np.float32)
        for t, v in zip(texts, vecs):
            m[t] = v
        try:
            with db.tx() as c:
                c.executemany("INSERT OR REPLACE INTO text_vectors(model, text, vec) VALUES(?,?,?)",
                              [(key, t, v.tobytes()) for t, v in zip(texts, vecs)])
        except Exception:
            pass                                       # the copy in memory still works


_text_store = _TextStore()


class FakeEmbedder:
    """Deterministic stand-in for tests: images map to their average colour, text to colour words."""

    COLORS = {
        "red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1),
        "yellow": (1, 1, 0), "white": (1, 1, 1), "black": (0, 0, 0),
    }
    DIM = 16

    def __init__(self, model_key: str):
        self.key = model_key
        self.state = "ready"
        self.loading = False
        self.device = "CPU (test stand-in)"

    def _vec(self, rgb, seed: str):
        # Last dimension stays 0 for real content; text without colour words points only there,
        # so it scores every image the same (a neutral query, handy for testing re-ranking).
        h = np.frombuffer(hashlib.sha256(seed.encode()).digest()[: self.DIM - 4], dtype=np.uint8)
        noise = (h.astype(np.float32) / 255.0 - 0.5) * 0.05
        return np.concatenate([np.asarray(rgb, dtype=np.float32) + 0.05, noise, [0.0]])

    def embed_images(self, images) -> np.ndarray:
        out = []
        for im in images:
            arr = np.asarray(im.convert("RGB").resize((8, 8)), dtype=np.float32) / 255.0
            out.append(self._vec(arr.reshape(-1, 3).mean(0), str(arr.sum())))
        return _normalize(np.stack(out))

    def embed_texts(self, texts) -> np.ndarray:
        out = []
        for t in texts:
            rgb = np.zeros(3, dtype=np.float32)
            hits = [c for word, c in self.COLORS.items() if word in t.lower()]
            if not hits:
                out.append(np.eye(self.DIM, dtype=np.float32)[-1])
                continue
            for c in hits:
                rgb += c
            out.append(self._vec(rgb, t))
        return _normalize(np.stack(out))


_embedder = None
_embedder_lock = threading.Lock()


def get(model_key: str | None = None):
    global _embedder
    from . import db

    key = model_key or db.get_setting("model", config.DEFAULT_MODEL)
    with _embedder_lock:
        if _embedder is None or _embedder.key != key:
            cls = FakeEmbedder if config.EMBEDDER == "fake" else FastEmbedder
            _embedder = cls(key)
        return _embedder


def prepare(model_key: str):
    """Load a model (downloading it first if needed) without making it the active one."""
    inst = (FakeEmbedder if config.EMBEDDER == "fake" else FastEmbedder)(model_key)
    if hasattr(inst, "_load"):
        inst._load()
    return inst


def adopt(inst) -> None:
    """Make an already-loaded model the active one."""
    global _embedder
    with _embedder_lock:
        _embedder = inst


def embed_query(text: str) -> np.ndarray:
    """One normalized vector for a free-text query, averaged over caption-style phrasings."""
    return _cached_query(get().key, " ".join(text.split()))


@functools.lru_cache(maxsize=256)
def _cached_phrases(model_key: str, texts: tuple) -> np.ndarray:
    v = _normalize(get(model_key).embed_texts(list(texts)).mean(0))
    v.setflags(write=False)
    return v


def embed_phrases(texts) -> np.ndarray:
    """One normalized vector for several descriptive phrases, used as written (no caption templates)."""
    return _cached_phrases(get().key, tuple(" ".join(t.split()) for t in texts))


def embed_queries(texts) -> np.ndarray:
    texts = [" ".join(t.split()) for t in texts]
    e = get()
    if isinstance(e, FastEmbedder):
        # Work out every phrasing of every text in one batch; the per-text calls then find them ready.
        e.embed_texts([p for t in texts for p in _phrasings(t)])
    return np.stack([embed_query(t) for t in texts])


def _phrasings(text):
    return [t.format(text) for t in TEMPLATES] if len(text.split()) <= 6 else [text]


@functools.lru_cache(maxsize=512)
def _cached_query(model_key: str, text: str) -> np.ndarray:
    v = _normalize(get(model_key).embed_texts(_phrasings(text)).mean(0))
    v.setflags(write=False)
    return v
