"""Face detection, face fingerprints and grouping faces into people. All on-device (OpenCV YuNet + SFace)."""
import hashlib
import threading

import numpy as np

from . import config, db

# SFace cosine similarity: OpenCV's suggested same-person threshold is 0.363. We stay a little
# stricter, because merging two people is one click but untangling a wrong group is tedious.
ASSIGN_THRESHOLD = 0.42   # new face joins an existing person
LINK_THRESHOLD = 0.45     # an unassigned face joins a forming group of new faces
SUGGEST_THRESHOLD = 0.30  # below the bar for grouping, but worth asking "is this them too?"
MIN_SCORE = 0.85          # detector confidence
LARGE_FACE_SCORE = 0.7    # ...relaxed for faces filling much of the frame (selfies in coloured stage light)
LARGE_FACE_SHARE = 0.12   # a face this wide, relative to the photo's short side, counts as large
MIN_FACE_PX = 36          # smaller faces are too blurry to recognise reliably
DETECT_SIZE = 1280        # long edge the detector sees
THUMB_SIZE = 160
THUMB_MARGIN = 1.5        # face thumbnails show the face box enlarged by this factor
DARK_BRIGHTNESS = 70      # photos darker than this (mean 0-255) are also searched brightened

# FER+ output order.
EXPRESSIONS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
EXPRESSION_EMOJI = {"neutral": "😐", "happiness": "😊", "surprise": "😮", "sadness": "😢",
                    "anger": "😠", "disgust": "🤢", "fear": "😨", "contempt": "😒"}


def _brightened(bgr):
    """Lifted copies of a dark photo: faces in shadow or low-key light are often only found in these."""
    import cv2

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(3.0, (8, 8)).apply(lab[:, :, 0])
    gamma = (255 * (np.arange(256) / 255.0) ** 0.5).astype(np.uint8)
    return [cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.LUT(bgr, gamma)]


def _strongest(found):
    """One detection per face: the most confident of overlapping boxes from the different copies."""
    keep = []
    for score, f, src in sorted(found, key=lambda t: -t[0]):
        x, y, w, h = (float(v) for v in f[:4])
        if all(_iou((x, y, w, h), tuple(float(v) for v in k[1][:4])) < 0.3 for k in keep):
            keep.append((score, f, src))
    return keep


def _iou(a, b):
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter or 1)


class FaceEngine:
    def __init__(self):
        self._local = threading.local()
        self._ready_lock = threading.Lock()
        self._expr = None
        self.state = "not loaded" if config.FACES else "off"

    @property
    def enabled(self):
        return config.FACES and not self.state.startswith("unavailable")

    def _ensure_models(self):
        with self._ready_lock:
            if self.state == "ready":
                return
            config.FACE_DIR.mkdir(parents=True, exist_ok=True)
            for spec in config.FACE_MODELS.values():
                path = config.FACE_DIR / spec["file"]
                if path.exists() and _sha256(path) == spec["sha256"]:
                    continue
                self.state = "downloading face models (first run only)"
                tmp = path.with_suffix(".part")
                download(spec["url"], tmp)
                if _sha256(tmp) != spec["sha256"]:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"checksum mismatch for {spec['file']}")
                tmp.replace(path)
            self.state = "ready"

    def _models(self):
        """OpenCV face models are not thread-safe, so each indexing thread gets its own pair."""
        m = getattr(self._local, "models", None)
        if m is None:
            import cv2

            try:
                cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
            except AttributeError:
                pass
            self._ensure_models()
            det = cv2.FaceDetectorYN.create(
                str(config.FACE_DIR / config.FACE_MODELS["detector"]["file"]), "", (320, 320), LARGE_FACE_SCORE
            )
            rec = cv2.FaceRecognizerSF.create(str(config.FACE_DIR / config.FACE_MODELS["recognizer"]["file"]), "")
            m = self._local.models = (det, rec)
        return m

    def detect(self, im):
        """Faces in a PIL RGB image: [{box (fractions), score, embedding, thumb (PIL)}]."""
        if not self.enabled:
            return []
        try:
            det, rec = self._models()
        except Exception as e:
            self.state = f"unavailable: {e}"
            return []
        from PIL import Image as PILImage

        im = im.copy()
        im.thumbnail((DETECT_SIZE, DETECT_SIZE))
        bgr = np.ascontiguousarray(np.asarray(im)[:, :, ::-1])
        h, w = bgr.shape[:2]
        det.setInputSize((w, h))
        found = []
        for src in [bgr] + (_brightened(bgr) if bgr.mean() < DARK_BRIGHTNESS else []):
            _, fs = det.detect(src)
            for f in fs if fs is not None else []:
                fw, score = float(f[2]), float(f[-1])
                large = fw >= LARGE_FACE_SHARE * min(w, h)
                if score >= (LARGE_FACE_SCORE if large else MIN_SCORE) and min(fw, float(f[3])) >= MIN_FACE_PX:
                    found.append((score, f, src))
        out = []
        for score, f, src in _strongest(found):
            x, y, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
            emb = rec.feature(rec.alignCrop(src, f)).reshape(-1).astype(np.float32)
            emb /= np.linalg.norm(emb) or 1
            # A square crop with some margin, for the round avatars in the UI.
            side = max(fw, fh) * THUMB_MARGIN
            cx, cy = x + fw / 2, y + fh / 2
            box = (max(0, cx - side / 2), max(0, cy - side / 2), min(w, cx + side / 2), min(h, cy + side / 2))
            thumb = PILImage.fromarray(np.ascontiguousarray(src[:, :, ::-1])).crop(tuple(int(v) for v in box))
            thumb.thumbnail((THUMB_SIZE, THUMB_SIZE))
            out.append({
                "box": (max(0.0, x / w), max(0.0, y / h), fw / w, fh / h),
                "score": score,
                "embedding": emb,
                "thumb": thumb,
            })
        return out


    def expressions(self, thumbs):
        """FER+ probabilities (n, 8) for face thumbnails. The face is the thumbnail's centre."""
        if not self.enabled or not thumbs:
            return None
        if self._expr is None:
            import onnxruntime as ort

            self._ensure_models()
            self._expr = ort.InferenceSession(
                str(config.FACE_DIR / config.FACE_MODELS["expression"]["file"]), providers=["CPUExecutionProvider"]
            )
        name = self._expr.get_inputs()[0].name
        out = []
        for t in thumbs:
            w, h = t.size
            mx, my = w * (1 - 1 / THUMB_MARGIN) / 2, h * (1 - 1 / THUMB_MARGIN) / 2
            face = t.crop((mx, my, w - mx, h - my)).convert("L").resize((64, 64))
            logits = self._expr.run(None, {name: np.asarray(face, dtype=np.float32)[None, None]})[0][0]
            p = np.exp(logits - logits.max())
            out.append(p / p.sum())
        return np.stack(out)


def download(url, dest):
    """Fetch a model file. Uses requests' own certificate bundle, because python.org's macOS Python
    has no trusted certificates until 'Install Certificates.command' has been run."""
    import requests

    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def face_thumb_path(face_id: int):
    return config.FACE_THUMB_DIR / f"{face_id % 256:02x}" / f"{face_id}.webp"


CARRY_IOU = 0.4        # a re-detected face in the same place...
CARRY_SIM = 0.5        # ...that still looks like the same face keeps its person


def save_faces(conn, photo_id: int, faces, previous=()):
    """Insert detected faces for one photo (inside the caller's transaction) and write their thumbnails.

    `previous` are the photo's faces from before it was read again (rows with box, embedding, person_id,
    locked): a face found in the same place that still looks the same keeps its person, so re-reading a
    photo (an edited or re-synced file, a new Lumen version) never loses the names you gave."""
    prev = [dict(r) for r in previous]
    for f in faces:
        x, y, w, h = f["box"]
        emb = f["embedding"].astype(np.float16)
        person, locked = None, 0
        best = max(prev, key=lambda r: _iou((x, y, w, h), (r["x"], r["y"], r["w"], r["h"])), default=None)
        if best is not None and _iou((x, y, w, h), (best["x"], best["y"], best["w"], best["h"])) >= CARRY_IOU:
            a, b = _unit(emb.astype(np.float32)), _unit(_emb(best["embedding"]))
            if a.shape == b.shape and float(a @ b) >= CARRY_SIM:
                person, locked = best["person_id"], best["locked"]
                prev.remove(best)
        fid = conn.execute(
            "INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id, locked) VALUES(?,?,?,?,?,?,?,?,?)",
            (photo_id, x, y, w, h, f["score"], emb.tobytes(), person, locked),
        ).lastrowid
        p = face_thumb_path(fid)
        p.parent.mkdir(parents=True, exist_ok=True)
        f["thumb"].save(p, "WEBP", quality=85)


def delete_face_thumbs(face_ids):
    for fid in face_ids:
        face_thumb_path(fid).unlink(missing_ok=True)


def _emb(blob):
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-8)


def cluster_new_faces(kind="person", assign=ASSIGN_THRESHOLD, link=LINK_THRESHOLD):
    """Assign unassigned faces to people. Existing people stay put; only new faces move.

    1. A face close enough to an existing person's centre joins that person.
    2. The rest are grouped with each other; every group of two or more becomes a new,
       unnamed person. Lone faces wait for company.

    Repeated until nothing moves: a person's centre shifts as faces join, and a face left out
    earlier may now be close enough, so the result doesn't depend on which photos came first.
    """
    moved = 0
    for _ in range(5):
        n = _cluster_pass(kind, assign, link)
        moved += n
        if not n:
            break
    return moved


def _cluster_pass(kind, assign, link):
    loose = db.q("SELECT id, embedding FROM faces WHERE person_id IS NULL AND locked=0 AND kind=? "
                 "ORDER BY score DESC", (kind,))
    if not loose:
        return 0
    ids = np.array([r["id"] for r in loose])
    vecs = _unit(np.stack([_emb(r["embedding"]) for r in loose]))
    assignments = {}

    people = db.q("SELECT person_id, embedding FROM faces WHERE person_id IS NOT NULL AND kind=?", (kind,))
    if people:
        pids = np.array([r["person_id"] for r in people])
        pvecs = np.stack([_emb(r["embedding"]) for r in people])
        uniq = np.unique(pids)
        centres = _unit(np.stack([pvecs[pids == p].mean(0) for p in uniq]))
        sims = vecs @ centres.T
        best = sims.argmax(1)
        for i in np.nonzero(sims[np.arange(len(ids)), best] >= assign)[0]:
            assignments[int(ids[i])] = int(uniq[best[i]])

    # Greedy centroid ("leader") clustering: unlike single-link it doesn't chain different
    # people together through a series of look-alike faces.
    rest = [i for i, fid in enumerate(ids) if int(fid) not in assignments]
    sums = np.zeros((max(len(rest), 1), vecs.shape[1]), dtype=np.float32)
    centres = np.zeros_like(sums)
    members = []
    for i in rest:
        v = vecs[i]
        k = len(members)
        if k:
            sims = centres[:k] @ v
            j = int(sims.argmax())
            if sims[j] >= link:
                members[j].append(int(ids[i]))
                sums[j] += v
                centres[j] = sums[j] / (np.linalg.norm(sums[j]) + 1e-8)
                continue
        members.append([int(ids[i])])
        sums[k] = v
        centres[k] = v
    new_groups = [g for g in members if len(g) >= 2]

    with db.tx() as c:
        c.executemany("UPDATE faces SET person_id=? WHERE id=?", [(p, f) for f, p in assignments.items()])
        for g in new_groups:
            pid = c.execute("INSERT INTO persons(created_at, kind) VALUES(?, ?)", (db.now(), kind)).lastrowid
            c.executemany("UPDATE faces SET person_id=? WHERE id=?", [(pid, f) for f in g])
    return len(assignments) + sum(len(g) for g in new_groups)


def suggestions(person_id: int, limit=24):
    """Ungrouped faces that look somewhat like this person: tilted, grimacing, dimly lit or
    years-apart faces often miss the automatic bar. Faces in photos they're already in are skipped."""
    own = db.q("SELECT embedding, photo_id, locked FROM faces WHERE person_id=? AND kind='person'", (person_id,))
    if not own:
        return []
    # Compared with the faces grouped automatically, so a confirmed odd one out (a grimace, a
    # ghosted double exposure) doesn't pull in strangers who resemble it.
    sure = [r for r in own if not r["locked"]] or own
    centre = _unit(np.stack([_emb(r["embedding"]) for r in sure]).mean(0))
    seen = {r["photo_id"] for r in own}
    loose = [r for r in db.q("SELECT f.id, f.photo_id, f.embedding FROM faces f JOIN photos p ON p.id=f.photo_id "
                             "WHERE f.person_id IS NULL AND f.locked=0 AND f.kind='person' AND p.status='ready'")
             if r["photo_id"] not in seen]
    if not loose:
        return []
    sims = _unit(np.stack([_emb(r["embedding"]) for r in loose])) @ centre
    out = [{"face_id": r["id"], "photo_id": r["photo_id"], "similarity": round(float(s), 3)}
           for r, s in zip(loose, sims) if s >= SUGGEST_THRESHOLD]
    return sorted(out, key=lambda d: -d["similarity"])[:limit]


def person_photo_ids(person_id: int):
    return [r["photo_id"] for r in db.q(
        "SELECT DISTINCT f.photo_id FROM faces f JOIN photos p ON p.id=f.photo_id "
        "WHERE f.person_id=? AND p.status='ready' ORDER BY p.taken_at DESC", (person_id,))]


def score_expressions(limit=512):
    """Read the expression of faces that don't have one yet, from their thumbnails. Returns how many."""
    from PIL import Image

    rows = db.q("SELECT id FROM faces WHERE expr_probs IS NULL AND kind='person' LIMIT ?", (limit,))
    if not rows or not engine.enabled:
        return 0
    ids, thumbs = [], []
    for r in rows:
        try:
            with Image.open(face_thumb_path(r["id"])) as im:
                thumbs.append(im.convert("RGB"))
            ids.append(r["id"])
        except OSError:
            ids.append(r["id"])
            thumbs.append(None)
    ok = [(i, t) for i, t in zip(ids, thumbs) if t is not None]
    probs = engine.expressions([t for _, t in ok]) if ok else None
    if ok and probs is None:
        return 0
    with db.tx() as c:
        c.executemany("UPDATE faces SET expr_probs=? WHERE id=?",
                      [(p.astype(np.float16).tobytes(), i) for (i, _), p in zip(ok, probs if ok else [])])
        # Missing thumbnail: neutral, so we don't retry forever.
        neutral = np.eye(len(EXPRESSIONS), dtype=np.float16)[0].tobytes()
        c.executemany("UPDATE faces SET expr_probs=? WHERE id=?",
                      [(neutral, i) for i, t in zip(ids, thumbs) if t is None])
    from . import quality

    quality.invalidate()
    return len(rows)


def probability(blob, label):
    if not blob:
        return 0.0
    return float(np.frombuffer(blob, dtype=np.float16)[EXPRESSIONS.index(label)])


def expression_of(blob):
    """(label, probability) of the dominant expression, or (None, 0)."""
    if not blob:
        return None, 0.0
    p = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
    i = int(p.argmax())
    return EXPRESSIONS[i], float(p[i])


def cover_face(person_id: int):
    row = db.one(
        "SELECT COALESCE((SELECT cover_face_id FROM persons WHERE id=? AND cover_face_id IN "
        "(SELECT id FROM faces WHERE person_id=?)), "
        "(SELECT id FROM faces WHERE person_id=? ORDER BY score * w DESC LIMIT 1)) fid",
        (person_id, person_id, person_id),
    )
    return row["fid"] if row else None


engine = FaceEngine()
