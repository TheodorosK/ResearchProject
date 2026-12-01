import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter

from lumen import config, db, duplicates, facecheck, faces, indexer, quality
from lumen.server import app


def textured(seed=0, size=240):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).resize((size, size))


def test_a_blurred_face_is_less_sharp():
    sharp = textured()
    soft = sharp.filter(ImageFilter.GaussianBlur(3))
    assert facecheck.sharpness(sharp) > facecheck.sharpness(soft) + 1.0


def test_verdict_words(monkeypatch):
    monkeypatch.setattr(facecheck, "sharpness_z", lambda v: np.asarray(v, dtype=float))
    assert facecheck.verdict(0.0, 0.9) == ("sharp", "eyes open")
    assert facecheck.verdict(-1.0, 0.1) == ("slightly soft", "eyes closed or looking down")
    assert facecheck.verdict(-3.0, None) == ("soft", None)
    assert facecheck.verdict(None, None) == (None, None)


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def burst_shot(path, second, seed=3):
    im = textured(seed, 480).resize((640, 480))
    exif = im.getexif()
    exif.get_ifd(indexer.EXIF_IFD)[indexer.TAG_DATETIME_ORIGINAL] = f"2024:05:01 10:00:{second:02d}"
    im.save(path, exif=exif, quality=95)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("fc")
    # Three frames of one moment, a second apart, with the same picture: only their faces differ.
    # (each frame differs a little, as real burst frames do, so they're a burst rather than copies)
    for n, sec in (("fc_blink", 1), ("fc_open", 2), ("fc_soft", 3)):
        burst_shot(root / f"{n}.jpg", sec, seed=10 + sec)
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 3)(
            c.get("/api/status").json()))
        ids = {row["path"].replace("\\", "/").rsplit("/", 1)[-1][:-4]: row["id"]
               for row in db.q("SELECT id, path FROM photos WHERE path LIKE '%fc_%'")}
        emb = np.zeros(128, np.float16).tobytes()
        neutral = np.eye(len(faces.EXPRESSIONS), dtype=np.float16)[0].tobytes()
        with db.tx() as t:
            # a typical library of faces for the sharpness scale, then our three
            for k in range(30):
                t.execute("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, expr_probs, kind, sharp, fq_v) "
                          "VALUES(?,?,?,?,?,?,?,?, 'person', ?, 1)", (ids["fc_open"], .0, .0, .01, .01, .9, emb, neutral,
                                                                     5.0 + 0.1 * (k % 7)))
            for name, sharp, eyes in (("fc_blink", 5.6, 0.05), ("fc_open", 5.6, 0.95), ("fc_soft", 3.0, 0.95)):
                t.execute("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, expr_probs, kind, sharp, eyes, fq_v) "
                          "VALUES(?,?,?,?,?,?,?,?, 'person', ?, ?, 1)",
                          (ids[name], .3, .2, .3, .4, .99, emb, neutral, sharp, eyes))
        c.ids = ids
        yield c
        with db.tx() as t:
            t.execute(f"DELETE FROM faces WHERE photo_id IN ({','.join('?' * len(ids))})", list(ids.values()))
        c.delete(f"/api/folders/{r.json()['id']}")


def test_best_shot_prefers_open_eyes_and_sharp_faces(client):
    s = quality.scores()
    ids = client.ids
    assert s[ids["fc_open"]][0] > s[ids["fc_blink"]][0] + 0.5        # eyes closed costs
    assert s[ids["fc_open"]][0] > s[ids["fc_soft"]][0] + 0.5         # a soft face costs
    d = quality.face_detail()
    assert d[ids["fc_blink"]]["eyes"] < facecheck.EYES_CLOSED and d[ids["fc_soft"]]["sharp_z"] < -2


def test_the_burst_keeps_the_frame_with_open_eyes_and_a_sharp_face(client):
    ids = client.ids
    group = next(g for g in duplicates.find("bursts") if set(ids.values()) <= set(g["photo_ids"]))
    assert group["keep"] == ids["fc_open"]


def test_viewer_names_what_is_wrong_with_each_face(client):
    people = {name: client.get(f"/api/photos/{pid}").json()["people"] for name, pid in client.ids.items()}
    main = lambda name: max(people[name], key=lambda p: p["w"])        # noqa: E731
    assert main("fc_blink")["eyes"] == "eyes closed or looking down" and main("fc_blink")["focus"] == "sharp"
    assert main("fc_open")["eyes"] == "eyes open"
    assert main("fc_soft")["focus"] == "soft"


@pytest.mark.skipif(not config.FACES, reason="set LUMEN_TEST_FACE_MODELS to run face tests")
def test_real_face_is_checked(tmp_path):
    """With the face models: a real face gets a sharpness, and with MediaPipe an eye reading."""
    skimage = pytest.importorskip("skimage.data")
    astro = Image.fromarray(skimage.astronaut())
    found = faces.engine.detect(astro)
    assert found
    thumb = found[0]["thumb"]
    blurred = faces.engine.detect(astro.filter(ImageFilter.GaussianBlur(4)))
    assert facecheck.sharpness(thumb) > facecheck.sharpness(blurred[0]["thumb"])
    openness = facecheck.eyes.openness(thumb)
    if openness is not None:                       # mediapipe installed
        assert openness > facecheck.EYES_CLOSED
