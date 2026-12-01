import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, indexer, vibe
from lumen.server import app


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def shot(path, rgb, when=None):
    im = Image.new("RGB", (640, 480), rgb)
    ex = im.getexif()
    if when:
        ex.get_ifd(indexer.EXIF_IFD)[indexer.TAG_DATETIME_ORIGINAL] = when
    im.save(path, exif=ex)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("vibe")
    shot(root / "vb_src.jpg", (200, 40, 40), "2024:01:01 10:00:00")
    shot(root / "vb_burst.jpg", (205, 40, 40), "2024:01:01 10:01:00")      # same moment: left out
    shot(root / "vb_later.jpg", (205, 45, 40), "2024:06:01 10:00:00")
    for i, rgb in enumerate([(40, 40, 200), (40, 200, 40), (220, 220, 40), (30, 30, 30)]):
        shot(root / f"vb_other{i}.jpg", rgb)
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 7)(
            c.get("/api/status").json()))
        c.src = db.one("SELECT id FROM photos WHERE path LIKE '%vb_src.jpg'")["id"]
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def names(items):
    return [i["name"] for i in items]


def test_more_with_this_vibe(client):
    got = names(client.get(f"/api/photos/{client.src}/vibe").json())
    assert "vb_src.jpg" not in got and "vb_burst.jpg" not in got        # itself and the same moment are left out
    assert "vb_later.jpg" in got
    both = names(client.get(f"/api/photos/{client.src}/vibe", params={"mode": "vibe_and_subject"}).json())
    assert both and "vb_src.jpg" not in both
    assert client.get(f"/api/photos/{client.src}/vibe", params={"mode": "nope"}).status_code == 400


def test_counterpoint_needs_related_content(client):
    got = client.get(f"/api/photos/{client.src}/counterpoint").json()
    assert all(i["name"] != "vb_src.jpg" for i in got)
    assert client.get("/api/photos/999999/counterpoint").status_code == 404


def test_signatures_are_unit_rows():
    rng = np.random.default_rng(0)
    from lumen import signals
    mat = rng.normal(size=(50, 16)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    vecs = {k: rng.normal(size=16).astype(np.float32) for k in signals._vectors()}
    V = vibe.signature_matrix(mat, "no-such-model", vecs)
    assert V.shape[0] == 50 and np.allclose(np.linalg.norm(V, axis=1), 1, atol=1e-4)
