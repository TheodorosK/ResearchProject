import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import calibration, db
from lumen.server import app
from lumen.vectors import index


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("calib")
    for k, rgb in enumerate([(20, 30, 90), (25, 35, 95), (240, 200, 40), (200, 60, 30), (90, 90, 90)]):
        Image.new("RGB", (320, 240), rgb).save(root / f"cb_{k}.jpg")
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 5)(
            c.get("/api/status").json()))
        c.ids = [x["id"] for x in db.q("SELECT id FROM photos WHERE path LIKE '%cb\\_%' ESCAPE '\\' ORDER BY path")]
        c.post("/api/calibration/reset")
        try:
            yield c
        finally:
            c.post("/api/calibration/reset")
            c.delete(f"/api/folders/{r.json()['id']}")


def test_approvals_nudge_only_that_feeling(client):
    for pid in client.ids[:2]:
        client.post("/api/feedback", json={"q": "melancholy street", "photo_id": pid, "verdict": 1})
    client.post("/api/feedback", json={"q": "melancholy street", "photo_id": client.ids[2], "verdict": -1})
    rows = {r["feeling"]: r for r in client.get("/api/calibration").json()}
    assert rows["melancholy"]["approved"] == 2 and rows["melancholy"]["rejected"] == 1 and rows["melancholy"]["drift"] == 10
    assert "joy" not in rows

    ids, mat = index.snapshot()
    base = np.zeros(mat.shape[1], np.float32)
    base[0] = 1.0
    v = calibration.personalise("melancholy", base)
    assert abs(np.linalg.norm(v) - 1) < 1e-5 and not np.allclose(v, base)
    liked = mat[[list(ids).index(p) for p in client.ids[:2]]].mean(0) - mat.mean(0)
    assert float(v @ liked) > float(base @ liked)                           # moved toward what was approved
    assert np.allclose(calibration.personalise("joy", base), base)           # other feelings untouched


def test_drift_is_capped(client):
    for pid in client.ids:
        client.post("/api/feedback", json={"q": "so much melancholy", "photo_id": pid, "verdict": 1})
    row = next(r for r in client.get("/api/calibration").json() if r["feeling"] == "melancholy")
    assert row["drift"] == 20


def test_reset_goes_back_to_defaults(client):
    assert client.post("/api/calibration/reset").json() == []
    base = np.ones(index.snapshot()[1].shape[1], np.float32)
    base /= np.linalg.norm(base)
    assert np.allclose(calibration.personalise("melancholy", base), base)
    assert db.q("SELECT COUNT(*) n FROM search_feedback")[0]["n"] > 0      # your 👍/👎 are kept
