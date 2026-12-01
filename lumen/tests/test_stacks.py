import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, duplicates, indexer
from lumen.server import app


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def frame(path, second, seed):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (240, 240, 3), dtype=np.uint8)).resize((640, 480))
    ex = im.getexif()
    ex.get_ifd(indexer.EXIF_IFD)[indexer.TAG_DATETIME_ORIGINAL] = f"2019:03:07 08:15:{second:02d}"
    im.save(path, exif=ex, quality=95)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("stacks")
    for k, sec in enumerate((1, 2, 3, 4)):
        frame(root / f"st_{k}.jpg", sec, 40 + k)
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 4)(
            c.get("/api/status").json()))
        c.ids = {x["id"] for x in db.q("SELECT id FROM photos WHERE path LIKE '%st\\_%' ESCAPE '\\'")}
        c.folder = r.json()["id"]
        duplicates._cache["key"] = None
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{c.folder}")


def test_burst_folds_into_its_best_frame(client):
    group = next((g for g in duplicates.find("bursts") if set(g["photo_ids"]) & client.ids), None)
    assert group and set(group["photo_ids"]) == client.ids, "the four frames should be one burst"
    page = client.get("/api/photos", params={"folder_id": client.folder, "stacks": True}).json()
    assert len(page["items"]) == 1 and page["folded"] == 3 and page["consumed"] == 4
    it = page["items"][0]
    assert it["id"] == group["keep"] and it["burst"]["n"] == 4 and it["burst"]["ids"][0] == group["keep"]


def test_without_stacks_every_frame_shows(client):
    page = client.get("/api/photos", params={"folder_id": client.folder}).json()
    assert len(page["items"]) == 4 and all("burst" not in i for i in page["items"])


def test_frames_for_the_cull_view(client):
    ids = sorted(client.ids)
    got = client.post("/api/photos/many", json={"ids": ids}).json()
    assert [i["id"] for i in got] == ids and all("name" in i for i in got)
