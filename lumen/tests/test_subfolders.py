"""Choosing which subfolders of a source to include, at any depth."""
import os
import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db
from lumen.server import app


def wait(pred, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def names(folder_id):
    return sorted(os.path.basename(r["path"]) for r in db.q(
        "SELECT path FROM photos WHERE folder_id=? AND status='ready'", (folder_id,)))


def idle(c):
    s = c.get("/api/status").json()
    return s["pending"] == 0 and s["state"] == "idle"


@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("sf")
    layout = {"": "sf_top", "trips": "sf_trip", "trips/greece": "sf_greece", "trips/greece/hydra": "sf_hydra",
              "trips/italy": "sf_italy", "work": "sf_work"}
    for k, (sub, name) in enumerate(layout.items()):
        d = root / sub
        d.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (200, 150), (20 * k, 100, 255 - 30 * k)).save(d / f"{name}.jpg")
    return root


def test_choose_subfolders_when_adding_and_later(tree):
    with TestClient(app) as c:
        kids = c.get("/api/fs/children", params={"path": str(tree)}).json()["dirs"]
        assert [(d["name"], d["images"], d["subdirs"]) for d in kids] == [("trips", 1, True), ("work", 1, False)]
        deeper = c.get("/api/fs/children", params={"path": str(tree / "trips" / "greece")}).json()["dirs"]
        assert [d["name"] for d in deeper] == ["hydra"]

        # Leave out work and the Hydra folder three levels down (and a child of an excluded one, which is redundant).
        r = c.post("/api/folders", json={"path": str(tree), "exclude": [
            str(tree / "work"), str(tree / "trips" / "greece" / "hydra"), str(tree / "work" / "x")]})
        fid = r.json()["id"]
        assert len(r.json()["excluded"]) == 2
        try:
            wait(lambda: idle(c) and len(names(fid)) == 4)
            assert names(fid) == ["sf_greece.jpg", "sf_italy.jpg", "sf_top.jpg", "sf_trip.jpg"]
            folder = next(f for f in c.get("/api/folders").json() if f["id"] == fid)
            assert len(folder["excluded"]) == 2

            # Later, from Sources: bring Hydra back, leave the whole of trips/italy out.
            r = c.put(f"/api/folders/{fid}/exclude", json={"exclude": [str(tree / "trips" / "italy")]}).json()
            assert r["removed_photos"] == 1
            wait(lambda: idle(c) and "sf_hydra.jpg" in names(fid))
            wait(lambda: idle(c) and names(fid) == ["sf_greece.jpg", "sf_hydra.jpg", "sf_top.jpg", "sf_trip.jpg", "sf_work.jpg"])

            assert c.put(f"/api/folders/{fid}/exclude", json={"exclude": []}).json()["excluded"] == []
            wait(lambda: idle(c) and len(names(fid)) == 6)
        finally:
            c.delete(f"/api/folders/{fid}")
