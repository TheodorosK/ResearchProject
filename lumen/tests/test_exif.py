import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, exif, indexer
from lumen.server import app

SHOTS = {  # name: exposure (s), f-number, ISO, focal length 35 mm, time taken
    "ex_slow": (0.5, 8.0, 100, 24, "2024:03:02 23:40:00"),
    "ex_fast": (1 / 4000, 2.8, 800, 200, "2024:03:02 12:00:00"),
    "ex_plain": (1 / 125, 5.6, 200, 50, "2024:03:02 15:00:00"),
}


def shot(path, exposure, fnum, iso, focal, when):
    im = Image.new("RGB", (640, 480), (90, 90, 160))
    exif_ = im.getexif()
    ifd = exif_.get_ifd(indexer.EXIF_IFD)
    ifd[indexer.TAG_DATETIME_ORIGINAL] = when
    ifd[indexer.TAG_EXPOSURE], ifd[indexer.TAG_FNUMBER] = exposure, fnum
    ifd[indexer.TAG_ISO], ifd[indexer.TAG_FOCAL35] = iso, focal
    im.save(path, exif=exif_)


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("exif")
    for name, args in SHOTS.items():
        shot(root / f"{name}.jpg", *args)
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 3)(
            c.get("/api/status").json()))
        c.ids = {row["path"].replace("\\", "/").rsplit("/", 1)[-1][:-4]: row["id"]
                 for row in db.q("SELECT id, path FROM photos WHERE path LIKE '%ex_%'")}
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def test_camera_settings_are_read_and_shown(client):
    row = db.one("SELECT exposure, fnumber, iso, focal35 FROM photos WHERE id=?", (client.ids["ex_slow"],))
    assert abs(row["exposure"] - 0.5) < 1e-6 and row["fnumber"] == 8.0 and row["iso"] == 100 and row["focal35"] == 24
    d = client.get(f"/api/photos/{client.ids['ex_fast']}").json()
    assert d["settings"] == "200 mm · f/2.8 · 1/4000 s · ISO 800"
    assert set(d["lumen_tags"]) >= {"exif:fast_shutter", "exif:telephoto"}
    slow = client.get(f"/api/photos/{client.ids['ex_slow']}").json()["lumen_tags"]
    assert {"exif:long_exposure", "exif:wide", "exif:late_night"} <= set(slow)


def order(client, q):
    items = client.get("/api/search", params={"q": q, "copies": "true", "limit": 1000}).json()["items"]
    return [i for i in items if i["name"].startswith("ex_")]


def test_settings_break_ties_for_searches_that_ask_for_them(client):
    blur = order(client, "motion blur")
    assert blur[0]["name"] == "ex_slow.jpg" and any(r.startswith("Long exposure") for r in blur[0]["reasons"])
    fast = order(client, "a dynamic action shot")
    assert fast[0]["name"] == "ex_fast.jpg" and any(r.startswith("Fast shutter") for r in fast[0]["reasons"])
    night = order(client, "night")
    assert night[0]["name"] == "ex_slow.jpg" and "Late at night" in night[0]["reasons"]
    # a search that doesn't ask for any of it gets no camera boost and no camera reasons
    # (in this library of identical pictures, their scores differ only by rounding)
    from lumen.vectors import index
    ids, _ = index.snapshot()
    assert exif.bonus(ids, [], []) == (None, set())
    assert not any(any(r.startswith(tuple(exif.FLAGS.values())) for r in i.get("reasons", [])) for i in order(client, "blue"))


def test_flags_and_descriptions():
    row = {"exposure": 2.0, "fnumber": None, "iso": None, "focal35": 90, "taken_at": None, "date_source": "file"}
    assert exif.flags_of(row) == ["long_exposure", "telephoto"]
    assert exif.describe(row) == "90 mm · 2 s"
    assert exif.flags_of({**row, "exposure": None, "focal35": None}) == []
