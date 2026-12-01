import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from lumen import db, echoes, indexer
from lumen.server import app


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def _dms(x):
    x = abs(x)
    d = int(x)
    m = int((x - d) * 60)
    s = round(((x - d) * 60 - m) * 60, 2)
    return (float(d), float(m), float(s))


def scene(path, when, lat, lon, tint=0, kind="tower"):
    im = Image.new("RGB", (640, 480), (120 + tint, 160 + tint // 2, 200))
    d = ImageDraw.Draw(im)
    if kind == "tower":
        d.rectangle((280, 120, 360, 470), fill=(70 + tint, 60, 50))
        d.polygon([(270, 120), (320, 40), (370, 120)], fill=(150, 40 + tint, 40))
        d.rectangle((0, 400, 640, 480), fill=(60, 120 + tint, 60))
    else:
        for k in range(0, 640, 32):
            d.line((k, 0, 640 - k, 480), fill=(250, 220, 0), width=6)
    ex = im.getexif()
    ex.get_ifd(indexer.EXIF_IFD)[indexer.TAG_DATETIME_ORIGINAL] = when
    gps = ex.get_ifd(0x8825)
    gps.update({1: "N" if lat >= 0 else "S", 2: _dms(lat), 3: "E" if lon >= 0 else "W", 4: _dms(lon)})
    im.save(path, exif=ex)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("echoes")
    scene(root / "ec_winter.jpg", "2022:01:10 10:00:00", 37.97150, 23.72570)
    scene(root / "ec_summer.jpg", "2023:07:02 18:00:00", 37.97160, 23.72580, tint=20)     # ~14 m away
    scene(root / "ec_nextday.jpg", "2022:01:11 10:00:00", 37.97150, 23.72571, tint=5)     # same spot, a day later
    scene(root / "ec_paris.jpg", "2023:03:01 12:00:00", 48.85840, 2.29450)                # same look, far away
    scene(root / "ec_other.jpg", "2024:05:01 12:00:00", 37.97151, 23.72570, kind="lines")  # same spot, other picture
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 5)(
            c.get("/api/status").json()))
        c.id = {row["path"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1][3:-4]: row["id"]
                for row in db.q("SELECT id, path FROM photos WHERE path LIKE '%ec\\_%' ESCAPE '\\'")}
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def test_same_spot_other_season_echoes(client):
    got = {e["echo"]["days"]: e["name"] for e in client.get(f"/api/photos/{client.id['winter']}/echoes").json()}
    names = set(got.values())
    assert "ec_summer.jpg" in names
    assert "ec_nextday.jpg" not in names         # a day apart: the same visit, not an echo
    assert "ec_paris.jpg" not in names           # looks the same but far away
    assert client.get(f"/api/photos/{client.id['winter']}").json()["echoes"] >= 1


def test_series_on_insights(client):
    s = [x for x in client.get("/api/echoes").json() if client.id["summer"] in x["photo_ids"]]
    assert s and s[0]["span_days"] >= 14
    taken = [p["taken_at"] for p in s[0]["photos"]]
    assert taken == sorted(taken)


def test_distance():
    assert 10 < echoes._meters(37.97150, 23.72570, 37.97160, 23.72580) < 20
