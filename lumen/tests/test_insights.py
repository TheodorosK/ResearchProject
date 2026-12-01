import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, indexer, zine
from lumen.server import app


def wait(pred, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def shot(path, rgb, when):
    im = Image.new("RGB", (480, 360), rgb)
    for x in range(0, 480, 40):                       # a little structure so photos differ
        for y in range(0, 360, 6):
            im.putpixel((x + (rgb[0] % 7), y), (255 - rgb[0], 255 - rgb[1], 255 - rgb[2]))
    ex = im.getexif()
    ex.get_ifd(indexer.EXIF_IFD)[indexer.TAG_DATETIME_ORIGINAL] = when
    im.save(path, exif=ex)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("insights")
    k = 0
    for day in range(1, 7):
        for j in range(5):
            shot(root / f"in_{k:02d}.jpg", ((40 * day + 13 * j) % 255, (25 * j + 9 * day) % 255, (60 + 30 * day) % 255),
                 f"2024:0{1 + day % 9}:{10 + j:02d} {6 + 3 * j:02d}:00:00")
            k += 1
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + k)(
            c.get("/api/status").json()))
        c.ids = [x["id"] for x in db.q("SELECT id FROM photos WHERE path LIKE '%in\\_%' ESCAPE '\\' ORDER BY path")]
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def test_insights_page_data(client):
    d = client.get("/api/insights").json()
    sig = d["signature"]
    assert sig["needed"] == 10 and isinstance(sig["lines"], list)
    for b in d["blind_spots"]:
        assert b["photos"] and {"name", "share_all", "share_loved"} <= set(b)
    for e in d["essays"]:
        assert e["days"] >= 3 and len(e["photo_ids"]) >= 8 and len(e["photos"]) <= 8


def test_signature_with_loved_photos(client):
    client.post("/api/photos/marks", json={"photo_ids": client.ids[:12], "favorite": True})
    try:
        sig = client.get("/api/insights").json()["signature"]
        assert sig["loved"] >= 12
        assert all("%" in line for line in sig["lines"])
    finally:
        client.post("/api/photos/marks", json={"photo_ids": client.ids[:12], "favorite": False})


def test_archive_map(client):
    pts = client.get("/api/insights/map").json()["points"]
    mine = [p for p in pts if p["id"] in set(client.ids)]
    assert len(mine) == len(client.ids)
    assert all(-3 <= p["x"] <= 3 and -3 <= p["y"] <= 3 for p in pts)


def test_sequence_arcs(client):
    ids = client.ids[:10]
    for arc in zine.ARCS:
        r = client.post("/api/sequence", json={"photo_ids": ids, "arc": arc}).json()
        got = [i["id"] for i in r["items"]]
        assert sorted(got) == sorted(ids)
        assert len(r["smoothness"]) == len(ids) - 1 and all(0 < s <= 1 for s in r["smoothness"])
    co = zine.coordinates(ids)
    energy = lambda p: co[p][0] + co[p][1] + 0.5 * co[p][2]
    rising = [i["id"] for i in client.post("/api/sequence", json={"photo_ids": ids, "arc": "rising"}).json()["items"]]
    assert [energy(p) for p in rising] == sorted(energy(p) for p in rising)
    assert client.post("/api/sequence", json={"photo_ids": ids, "arc": "zigzag"}).status_code == 400
    s = client.post("/api/sequence/smoothness", json={"photo_ids": ids[:4]}).json()["smoothness"]
    assert len(s) == 3


def test_smooth_flow_is_smoother_than_random(client):
    ids = client.ids[:12]
    flow = client.post("/api/sequence", json={"photo_ids": ids, "arc": "smooth_flow"}).json()["smoothness"]
    plain = client.post("/api/sequence/smoothness", json={"photo_ids": ids}).json()["smoothness"]
    assert sum(flow) >= sum(plain) - 1e-6
