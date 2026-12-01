import time

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import indexer
from lumen.server import app

SHOTS = [  # name, make, model, lens, date
    ("gr_a", "Canon", "Canon EOS R6", "RF24-105mm F4 L IS USM", "2024:07:10 18:00:00"),
    ("gr_b", "Canon", "Canon EOS R6", "RF50mm F1.8 STM", "2024:07:12 09:30:00"),
    ("gr_c", "FUJIFILM", "X100V", "", "2024:08:02 20:15:00"),
    ("gr_d", "Apple", "iPhone 15 Pro", "iPhone 15 Pro back camera 6.86mm f/1.78", "2023:12:24 21:00:00"),
]


def shot(path, make, model, lens, date, rgb):
    im = Image.new("RGB", (640, 480), rgb)
    exif = im.getexif()
    exif[indexer.TAG_MAKE], exif[indexer.TAG_MODEL] = make, model
    ifd = exif.get_ifd(indexer.EXIF_IFD)
    ifd[indexer.TAG_DATETIME_ORIGINAL] = date
    if lens:
        ifd[indexer.TAG_LENS_MODEL] = lens
    im.save(path, exif=exif)


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("gear")
    for i, (name, make, model, lens, date) in enumerate(SHOTS):
        shot(root / f"{name}.jpg", make, model, lens, date, (200, 40 + 30 * i, 40))
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        assert r.status_code == 200
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 4)(
            c.get("/api/status").json()))
        yield c
        c.delete(f"/api/folders/{r.json()['id']}")     # leave the shared test library as we found it


def names(items):
    return sorted(i["name"][:-4] for i in items if i["name"].startswith("gr_"))


def test_lens_is_read_and_gear_is_listed(client):
    g = client.get("/api/gear").json()
    cams = {x["name"]: x["count"] for x in g["cameras"]}
    lenses = {x["name"] for x in g["lenses"]}
    assert cams["Canon EOS R6"] == 2 and cams["FUJIFILM X100V"] == 1
    assert {"RF24-105mm F4 L IS USM", "RF50mm F1.8 STM"} <= lenses


def test_library_filters(client):
    get = lambda **p: names(client.get("/api/photos", params={"limit": 1000, **p}).json()["items"])  # noqa: E731
    assert get(camera="Canon EOS R6") == ["gr_a", "gr_b"]
    assert get(lens="RF50mm F1.8 STM") == ["gr_b"]
    assert get(date_from="2024-07-11", date_to="2024-08-02") == ["gr_b", "gr_c"]    # 'to' includes that day
    assert get(camera="Canon EOS R6", date_to="2024-07-10") == ["gr_a"]
    assert client.get("/api/photos", params={"date_from": "July"}).status_code == 400


def test_search_filters(client):
    get = lambda **p: names(client.get("/api/search", params={"q": "red", "limit": 1000, **p}).json()["items"])  # noqa: E731
    assert get(camera="Canon EOS R6") == ["gr_a", "gr_b"]
    assert get(lens="RF24-105mm F4 L IS USM") == ["gr_a"]
    assert get(date_from="2024-01-01") == ["gr_a", "gr_b", "gr_c"]


def test_older_photos_get_their_lens_in_the_catch_up(client):
    from lumen import config, db
    row = db.one("SELECT id, path FROM photos WHERE path LIKE '%gr_b.jpg'")
    with db.tx() as c:
        c.execute("UPDATE photos SET lens=NULL, meta_v=6 WHERE id=?", (row["id"],))
    full = db.one("SELECT * FROM photos WHERE id=?", (row["id"],))
    pid, meta = indexer._catch_up(full)
    assert meta["lens"] == "RF50mm F1.8 STM"
    assert config.META_VERSION >= 7
