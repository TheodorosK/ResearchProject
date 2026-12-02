"""0.9 feedback: rejected search results stay out, bulk 👍/👎, corrections to 'What Lumen sees',
colour-managed previews and essays without repeats."""
import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageCms

from lumen import db, insights, pixels
from lumen.server import app


def wait(pred, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("fb")
    for k in range(8):
        Image.new("RGB", (320, 240), (30 * k, 200 - 20 * k, 90)).save(root / f"fb_{k}.jpg")
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 8)(
            c.get("/api/status").json()))
        c.ids = [x["id"] for x in db.q("SELECT id FROM photos WHERE path LIKE '%fb\\_%' ESCAPE '\\' ORDER BY path")]
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def test_rejected_results_leave_the_search(client):
    q = "Green   Things"
    first = [i["id"] for i in client.get("/api/search", params={"q": q, "limit": 500}).json()["items"]]
    gone = [i for i in first if i in client.ids][:2]
    assert len(gone) == 2
    assert client.post("/api/feedback/many", json={"q": q, "photo_ids": gone, "verdict": -1}).json()["n"] == 2
    res = client.get("/api/search", params={"q": "green things", "limit": 500}).json()   # same search, other spelling
    assert not set(gone) & {i["id"] for i in res["items"]} and res["rejected"] == 2
    shown = client.get("/api/search", params={"q": q, "limit": 500, "rejected": True}).json()
    assert set(gone) <= {i["id"] for i in shown["items"]}
    client.post("/api/feedback/many", json={"q": q, "photo_ids": gone, "verdict": 0})       # undo
    assert set(gone) <= {i["id"] for i in client.get("/api/search", params={"q": q, "limit": 500}).json()["items"]}


def test_bulk_rating_and_picks(client):
    ids = client.ids[:3]
    client.post("/api/photos/marks", json={"photo_ids": ids, "rating": 4, "pick": -1})
    rows = db.q(f"SELECT rating, pick FROM photos WHERE id IN ({','.join('?' * 3)})", ids)
    assert all(r["rating"] == 4 and r["pick"] == -1 for r in rows)


def test_correcting_what_lumen_sees(client):
    pid = client.ids[0]
    seen = client.get(f"/api/photos/{pid}").json()["seen"]
    r = client.post(f"/api/photos/{pid}/seen", json={"tag": "Grandma's Garden", "verdict": 1}).json()["seen"]
    assert r["tags"][0] == "grandma's garden" and r["mine"] == ["grandma's garden"]
    if seen["tags"]:
        t = seen["tags"][0]
        r = client.post(f"/api/photos/{pid}/seen", json={"tag": t, "verdict": -1}).json()["seen"]
        assert t not in r["tags"] and t in r["removed"]
    r = client.put(f"/api/photos/{pid}/seen/caption", json={"text": "  Grandma  watering roses "}).json()["seen"]
    assert r["caption"] == "Grandma watering roses" and r["caption_edited"]
    assert client.get(f"/api/photos/{pid}").json()["alt"].startswith("Grandma watering roses")
    # search believes you
    res = client.get("/api/search", params={"q": "grandma's garden", "limit": 500}).json()["items"]
    assert res[0]["id"] == pid and any("You tagged it" in x for x in res[0]["reasons"])
    # a style you say it isn't leaves the spectrum
    style = client.get(f"/api/photos/{pid}").json()["style"]
    if style:
        lab = style[0]["label"]
        st = client.post(f"/api/photos/{pid}/seen", json={"tag": f"style:{lab}", "verdict": -1}).json()["style"]
        assert lab not in {x["label"] for x in st}
    client.put(f"/api/photos/{pid}/seen/caption", json={"text": ""})
    assert not client.get(f"/api/photos/{pid}").json()["seen"]["caption_edited"]


def test_wide_gamut_photos_are_colour_managed(tmp_path):
    # A pure red in Adobe RGB-like wide gamut: read naively it would be the same red; managed, it's
    # converted (and a file in sRGB is left alone).
    lab = ImageCms.createProfile("LAB")
    srgb = ImageCms.createProfile("sRGB")
    assert not pixels.needs_profile(ImageCms.ImageCmsProfile(srgb).tobytes())
    wide = ImageCms.ImageCmsProfile(lab).tobytes()
    assert pixels.needs_profile(wide)
    im = Image.new("RGB", (8, 8), (128, 128, 128))
    out = pixels.to_srgb(im, ImageCms.ImageCmsProfile(srgb).tobytes())
    assert out.getpixel((0, 0)) == (128, 128, 128)
    # 16-bit greyscale isn't clipped to white
    a = (np.ones((8, 8)) * 32768).astype(np.uint16)
    g = pixels.to_rgb8(Image.fromarray(a))
    assert 120 <= g.getpixel((0, 0))[0] <= 135
    # an Apple Photos edit is found next to its original
    lib = tmp_path / "Photos Library.photoslibrary"
    (lib / "originals" / "A").mkdir(parents=True)
    (lib / "resources" / "renders" / "A").mkdir(parents=True)
    orig = lib / "originals" / "A" / "ABCD-1234.heic"
    orig.write_bytes(b"x")
    assert pixels.edited_version(str(orig)) is None
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), "white").save(buf, "JPEG")
    (lib / "resources" / "renders" / "A" / "ABCD-1234_1_201_a.jpeg").write_bytes(buf.getvalue())
    assert pixels.edited_version(str(orig)).endswith("ABCD-1234_1_201_a.jpeg")
    assert pixels.open_rgb(str(orig)).getpixel((0, 0))[0] > 250


def test_essays_skip_copies_and_repeats():
    rng = np.random.default_rng(3)
    base = rng.normal(size=(4, 16))
    mat = np.concatenate([base, base[:1] + 0.01 * rng.normal(size=(1, 16)), base[1:2]])   # a near copy, an exact copy
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    assert list(insights._distinct(np.arange(6), mat)) == [0, 1, 2, 3]


def test_older_library_keeps_its_photos_when_previews_are_redrawn(client, monkeypatch):
    # A library indexed before colour management: the photo stays ready (searchable, with its marks);
    # only its preview is redrawn from the original.
    from lumen import indexer

    pid = client.ids[1]
    row = dict(db.one("SELECT id, path, meta_v, faces_v, kind FROM photos WHERE id=?", (pid,)))
    row["meta_v"] = 9
    prev = indexer.preview_path(pid)
    before = prev.stat().st_mtime_ns
    monkeypatch.setattr(pixels, "needs_redo", lambda path: True)
    time.sleep(0.01)
    got_id, meta = indexer._catch_up(row)
    assert got_id == pid and meta and "redo" not in meta and "phash" in meta
    assert prev.stat().st_mtime_ns > before
    assert db.one("SELECT status FROM photos WHERE id=?", (pid,))["status"] == "ready"
