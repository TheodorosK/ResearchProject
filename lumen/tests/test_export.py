import csv
import io
import time
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, export
from lumen.server import app

GPS = {1: "N", 2: (37.0, 58.0, 30.0), 3: "E", 4: (23.0, 43.0, 0.0)}


def jpeg_with_gps(rgb=(10, 120, 200), size=(600, 400)):
    im = Image.new("RGB", size, rgb)
    ex = im.getexif()
    ex[0x010F] = "Canon"
    ex.get_ifd(0x8769)[0x9003] = "2024:05:01 10:00:00"
    gps = ex.get_ifd(0x8825)
    gps.update(GPS)
    xmp = b'<x:xmpmeta><rdf:Description exif:GPSLatitude="37,58N" xmp:Rating="5"/></x:xmpmeta>'
    b = io.BytesIO()
    im.save(b, "JPEG", exif=ex.tobytes(), xmp=xmp)
    return b.getvalue()


def test_remove_location_is_lossless():
    data = jpeg_with_gps()
    out = export.clean_jpeg(data, "no_location")
    assert export._segments(out)[1] == export._segments(data)[1]          # image data untouched
    ex = Image.open(io.BytesIO(out)).getexif()
    assert not dict(ex.get_ifd(0x8825))
    assert ex.get(0x010F) == "Canon" and ex.get_ifd(0x8769).get(0x9003) == "2024:05:01 10:00:00"
    assert b"GPSLatitude" not in out and b"Rating" in out


def test_remove_all_metadata():
    out = export.clean_jpeg(jpeg_with_gps(), "none")
    assert not dict(Image.open(io.BytesIO(out)).getexif()) and b"xmpmeta" not in out
    assert export.clean_jpeg(b"\xff\xd8\xff\xda", "keep") == b"\xff\xd8\xff\xda"


def test_resize_keeps_date_drops_gps(tmp_path):
    p = tmp_path / "big.jpg"
    p.write_bytes(jpeg_with_gps(size=(3000, 2000)))
    name, data = export.file_for_export(str(p), "no_location", 1080)
    im = Image.open(io.BytesIO(data))
    assert name == "big.jpg" and max(im.size) == 1080
    assert not dict(im.getexif().get_ifd(0x8825)) and im.getexif().get(0x010F) == "Canon"
    with pytest.raises(ValueError):
        export.file_for_export(str(p), "sometimes")


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("export")
    for i, rgb in enumerate([(200, 40, 40), (40, 200, 40), (40, 40, 200)]):
        (root / f"ex_{i}.jpg").write_bytes(jpeg_with_gps(rgb))
    png = Image.new("RGB", (500, 300), (90, 90, 20))
    info = __import__("PIL.PngImagePlugin", fromlist=["PngInfo"]).PngInfo()
    info.add_text("Location", "37.97,23.72")
    png.save(root / "ex_3.png", pnginfo=info)
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 4)(
            c.get("/api/status").json()))
        c.ids = [x["id"] for x in db.q("SELECT id FROM photos WHERE path LIKE '%ex\\_%' ESCAPE '\\' ORDER BY path")]
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def test_export_zip_without_location_with_captions(client):
    r = client.post("/api/export", json={"photo_ids": client.ids, "privacy": "no_location", "captions": True,
                                         "numbered": True, "title": "Trip"})
    assert r.status_code == 200 and "Trip.zip" in r.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(r.content))
    names = z.namelist()
    assert names[0].startswith("001 ") and "captions.csv" in names and any(n.endswith("ex_3.png") for n in names)
    assert b"37.97" not in z.read(names[3])
    for n in names:
        if n.endswith(".jpg"):
            assert not dict(Image.open(io.BytesIO(z.read(n))).getexif().get_ifd(0x8825))
    rows = list(csv.reader(io.StringIO(z.read("captions.csv").decode("utf-8-sig"))))
    assert rows[0] == ["file", "alt_text", "caption"] and len(rows) == 5 and all(r[1] for r in rows[1:])
    assert client.post("/api/export", json={"photo_ids": client.ids, "privacy": "x"}).status_code == 400


def test_export_keep_is_byte_identical(client):
    z = zipfile.ZipFile(io.BytesIO(client.post("/api/export", json={"photo_ids": client.ids[:1]}).content))
    path = db.one("SELECT path FROM photos WHERE id=?", (client.ids[0],))["path"]
    assert z.read(z.namelist()[0]) == open(path, "rb").read()


def test_collection_export_with_privacy(client):
    c = client.post("/api/collections", json={"name": "Exp test", "photo_ids": client.ids[:2]}).json()
    try:
        r = client.get(f"/api/collections/{c['id']}/export", params={"privacy": "none"})
        z = zipfile.ZipFile(io.BytesIO(r.content))
        assert len(z.namelist()) == 2
        assert all(not dict(Image.open(io.BytesIO(z.read(n))).getexif()) for n in z.namelist())
    finally:
        client.delete(f"/api/collections/{c['id']}")


def test_pdfs(client):
    r = client.post("/api/export/contact-sheet", json={"photo_ids": client.ids, "title": "Sheet"})
    assert r.status_code == 200 and r.content.startswith(b"%PDF") and r.headers["content-type"] == "application/pdf"
    z = client.post("/api/export/zine", json={"photo_ids": client.ids, "title": "My zine", "captions": True})
    assert z.content.startswith(b"%PDF") and z.content.count(b"/Type /Page\n") + z.content.count(b"/Type /Page ") >= 1


def test_alt_text(client):
    d = client.get(f"/api/photos/{client.ids[0]}/alt").json()
    assert d["alt"] and d["alt"][0].isupper() and d["alt"].endswith((".", "…"))
    assert "alt" in client.get(f"/api/photos/{client.ids[0]}").json()
