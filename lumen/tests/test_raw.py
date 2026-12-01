import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import config, duplicates, marks, raw
from lumen.server import app

pidng = pytest.importorskip("pidng", reason="pidng makes the test DNG files")
pytestmark = pytest.mark.skipif(not raw.AVAILABLE, reason="rawpy is not installed")


def make_dng(path, rgb, make="Canon", model="Canon EOS R6", when="2024:07:10 18:00:00", w=640, h=480):
    """A real DNG (Bayer sensor data, no embedded preview) of a flat colour."""
    from pidng.core import RAW2DNG, DNGTags, Tag
    from pidng.defs import (CalibrationIlluminant, CFAPattern, DNGVersion, Orientation, PhotometricInterpretation,
                            PreviewColorSpace)
    r, g, b = (np.full((h, w), c * 4000.0) for c in rgb)
    mosaic = np.empty((h, w), np.uint16)
    mosaic[0::2, 0::2], mosaic[0::2, 1::2] = r[0::2, 0::2], g[0::2, 1::2]
    mosaic[1::2, 0::2], mosaic[1::2, 1::2] = g[1::2, 0::2], b[1::2, 1::2]
    t = DNGTags()
    for tag, v in [(Tag.ImageWidth, w), (Tag.ImageLength, h), (Tag.TileWidth, w), (Tag.TileLength, h),
                   (Tag.Orientation, Orientation.Horizontal),
                   (Tag.PhotometricInterpretation, PhotometricInterpretation.Color_Filter_Array),
                   (Tag.SamplesPerPixel, 1), (Tag.BitsPerSample, 16), (Tag.CFARepeatPatternDim, [2, 2]),
                   (Tag.CFAPattern, CFAPattern.RGGB), (Tag.BlackLevel, 0), (Tag.WhiteLevel, 4095),
                   (Tag.ColorMatrix1, [[10000, 10000], [0, 10000], [0, 10000], [0, 10000], [10000, 10000],
                                       [0, 10000], [0, 10000], [0, 10000], [10000, 10000]]),
                   (Tag.CalibrationIlluminant1, CalibrationIlluminant.D65), (Tag.AsShotNeutral, [[1, 1]] * 3),
                   (Tag.BaselineExposure, [[0, 100]]), (Tag.Make, make), (Tag.Model, model),
                   (Tag.DNGVersion, DNGVersion.V1_4), (Tag.DNGBackwardVersion, DNGVersion.V1_2),
                   (Tag.PreviewColorSpace, PreviewColorSpace.sRGB), (Tag.DateTime, when)]:
        t.set(tag, v)
    d = RAW2DNG()
    d.options(t, path="")
    d.convert(mosaic, filename=str(path)[:-4])


def wait(pred, timeout=40):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("raws")
    make_dng(root / "rw_red.dng", (0.9, 0.15, 0.1))
    make_dng(root / "rw_blue.dng", (0.1, 0.2, 0.9), make="NIKON CORPORATION", model="NIKON Z 6", when="2023:05:01 08:00:00")
    Image.new("RGB", (640, 480), (40, 200, 40)).save(root / "rw_blue.jpg")    # a JPEG next to a RAW
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 3)(
            c.get("/api/status").json()))
        c.root = root
        yield c
        c.put("/api/settings", json={"write_xmp": False})
        c.delete(f"/api/folders/{r.json()['id']}")


def ours(c):
    return {i["name"]: i for i in c.get("/api/photos", params={"limit": 1000}).json()["items"]
            if i["name"].startswith("rw_")}


def test_raw_files_are_indexed_with_their_metadata(client):
    items = ours(client)
    assert {"rw_red.dng", "rw_blue.dng", "rw_blue.jpg"} <= set(items)
    assert client.get("/api/status").json()["errors"] == 0
    red, blue = items["rw_red.dng"], items["rw_blue.dng"]
    assert red["camera"] == "Canon EOS R6" and blue["camera"] == "NIKON Z 6"
    assert time.localtime(red["taken_at"])[:3] == (2024, 7, 10)


def test_raw_is_searchable_and_viewable(client):
    top = [i["name"] for i in client.get("/api/search", params={"q": "red"}).json()["items"] if i["name"].startswith("rw_")]
    assert top[0] == "rw_red.dng"
    pid = ours(client)["rw_red.dng"]["id"]
    r = client.get(f"/api/photos/{pid}/original")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    im = Image.open(io.BytesIO(r.content))
    assert im.size[0] > im.size[1]
    rr, gg, bb = np.asarray(im.convert("RGB"), dtype=float).reshape(-1, 3).mean(0)
    assert rr > gg and rr > bb                                         # it is the red picture
    assert client.get(f"/api/photos/{pid}/preview").status_code == 200


def test_sidecar_of_a_raw_jpeg_pair_belongs_to_the_raw(client):
    client.put("/api/settings", json={"write_xmp": True})
    items = ours(client)
    side = client.root / "rw_blue.xmp"
    client.post("/api/photos/marks", json={"photo_ids": [items["rw_blue.jpg"]["id"]], "rating": 2})
    assert not side.exists()                                           # the JPEG doesn't write the RAW's sidecar
    client.post("/api/photos/marks", json={"photo_ids": [items["rw_blue.dng"]["id"]], "rating": 5})
    assert side.exists() and 'Rating="5"' in side.read_text()


def test_tidy_up_keeps_the_raw_of_a_raw_jpeg_pair():
    info = {1: {"path": "/p/a.jpg", "framed": 0, "width": 6000, "height": 4000, "size": 9_000_000, "taken_at": 1, "phash": 1},
            2: {"path": "/p/a.CR3", "framed": 0, "width": 1620, "height": 1080, "size": 30_000_000, "taken_at": 1, "phash": 1}}
    assert duplicates._describe([1, 2], info, "duplicate")["keep"] == 2


def test_embedded_preview_is_used_and_turned_upright(monkeypatch):
    """Real cameras embed a JPEG preview; it is preferred, and rotated by the RAW's orientation."""
    buf = io.BytesIO()
    Image.new("RGB", (1600, 1000), (250, 10, 10)).save(buf, "JPEG")

    class FakeRaw:
        sizes = type("S", (), {"flip": 0})()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_thumb(self):
            return type("T", (), {"format": raw.rawpy.ThumbFormat.JPEG, "data": buf.getvalue()})()

        def postprocess(self, **k):
            raise AssertionError("should not develop when there is a preview")

    monkeypatch.setattr(raw.rawpy, "imread", lambda p: FakeRaw())
    im = raw.open_image("x.cr2", {"orientation": 6})                  # camera held upright
    assert im.size == (1000, 1600) and im.getpixel((500, 800))[0] > 200
    small = io.BytesIO()
    Image.new("RGB", (160, 120)).save(small, "JPEG")
    buf = small                                                         # only a tiny thumbnail: develop it
    developed = np.zeros((300, 400, 3), np.uint8)
    FakeRaw.postprocess = lambda self, **k: developed
    assert raw.open_image("x.nef", {}).size == (400, 300)


def test_raw_formats_are_picked_up():
    for ext in (".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2"):
        assert ext in config.MEDIA_EXTENSIONS
    assert not marks._has_raw_sibling("/nonexistent/folder/a.jpg")
