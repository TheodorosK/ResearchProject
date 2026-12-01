import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageOps

from lumen import db, intent, look
from lumen.server import app


def scene():
    """A colourful street-like picture: blue sky, orange wall, green tree, a figure."""
    im = Image.new("RGB", (480, 360), (70, 130, 220))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 180, 480, 360), fill=(230, 120, 40))
    d.ellipse((330, 60, 450, 200), fill=(40, 150, 60))
    d.rectangle((200, 150, 240, 330), fill=(20, 20, 20))
    rng = np.random.default_rng(0)
    a = np.asarray(im, dtype=np.int16) + rng.integers(-12, 12, (360, 480, 3))
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def labels(im):
    return look.labels_of(look.measure(im))


def test_colour_scene_is_not_monochrome():
    got = labels(scene())
    assert "monochrome" not in got and "muted_tones" not in got
    assert "complementary" in got                       # blue sky against an orange wall


def test_black_and_white_and_sepia():
    grey = ImageOps.grayscale(scene()).convert("RGB")
    assert "monochrome" in labels(grey)
    sepia = ImageOps.colorize(ImageOps.grayscale(scene()), (40, 26, 13), (250, 240, 220))
    assert "monochrome" in labels(sepia)
    hard = ImageOps.autocontrast(ImageOps.grayscale(scene()), cutoff=12).convert("RGB")
    assert "high_contrast_bw" in labels(hard)


def test_small_colourful_subject_on_snow_is_not_black_and_white():
    im = Image.new("RGB", (480, 360), (240, 240, 242))
    ImageDraw.Draw(im).ellipse((200, 140, 260, 220), fill=(240, 120, 20))
    got = labels(im)
    assert "monochrome" not in got and "heavy_negative_space" in got


def test_muted():
    im = scene()
    muted = Image.blend(im, ImageOps.grayscale(im).convert("RGB"), 0.85)
    assert "muted_tones" in labels(muted)


def test_parser_reads_colour_words():
    p = intent.parse("black and white street photography")
    assert p["look"] == ["monochrome"] and p["subject"] == "street photography"
    assert intent.parse("muted portraits")["look"] == ["muted_tones"]
    assert intent.parse("ασπρόμαυρες φωτογραφίες")["look"] == ["monochrome"]
    assert look.wanted(intent.parse("minimalist landscape")) == ["heavy_negative_space"]


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("look")
    scene().save(root / "lk_colour.jpg", quality=95)
    ImageOps.grayscale(scene()).convert("RGB").save(root / "lk_bw.jpg", quality=95)
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 2)(
            c.get("/api/status").json()))
        try:
            yield c
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def test_measured_at_indexing_and_searchable(client):
    bw = db.one("SELECT id, look FROM photos WHERE path LIKE '%lk_bw.jpg'")
    colour = db.one("SELECT id, look FROM photos WHERE path LIKE '%lk_colour.jpg'")
    assert "monochrome" in look.labels_of(bw["look"]) and "monochrome" not in look.labels_of(colour["look"])
    assert "color:monochrome" in client.get(f"/api/photos/{bw['id']}").json()["lumen_tags"]
    look._cache["key"] = None
    res = client.get("/api/search", params={"q": "black and white"}).json()
    assert res["parsed"]["slots"]["look"] == ["monochrome"]
    ranked = [i["id"] for i in res["items"]]
    if bw["id"] in ranked and colour["id"] in ranked:
        assert ranked.index(bw["id"]) < ranked.index(colour["id"])
    hit = next((i for i in res["items"] if i["id"] == bw["id"]), None)
    if hit:
        assert "Black and white" in hit.get("reasons", [])
