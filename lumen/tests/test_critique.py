import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from lumen import critique
from lumen.server import app


def horizon(tilt=0.0, w=960, h=640):
    """Sky over sea with a little texture, rotated by `tilt` degrees anticlockwise."""
    im = Image.new("RGB", (w * 2, h * 2), (120, 160, 210))
    d = ImageDraw.Draw(im)
    d.rectangle([0, h, w * 2, h * 2], fill=(40, 70, 110))
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, y = rng.integers(0, w * 2), rng.integers(h + 20, h * 2)
        d.line([x, y, x + 15, y], fill=(70, 100, 140))
    return np.asarray(im.rotate(tilt, resample=Image.Resampling.BICUBIC).crop((w // 2, h // 2, w // 2 + w, h // 2 + h)))


def check(result, name):
    return next(c for c in result if c["check"] == name)


META = {"exposure": None, "focal35": None, "sharpness": 400.0}


@pytest.mark.parametrize("tilt", [2.0, -3.0, 3.5])
def test_a_small_tilt_is_measured_and_straightened(tilt):
    c = check(critique.analyse(horizon(tilt), META), "alignment")
    assert c["status"] == "fix"                    # a clean horizon: the lines agree entirely
    # PIL rotates anticlockwise for positive angles; the fix turns it back (positive = clockwise)
    assert abs(c["edit"]["straighten"] - tilt) < 0.3
    assert ("clockwise" in c["advice"]) and (("anticlockwise" in c["advice"]) == (tilt < 0))


@pytest.mark.parametrize("tilt", [0.0, 8.0])
def test_level_or_deliberate_angles_are_left_alone(tilt):
    assert check(critique.analyse(horizon(tilt), META), "alignment")["status"] == "good"


def test_blown_highlights_and_crushed_shadows():
    arr = horizon()
    arr = arr.copy()
    arr[:200] = 255
    assert check(critique.analyse(arr, META), "exposure")["status"] == "fix"
    dark = np.zeros((480, 640, 3), np.uint8)
    dark[200:280, 280:360] = 180
    assert check(critique.analyse(dark, META), "exposure")["status"] == "check"
    meant = critique.analyse(dark, META, {"mood": {"low_key": 3.0}})
    assert check(meant, "exposure")["status"] == "good"           # dark on purpose


def test_camera_shake_but_not_intended_blur():
    soft = {"exposure": 1 / 10, "focal35": 50, "sharpness": 8.0}
    c = check(critique.analyse(horizon(), soft), "sharpness")
    assert c["status"] == "fix" and "1/10 s" in c["text"] and "1/100 s" in c["advice"]
    blur = check(critique.analyse(horizon(), soft, {"motion": {"blur": 3.0}}), "sharpness")
    assert blur["status"] == "good" and "intentional" in blur["text"]
    assert check(critique.analyse(horizon(), {**soft, "sharpness": 400.0}), "sharpness")["status"] == "good"


def test_bright_edges_and_cut_off_faces_get_a_crop():
    arr = horizon().copy()
    arr[:, -20:] = 255
    c = check(critique.analyse(arr, META), "edges")
    assert c["status"] == "check" and "right" in c["text"]
    x, y, w, h = c["edit"]["crop"]
    assert x == 0 and x + w < 1 and h == 1
    face = check(critique.analyse(horizon(), META, faces=[(0.0, 0.3, 0.15, 0.25)]), "edges")
    assert "face cut off at the left" in face["text"] and face["edit"]["crop"][0] > 0


def test_api_caches_the_critique(tmp_path):
    Image.fromarray(horizon(3.0)).save(tmp_path / "cr_tilted.jpg")
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(tmp_path)})
        end = time.time() + 30
        while time.time() < end and not (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 1)(
                c.get("/api/status").json()):
            time.sleep(0.05)
        try:
            from lumen import db
            pid = db.one("SELECT id FROM photos WHERE path LIKE '%cr_tilted.jpg'")["id"]
            first = c.get(f"/api/photos/{pid}/critique").json()["checks"]
            assert check(first, "alignment")["status"] in ("fix", "check")
            assert db.one("SELECT critique_v FROM photos WHERE id=?", (pid,))["critique_v"] == critique.VERSION
            assert c.get(f"/api/photos/{pid}/critique").json()["checks"] == first
            assert c.get("/api/photos/999999/critique").status_code == 404
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")
