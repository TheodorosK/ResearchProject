import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, faces, indexer
from lumen.server import app


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def frame(path, second, seed):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (480, 480, 3), dtype=np.uint8)).resize((640, 480))
    exif = im.getexif()
    exif.get_ifd(indexer.EXIF_IFD)[indexer.TAG_DATETIME_ORIGINAL] = f"2024:06:01 12:00:{second:02d}"
    im.save(path, exif=exif, quality=95)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("cull")
    for n, sec in (("cu_a", 1), ("cu_b", 2), ("cu_c", 3)):
        frame(root / f"{n}.jpg", sec, 20 + sec)
    Image.new("RGB", (640, 480), (30, 160, 60)).save(root / "cu_other.jpg")
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 4)(
            c.get("/api/status").json()))
        ids = {row["path"].replace("\\", "/").rsplit("/", 1)[-1][:-4]: row["id"]
               for row in db.q("SELECT id, path FROM photos WHERE path LIKE '%cu_%'")}
        emb = np.zeros(128, np.float16).tobytes()
        neutral = np.eye(len(faces.EXPRESSIONS), dtype=np.float16)[0].tobytes()
        with db.tx() as t:
            for name, sharp, eyes in (("cu_a", 6.0, 0.1), ("cu_b", 6.0, 0.9), ("cu_c", 2.0, 0.9)):
                t.execute("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, expr_probs, kind, sharp, eyes, fq_v) "
                          "VALUES(?,?,?,?,?,?,?,?, 'person', ?, ?, 1)", (ids[name], .3, .2, .3, .4, .99, emb, neutral, sharp, eyes))
        c.ids = ids
        yield c
        with db.tx() as t:
            t.execute(f"DELETE FROM faces WHERE photo_id IN ({','.join('?' * len(ids))})", list(ids.values()))
        c.delete(f"/api/folders/{r.json()['id']}")


def test_pick_and_reject_are_kept_and_filterable(client):
    ids = client.ids
    client.post("/api/photos/marks", json={"photo_ids": [ids["cu_b"]], "pick": 1})
    client.post("/api/photos/marks", json={"photo_ids": [ids["cu_a"], ids["cu_c"]], "pick": -1})
    names = lambda **p: sorted(i["name"][:-4] for i in client.get("/api/photos", params={"limit": 1000, **p}).json()["items"]  # noqa: E731
                               if i["name"].startswith("cu_"))
    assert names(pick=1) == ["cu_b"] and names(pick=-1) == ["cu_a", "cu_c"] and names(pick=0) == ["cu_other"]
    item = next(i for i in client.get("/api/photos", params={"limit": 1000}).json()["items"] if i["name"] == "cu_b.jpg")
    assert item["pick"] == 1
    client.post("/api/photos/marks", json={"photo_ids": [ids["cu_b"]], "pick": 0})
    assert "cu_b" in names(pick=0)
    assert client.post("/api/photos/marks", json={"photo_ids": [ids["cu_b"]], "pick": 2}).status_code == 422
    client.post("/api/photos/marks", json={"photo_ids": list(ids.values()), "pick": 0})


def test_cull_info_gives_faces_bursts_and_hints(client):
    ids = client.ids
    info = {x["id"]: x for x in client.post("/api/cull/info", json={"ids": list(ids.values())}).json()["items"]}
    a, b, c, other = (info[ids[n]] for n in ("cu_a", "cu_b", "cu_c", "cu_other"))
    assert a["faces"][0]["eyes"] == "eyes closed or looking down" and "Eyes closed or looking down" in a["hints"]
    assert c["faces"][0]["focus"] == "soft" and "Face soft" in c["hints"]
    # one moment, three frames: the open-eyed, sharp one is the best of them
    assert a["group"]["key"] == b["group"]["key"] == c["group"]["key"] and a["group"]["size"] == 3
    assert b["group"]["best"] == ids["cu_b"] and "Best of 3" in b["hints"]
    assert not any(h.startswith("Best") for h in a["hints"] + c["hints"])
    assert other["group"] is None and other["faces"] == [] and other["hints"] == []
    # only the photos asked about count towards a group
    two = {x["id"]: x for x in client.post("/api/cull/info", json={"ids": [ids["cu_a"], ids["cu_c"]]}).json()["items"]}
    assert two[ids["cu_a"]]["group"]["size"] == 2
