import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, faces, feelings
from lumen.server import app


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


def expr(label, p=0.9):
    v = np.full(len(faces.EXPRESSIONS), (1 - p) / (len(faces.EXPRESSIONS) - 1), dtype=np.float16)
    v[faces.EXPRESSIONS.index(label)] = p
    return v.tobytes()


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("scope")
    # Same blue-grey picture for all, so only faces tell them apart; one has no people at all.
    for name in ("fs_sadface", "fs_happyface", "fs_noface"):
        Image.new("RGB", (640, 480), (60, 70, 160)).save(root / f"{name}.jpg")
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 3)(
            c.get("/api/status").json()))
        ids = {row["path"].rsplit("/", 1)[-1].rsplit("\\", 1)[-1][:-4]: row["id"]
               for row in db.q("SELECT id, path FROM photos WHERE path LIKE '%fs_%'")}
        emb = np.zeros(128, np.float16).tobytes()
        with db.tx() as t:
            for name, label in (("fs_sadface", "sadness"), ("fs_happyface", "happiness")):
                t.execute("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, expr_probs, kind) "
                          "VALUES(?,?,?,?,?,?,?,?, 'person')", (ids[name], .4, .3, .2, .3, .99, emb, expr(label)))
        c.ids = ids
        yield c
        with db.tx() as t:
            t.execute(f"DELETE FROM faces WHERE photo_id IN ({','.join('?' * len(ids))})", list(ids.values()))
        c.delete(f"/api/folders/{r.json()['id']}")


def ranked(c, **p):
    res = c.get("/api/search", params={"limit": 1000, **p}).json()
    return [i["name"][:-4] for i in res["items"] if i["name"].startswith("fs_")], res["parsed"]


def test_people_scope_needs_people_and_reads_their_faces(client):
    names, parsed = ranked(client, q="melancholy", feel="people")
    assert parsed["feelings"] == ["melancholy"] and parsed["feel"] == "people"
    assert "fs_noface" not in names                       # no people: not a match for 'in people'
    assert names[0] == "fs_sadface"                        # the sad face first
    names, _ = ranked(client, q="joyful", feel="people")
    assert names[0] == "fs_happyface"


def test_photo_scope_ignores_faces(client):
    names, _ = ranked(client, q="melancholy", feel="photo")
    assert set(names) == {"fs_sadface", "fs_happyface", "fs_noface"}
    # the three pictures are identical, so without faces deciding, none is pushed down for its face
    res = client.get("/api/search", params={"q": "melancholy", "feel": "photo", "limit": 1000}).json()["items"]
    z = {i["name"][:-4]: i["z"] for i in res if i["name"].startswith("fs_")}
    assert max(z.values()) - min(z.values()) < 0.5


def test_both_scope_keeps_photos_without_people(client):
    names, parsed = ranked(client, q="I want to find photos that bring about melancholy")
    assert parsed["feel"] == "both" and "fs_noface" in names
    assert names.index("fs_sadface") < names.index("fs_happyface")


def test_scope_is_checked(client):
    assert client.get("/api/search", params={"q": "sad", "feel": "faces"}).status_code == 400


def test_every_feeling_has_a_face():
    assert set(feelings.FACES) == set(feelings.FEELINGS)
    for label, prompt in feelings.FACES.values():
        assert label is None or label in faces.EXPRESSIONS
        assert prompt
