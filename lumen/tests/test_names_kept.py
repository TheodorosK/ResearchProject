"""Re-reading a photo (an edited or re-synced file, a new Lumen version) must keep the names you gave."""
import numpy as np
from PIL import Image

from lumen import db, faces


def _face(box, emb):
    return {"box": box, "score": 0.9, "embedding": np.asarray(emb, np.float32),
            "thumb": Image.new("RGB", (8, 8))}


def test_redetected_faces_keep_their_person(tmp_path):
    db.init()
    with db.tx() as c:
        fid = c.execute("INSERT INTO folders(path, added_at) VALUES(?, ?)", (str(tmp_path), db.now())).lastrowid
        pid = c.execute("INSERT INTO photos(path, folder_id, size, mtime, status) VALUES(?,?,?,?,?)",
                        (str(tmp_path / "a.jpg"), fid, 1, 1.0, "ready")).lastrowid
        person = c.execute("INSERT INTO persons(created_at, name) VALUES(?, 'Maria')", (db.now(),)).lastrowid
        stranger = c.execute("INSERT INTO persons(created_at, name) VALUES(?, 'Nikos')", (db.now(),)).lastrowid
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=128), rng.normal(size=128)
        for box, emb, who in (((0.1, 0.1, 0.2, 0.2), a, person), ((0.6, 0.1, 0.2, 0.2), b, stranger)):
            c.execute("INSERT INTO faces(photo_id, x, y, w, h, score, embedding, person_id) VALUES(?,?,?,?,?,?,?,?)",
                      (pid, *box, 0.9, np.asarray(emb, np.float16).tobytes(), who))
    with db.tx() as c:
        prev = c.execute("SELECT id, x, y, w, h, embedding, person_id, locked FROM faces WHERE photo_id=?",
                         (pid,)).fetchall()
        c.execute("DELETE FROM faces WHERE photo_id=?", (pid,))
        # Maria found again, a little shifted; where Nikos was there is now a different face; and a new one.
        faces.save_faces(c, pid, [_face((0.11, 0.1, 0.2, 0.2), a + 0.05 * rng.normal(size=128)),
                                  _face((0.6, 0.1, 0.2, 0.2), rng.normal(size=128)),
                                  _face((0.4, 0.6, 0.2, 0.2), rng.normal(size=128))], previous=prev)
    got = sorted((r["x"], r["person_id"]) for r in db.q("SELECT x, person_id FROM faces WHERE photo_id=?", (pid,)))
    with db.tx() as c:                     # leave the library as it was for the other tests
        c.execute("DELETE FROM faces WHERE photo_id=?", (pid,))
        c.execute("DELETE FROM photos WHERE id=?", (pid,))
        c.execute("DELETE FROM folders WHERE id=?", (fid,))
        c.execute("DELETE FROM persons WHERE id IN (?, ?)", (person, stranger))
    assert got == [(0.11, person), (0.4, None), (0.6, None)]
