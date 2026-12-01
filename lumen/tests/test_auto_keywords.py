import time
import xml.etree.ElementTree as ET

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lumen import db, marks
from lumen.server import app


def wait(pred, timeout=30):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("autokw")
    for i in range(3):
        Image.new("RGB", (640 + i, 480), (40, 40, 210)).save(root / f"ak_{i}.jpg")
    # Another app already wrote a keyword hierarchy for this one.
    (root / "ak_0.xmp").write_text(
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/" '
        'xmlns:lr="http://ns.adobe.com/lightroom/1.0/">'
        '<dc:subject><rdf:Bag><rdf:li>Holidays</rdf:li></rdf:Bag></dc:subject>'
        '<lr:hierarchicalSubject><rdf:Bag><rdf:li>Trips|Holidays</rdf:li></rdf:Bag></lr:hierarchicalSubject>'
        '</rdf:Description></rdf:RDF></x:xmpmeta>')
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        wait(lambda: (lambda s: s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 3)(
            c.get("/api/status").json()))
        wait(lambda: not db.one("SELECT 1 FROM photos WHERE xmp_v=0"))
        c.root = root
        yield c
        c.put("/api/settings", json={"write_xmp": False, "write_auto_keywords": False})
        c.delete(f"/api/folders/{r.json()['id']}")


def bags(path, tag):
    root = ET.parse(path).getroot()
    return [li.text for el in root.iter(marks._q(*tag.split(":"))) for li in el.iter(marks._q("rdf", "li"))]


def test_auto_keywords_are_written_grouped_and_kept_apart(client, monkeypatch):
    monkeypatch.setattr(marks, "auto_keywords", lambda pid: ["sea", "blue sky"]
                        if db.get_setting("write_auto_keywords") == "1" else [])
    s = client.put("/api/settings", json={"write_xmp": True, "write_auto_keywords": True}).json()
    assert s["write_auto_keywords"] is True
    side = client.root / "ak_0.xmp"
    wait(lambda: "Lumen|sea" in bags(side, "lr:hierarchicalSubject"))
    assert set(bags(side, "dc:subject")) == {"Holidays", "sea", "blue sky"}
    assert set(bags(side, "lr:hierarchicalSubject")) == {"Trips|Holidays", "Lumen|sea", "Lumen|blue sky"}
    wait(lambda: (client.root / "ak_1.xmp").exists())                 # every photo gets one (a background job)
    # Reading it back: your keyword is a tag, Lumen's suggestions are not.
    rating, keywords = marks.read_sidecar(str(client.root / "ak_0.jpg"))
    assert keywords == ["Holidays"]

    # Switching it off takes Lumen's keywords out again and leaves the rest.
    client.put("/api/settings", json={"write_auto_keywords": False})
    wait(lambda: "Lumen|sea" not in bags(side, "lr:hierarchicalSubject"))
    assert bags(side, "dc:subject") == ["Holidays"] and bags(side, "lr:hierarchicalSubject") == ["Trips|Holidays"]


def test_real_tags_come_from_what_lumen_sees(client):
    db.set_setting("write_auto_keywords", "1")
    pid = db.one("SELECT id FROM photos WHERE path LIKE '%ak_2.jpg'")["id"]
    from lumen import describe
    d = describe.describe(pid)
    from lumen import look, signals
    measured = look.tags(db.one("SELECT look FROM photos WHERE id=?", (pid,))["look"])
    assert marks.auto_keywords(pid) == (list(d["tags"]) if d else []) + signals.tags(pid) + measured
    assert all(":" in t and t.split(":")[0] in signals.TAG_FAMILIES for t in signals.tags(pid))
    db.set_setting("write_auto_keywords", "0")
    assert marks.auto_keywords(pid) == []
