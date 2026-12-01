import json
from pathlib import Path

import numpy as np
import pytest

from lumen import intent, signals

CASES = json.loads((Path(__file__).parent / "evals" / "search_eval_cases.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["q"] for c in CASES])
def test_parser_reads_the_slots(case):
    got = intent.parse(case["q"].split(" -")[0])
    for slot, want in case["slots"].items():
        assert got[slot] == want, (case["q"], slot, got[slot], want)


def test_the_five_categories_are_covered():
    cats = {c["category"] for c in CASES}
    assert cats == {"conversational_emotion", "literal", "movement_modifiers", "pure_emotion", "adversarial"}
    assert 25 <= len(CASES) <= 40


def test_explicit_movement_overrides_the_feeling():
    p = intent.parse("joyful stillness")
    assert p["movement"] == "still" and p["implied_movement"] == [] and p["modifiers"]


def test_every_slot_label_is_a_signal():
    from lumen import look

    for _, (fam, lab) in intent.SLOT_WORDS:
        assert lab in (look.LABELS if fam == "look" else signals.FAMILIES[fam]), (fam, lab)
    for labs in intent.IMPLIED_MOVEMENT.values():
        assert all(lab in signals.FAMILIES["motion"] for lab in labs)


def test_style_spectrum_adds_up_to_100(monkeypatch):
    rng = np.random.default_rng(0)
    for _ in range(20):
        sig = {"style": {lab: float(z) for lab, z in zip(signals.labels("style"), rng.normal(0, 2, 10))}}
        monkeypatch.setattr(signals, "of_photo", lambda pid: sig)
        full = signals.spectrum(1, min_share=0)
        assert sum(x["percent"] for x in full) == 100
        assert [x["percent"] for x in full] == sorted((x["percent"] for x in full), reverse=True)
        top = max(sig["style"], key=sig["style"].get)
        assert full[0]["label"] == top


def test_search_reports_slots_parts_and_can_drop_a_slot():
    import time

    from fastapi.testclient import TestClient
    from PIL import Image

    from lumen.server import app
    import tempfile
    root = Path(tempfile.mkdtemp())
    for i, rgb in enumerate([(200, 30, 30), (30, 30, 200), (30, 200, 30), (90, 90, 90)] * 3):
        Image.new("RGB", (640 + i, 480), rgb).save(root / f"in_{i}.jpg")
    with TestClient(app) as c:
        before = c.get("/api/status").json()["ready"]
        r = c.post("/api/folders", json={"path": str(root)})
        end = time.time() + 30
        while time.time() < end:
            s = c.get("/api/status").json()
            if s["pending"] == 0 and s["state"] == "idle" and s["ready"] >= before + 12:
                break
            time.sleep(0.05)
        try:
            _check_search(c)
        finally:
            c.delete(f"/api/folders/{r.json()['id']}")


def _check_search(c):
    if True:
        q = "I want to find street photography photos that bring about melancholy in the rain"
        res = c.get("/api/search", params={"q": q, "copies": "true"}).json()
        sl = res["parsed"]["slots"]
        assert sl["feelings"] == ["melancholy"] and sl["mood"] == ["rain"] and sl["style"] == ["street"]
        assert res["parsed"]["tiers"]["best"] > res["parsed"]["tiers"]["good"]
        mine = [i for i in res["items"] if i["name"].startswith("in_")]
        assert mine and all({"still", "dynamic", "mood:rain"} <= set(i["parts"]) for i in mine)
        dropped = c.get("/api/search", params={"q": q, "ignore": "mood,feelings"}).json()["parsed"]
        assert dropped["slots"]["mood"] == [] and dropped["feelings"] == [] and set(dropped["ignored"]) == {"feelings", "mood"}
