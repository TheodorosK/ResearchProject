import numpy as np
import pytest

from lumen import dates, embedder, feelings, search


@pytest.fixture
def library(monkeypatch):
    """Twelve made-up photos: dimension 0 is 'street photography', dimension 1 is 'melancholy'."""
    rng = np.random.default_rng(1)
    mat = rng.normal(0, 0.05, (12, 4)).astype(np.float32)
    mat[0, :2] = (1.0, 1.0)     # a melancholic street photo
    mat[1, :2] = (1.0, 0.0)     # a cheerful street photo
    mat[2, :2] = (0.0, 1.0)     # a melancholic empty beach
    mat[3, :2] = (0.5, 0.5)     # somewhat of both
    subject_v = np.array([1, 0, 0, 0], np.float32)
    monkeypatch.setattr(embedder, "embed_query", lambda text: subject_v)
    monkeypatch.setattr(search, "feeling_scores", lambda text, m: search.robust_z(m @ np.array([0, 1, 0, 0], np.float32)))
    return np.arange(100, 112), mat


def understood(q):
    u = {"people": [], "places": [], "when": dates.When(), "feelings": [f for f, _ in feelings.found(q)]}
    return u


def explain(library, tiers, feel="photo", q="street photography melancholy"):
    ids, mat = library
    hits = [{"id": int(ids[k]), "tier": t} for k, t in tiers.items()]
    search._explain(hits, ids, mat, understood(q), q, True, feel, {}, {})
    return {h["id"] - 100: h for h in hits}


def test_spot_on_needs_both_the_subject_and_the_feeling(library):
    out = explain(library, {0: "best", 1: "best", 2: "best", 3: "best"})
    assert out[0]["tier"] == "best"
    assert out[0]["reasons"] == ["Looks like street photography", "Strongly melancholic"]
    # strong on one part only: no longer "Spot on", and the reason says what's missing
    assert out[1]["tier"] != "best" and "Not very melancholic" in out[1]["reasons"]
    assert out[2]["tier"] != "best" and "Less like street photography" in out[2]["reasons"]


def test_a_part_that_does_not_match_at_all_makes_it_only_possible(library):
    out = explain(library, {1: "good", 2: "good"})
    assert out[1]["tier"] == "maybe" and out[2]["tier"] == "maybe"


def test_a_feeling_alone_is_not_gated(library):
    out = explain(library, {2: "best", 1: "best"}, q="melancholy")
    assert out[2]["tier"] == "best" and out[2]["reasons"] == ["Strongly melancholic"]
    assert out[1]["tier"] == "best" and "reasons" not in out[1]     # nothing to gate on, nothing to say


def test_people_scope_names_the_faces(library):
    ids, mat = library
    hits = [{"id": 100, "tier": "best"}]
    p = np.full(len(ids), np.nan)
    p[0] = 0.8
    search._explain(hits, ids, mat, understood("street photography melancholy"), "street photography melancholy",
                    True, "people", {"sadness": p}, {})
    assert "Sad faces" in hits[0]["reasons"] and not any("melancholic" in r for r in hits[0]["reasons"])


def test_where_who_when_and_written_words_are_reasons(library):
    ids, mat = library
    u = {"people": [{"name": "Maria"}], "places": [{"label": "Crete"}], "when": dates.When(labels=["Summer 2019"], years={2019}),
         "feelings": []}
    hits = [{"id": 100, "tier": "best"}]
    search._explain(hits, ids, mat, u, "taverna", False, "both", {}, {100: 1.0})
    assert hits[0]["reasons"] == ["With Maria", "In Crete", "Summer 2019", "Has those words written in it"]
    assert hits[0]["tier"] == "best"
