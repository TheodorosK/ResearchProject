import numpy as np
import pytest

from lumen import db, embedder, feelings, search


@pytest.mark.parametrize("asked, meant", [
    ("I want to find street photography photos that bring about melancholy?", "street photography melancholy"),
    ("show me pictures with a sense of awe", "awe"),
    ("photos that feel hopeful", "hopeful"),
    ("Can you find photos that make me feel calm", "calm"),
    ("Θέλω να βρω φωτογραφίες που βγάζουν μελαγχολία", "μελαγχολία"),
    # ordinary searches are left exactly as typed
    ("a dog on the beach", "a dog on the beach"),
    ("I am sad", "I am sad"),
    ("Maria smiling in Crete", "Maria smiling in Crete"),
])
def test_conversation_is_taken_out(asked, meant):
    assert feelings.clean(asked) == meant


@pytest.mark.parametrize("text, felt, rest", [
    ("street photography melancholy", ["melancholy"], "street photography"),
    ("I am sad", ["sadness"], ""),
    ("μελαγχολικός δρόμος", ["melancholy"], "δρόμος"),
    ("Μελαγχολία", ["melancholy"], ""),
    ("a happy summer day", ["joy"], "happy summer day".replace("happy ", "")),
    ("scary forest at night", ["fear"], "forest at night"),
    ("a dog on the beach", [], "a dog on the beach"),
])
def test_feelings_are_recognised(text, felt, rest):
    assert [f for f, _ in feelings.found(text)] == felt
    r, prompts = feelings.visual(text)
    assert r == rest and bool(prompts) == bool(felt)
    if felt:
        assert all(p in prompts for p in feelings.FEELINGS[felt[0]][1])


def test_every_feeling_has_words_and_pictures():
    for name, (words, prompts) in feelings.FEELINGS.items():
        assert len(words) >= 5 and len(prompts) >= 3, name
        assert any(not w.isascii() for w in words), f"{name} has no Greek words"


def test_feeling_searches_mix_in_what_the_feeling_looks_like():
    db.init()
    plain = search.query_vector("street photography")
    felt = search.query_vector("street photography melancholy")
    assert abs(np.linalg.norm(felt) - 1) < 1e-5
    want = embedder.embed_phrases(["street photography, " + p for p in feelings.FEELINGS["melancholy"][1]])
    assert float(felt @ want) > float(embedder.embed_query("street photography melancholy") @ want)
    assert np.allclose(search.query_vector("a dog"), embedder.embed_query("a dog"))       # no feeling: unchanged
    assert search.understand("I want to find photos that feel eerie")["feelings"] == ["fear"]
    assert plain.shape == felt.shape
