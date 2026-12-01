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


def test_prototypes_are_mean_centred_and_unit_length():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("bp", Path(__file__).parent.parent / "tools" / "build_emotion_prototypes.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(8, 16))
    X = np.concatenate([c + 0.1 * rng.normal(size=(30, 16)) for c in centres])
    labels = np.repeat(np.arange(8), 30)
    protos = bp.prototypes(X, labels)
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    for k, name in enumerate(bp.EMOTIONS):
        want = Xn[labels == k].mean(0) - Xn.mean(0)
        assert np.allclose(protos[name], want / np.linalg.norm(want), atol=2e-3)       # float16
        # the prototype ranks its own emotion's photos highest
        s = Xn @ protos[name].astype(np.float32)
        assert s[labels == k].mean() > s[labels != k].mean()


def test_shipped_prototypes_cover_the_feelings_they_name():
    data = np.load(feelings._PROTO_FILE)
    models = {k.split(":")[0] for k in data.files}
    assert "siglip2" in models
    for model in models:
        for emotion in set(feelings.PROTOTYPES.values()):
            v = data[f"{model}:{emotion}"].astype(np.float32)
            assert abs(np.linalg.norm(v) - 1) < 1e-2
    assert feelings.prototype("melancholy", "siglip2") is not None
    assert feelings.prototype("a dog", "siglip2") is None                 # no feeling, no prototype
    assert feelings.prototype("hopeful", "siglip2") is None               # EmoSet has no 'hope'
    assert feelings.prototype("melancholy", "no-such-model") is None
