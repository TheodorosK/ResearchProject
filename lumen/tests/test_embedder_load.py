"""The model's two halves are put in place together: another thread never sees one without the other."""
import sys
import threading
import time
import types

import numpy as np

from lumen import config, embedder


def _fresh_store(monkeypatch):
    """No phrases remembered from earlier tests: these tests are about loading the model."""
    from lumen import db

    db.init()
    with db.tx() as c:
        c.execute("DELETE FROM text_vectors")
    monkeypatch.setattr(embedder, "_text_store", embedder._TextStore())


class _Stub:
    fail_on_accel = False

    def __init__(self, name, cache_dir=None, providers=()):
        time.sleep(0.2)                                    # loading takes a while
        if self.fail_on_accel and providers[0] != "CPUExecutionProvider":
            raise RuntimeError("accelerator refused the model")
        self.providers = providers

    def embed(self, items, batch_size=None):
        return [np.ones(4, np.float32) for _ in items]


class _Image(_Stub):
    pass


class _Text(_Stub):
    fail_on_accel = True


def test_half_loaded_model_is_never_visible(monkeypatch):
    _fresh_store(monkeypatch)
    fake = types.ModuleType("fastembed")
    fake.ImageEmbedding, fake.TextEmbedding = _Image, _Text
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    monkeypatch.setattr(embedder, "register_models", lambda: None)
    monkeypatch.setattr(embedder, "pick_device", lambda: (["DmlExecutionProvider", "CPUExecutionProvider"], "GPU"))
    e = embedder.FastEmbedder(next(iter(config.MODELS)))
    errors, results = [], []

    def ask():
        try:
            results.append(e.embed_texts(["a dog"]).shape)
        except Exception as ex:                             # the bug: 'NoneType' object has no attribute 'embed'
            errors.append(repr(ex))

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for t in threads:
        t.start()
        time.sleep(0.05)
    for t in threads:
        t.join(10)
    assert not errors and len(results) == 4
    assert e.device.startswith("CPU") and e.state == "ready"


class _FlakyText(_Stub):
    calls = 0

    def __init__(self, name, cache_dir=None, providers=()):
        type(self).calls += 1
        if type(self).calls <= 2:                           # accelerator and CPU both fail the first time
            raise RuntimeError("model file still being written")
        super().__init__(name, cache_dir, providers)


def test_a_failed_load_is_retried_not_left_half_done(monkeypatch):
    _fresh_store(monkeypatch)
    fake = types.ModuleType("fastembed")
    fake.ImageEmbedding, fake.TextEmbedding = _Image, _FlakyText
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    monkeypatch.setattr(embedder, "register_models", lambda: None)
    monkeypatch.setattr(embedder, "pick_device", lambda: (["DmlExecutionProvider", "CPUExecutionProvider"], "GPU"))
    e = embedder.FastEmbedder(next(iter(config.MODELS)))
    try:
        e.embed_texts(["a dog"])
        raise AssertionError("the first load should fail")
    except RuntimeError as ex:
        assert "still being written" in str(ex)
    assert e.state.startswith("failed to load")
    assert e.embed_texts(["a dog"]).shape == (1, 4)         # tried again, not 'NoneType' has no 'embed'


def test_phrases_are_remembered_between_runs(monkeypatch):
    # Pages ask about the same phrases on every start: after the first time they need no model at all.
    from lumen import db

    db.init()
    loads = []

    class _CountingText(_Stub):
        def __init__(self, *a, **k):
            loads.append(1)
            super().__init__(*a, **k)

    fake = types.ModuleType("fastembed")
    fake.ImageEmbedding, fake.TextEmbedding = _Image, _CountingText
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    monkeypatch.setattr(embedder, "register_models", lambda: None)
    monkeypatch.setattr(embedder, "pick_device", lambda: (["CPUExecutionProvider"], "CPU"))
    key = next(iter(config.MODELS))
    with db.tx() as c:
        c.execute("DELETE FROM text_vectors WHERE model=?", (key,))
    monkeypatch.setattr(embedder, "_text_store", embedder._TextStore())
    first = embedder.FastEmbedder(key).embed_texts(["a quiet street", "a sunset", "a quiet street"])
    assert first.shape == (3, 4) and len(loads) == 1
    monkeypatch.setattr(embedder, "_text_store", embedder._TextStore())          # a fresh start of Lumen
    again = embedder.FastEmbedder(key).embed_texts(["a sunset", "a quiet street"])
    assert len(loads) == 1 and np.allclose(again[1], first[0])                     # no model needed
