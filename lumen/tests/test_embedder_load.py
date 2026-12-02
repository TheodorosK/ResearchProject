"""The model's two halves are put in place together: another thread never sees one without the other."""
import sys
import threading
import time
import types

import numpy as np

from lumen import config, embedder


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
