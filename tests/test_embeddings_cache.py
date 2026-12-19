from __future__ import annotations

import sys
import types

from config.settings import Settings
from core import embeddings


def test_sentence_transformer_model_is_cached(monkeypatch):
    calls = 0

    class FakeModel:
        def get_sentence_embedding_dimension(self):
            return 384

    def fake_st(name):
        nonlocal calls
        calls += 1
        return FakeModel()

    fake_mod = types.SimpleNamespace(SentenceTransformer=fake_st)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)
    monkeypatch.setattr(embeddings, "_ST_MODEL_CACHE", {})

    settings = Settings(local_embedding_model="fake/mini-model")
    e1 = embeddings.SentenceTransformerEmbedder(settings)
    e2 = embeddings.SentenceTransformerEmbedder(settings)

    assert calls == 1
    assert e1._model is e2._model


def test_embed_query_caches_repeated_questions():
    import numpy as np

    class CountingEmbedder(embeddings.BaseEmbedder):
        def __init__(self) -> None:
            self.calls = 0

        def embed(self, texts: list[str]) -> np.ndarray:
            self.calls += 1
            return np.ones((len(texts), 4), dtype=np.float32)

    emb = CountingEmbedder()
    v1 = emb.embed_query("when did the slide happen?")
    v2 = emb.embed_query("when did the slide happen?")
    assert emb.calls == 1
    assert np.allclose(v1, v2)

