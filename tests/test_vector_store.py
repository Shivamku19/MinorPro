from __future__ import annotations

import numpy as np
import pytest

from core.vector_store import VectorStore


def test_vector_store_validates_init_args():
    with pytest.raises(ValueError, match="positive"):
        VectorStore(0, backend="numpy")
    with pytest.raises(ValueError, match="unsupported backend"):
        VectorStore(4, backend="unknown")


def test_vector_store_add_handles_empty_and_bad_dims():
    store = VectorStore(3, backend="numpy")
    store.add(np.zeros((0, 3), dtype=np.float32), [])
    assert store.size == 0

    with pytest.raises(ValueError, match="2D"):
        store.add(np.array([1.0, 0.0, 0.0]), [{"id": 1}])

    with pytest.raises(ValueError, match="mismatch"):
        store.add(np.eye(3, dtype=np.float32), [{"id": 1}])

    with pytest.raises(ValueError, match="expected dimension 3"):
        store.add(np.ones((1, 2), dtype=np.float32), [{"id": 1}])


def test_vector_store_search_edge_cases_and_roundtrip(tmp_path):
    store = VectorStore(3, backend="numpy")
    assert store.search(np.array([1.0, 0.0, 0.0])) == []

    vecs = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    payloads = [{"id": "a"}, {"id": "b"}]
    store.add(vecs, payloads)

    assert store.search(np.array([1.0, 0.0, 0.0]), top_k=0) == []
    with pytest.raises(ValueError, match="query dimension"):
        store.search(np.array([1.0, 0.0]))

    hits = store.search(np.array([0.1, 0.9, 0.0]), top_k=1)
    assert len(hits) == 1
    assert store.payload(hits[0].index)["id"] == "b"

    path = tmp_path / "store.pkl"
    store.save(path)
    loaded = VectorStore.load(path, backend="numpy")
    assert loaded.size == 2
    assert loaded.payloads == payloads
    assert np.allclose(loaded.score_all(np.array([1.0, 0.0, 0.0])), [1.0, 0.0], atol=1e-6)
