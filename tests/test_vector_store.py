import numpy as np
import pytest

from src.vector_store import build_index, search


def test_search_returns_positions_by_score():
    vecs = np.eye(3, dtype=np.float32)
    hits = search(build_index(vecs), vecs[[1]], top_k=2)
    assert hits[0] == (1, pytest.approx(1.0)) and len(hits) == 2


def test_search_scores_descending_and_types():
    vecs = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
    hits = search(build_index(vecs), np.array([[1, 0]], dtype=np.float32), top_k=3)
    assert [position for position, _ in hits] == [0, 1, 2]
    assert all(isinstance(p, int) and isinstance(s, float) for p, s in hits)


def test_search_caps_top_k_at_index_size():
    vecs = np.eye(2, dtype=np.float32)
    assert len(search(build_index(vecs), vecs[[0]], top_k=10)) == 2


def test_build_index_rejects_empty():
    with pytest.raises(ValueError):
        build_index(np.zeros((0, 384), dtype=np.float32))


def test_build_index_accepts_float64_input():
    assert build_index(np.eye(2)).ntotal == 2
