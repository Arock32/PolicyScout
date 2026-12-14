import numpy as np
import pytest

from src.config import MAX_CHUNK_TOKENS, QUERY_PREFIX
from src.embedding_generator import embed_chunks, embed_query, enforce_token_limit

pytestmark = pytest.mark.slow


def test_query_and_chunk_vectors_normalized_float32(model):
    q = embed_query(model, "sick leave")
    c = embed_chunks(model, [{"embed_text": "Leave > Sick\nTen days."}])
    assert q.shape == (1, c.shape[1]) and q.dtype == np.float32 and c.dtype == np.float32
    assert np.allclose(np.linalg.norm(q), 1, atol=1e-5) and np.allclose(np.linalg.norm(c), 1, atol=1e-5)


def test_query_prefix_added_only_to_queries(model):
    question = "How many sick days?"
    expected_query = model.encode([QUERY_PREFIX + question], normalize_embeddings=True)
    assert np.allclose(embed_query(model, question), expected_query, atol=1e-5)
    expected_chunk = model.encode(["Leave > Sick\nTen days."], normalize_embeddings=True)
    assert np.allclose(embed_chunks(model, [{"embed_text": "Leave > Sick\nTen days."}]), expected_chunk, atol=1e-5)


def test_enforce_token_limit_splits_long_chunk(model):
    long = {"document_name": "D", "section": "S", "text": "word " * 900,
            "embed_text": "D > S\n" + "word " * 900}
    out = enforce_token_limit(model, [long])
    assert len(out) > 1
    assert all(len(model.tokenizer.encode(c["embed_text"])) <= MAX_CHUNK_TOKENS for c in out)
    assert all(c["embed_text"].startswith("D > S\n") and c["section"] == "S" for c in out)


def test_enforce_token_limit_keeps_short_chunks_unchanged(model):
    chunk = {"document_name": "D", "section": "S", "text": "Short.", "embed_text": "D > S\nShort."}
    assert enforce_token_limit(model, [chunk]) == [chunk]
