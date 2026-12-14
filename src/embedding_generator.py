import numpy as np
from sentence_transformers import SentenceTransformer

from src.chunking import Chunk, make_chunk, recursive_split
from src.config import EMBEDDING_MODEL, MAX_CHUNK_TOKENS, QUERY_PREFIX

BATCH_SIZE = 16


def load_model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


def embed_chunks(model: SentenceTransformer, chunks: list[Chunk]) -> np.ndarray:
    return _encode(model, [chunk["embed_text"] for chunk in chunks])


def embed_query(model: SentenceTransformer, question: str) -> np.ndarray:
    # BGE expects this instruction on queries only; passages are embedded as-is.
    return _encode(model, [QUERY_PREFIX + question])


def enforce_token_limit(model: SentenceTransformer, chunks: list[Chunk]) -> list[Chunk]:
    fitted = []
    for chunk in chunks:
        fitted.extend(_fit_chunk(model, chunk))
    return fitted


def _fit_chunk(model: SentenceTransformer, chunk: Chunk) -> list[Chunk]:
    if _token_count(model, chunk["embed_text"]) <= MAX_CHUNK_TOKENS:
        return [chunk]
    halves = recursive_split(chunk["text"], max(len(chunk["text"]) // 2, 1))
    if len(halves) < 2:
        return [chunk]
    pieces = [make_chunk(chunk["document_name"], chunk["section"], half) for half in halves]
    return [fitted for piece in pieces for fitted in _fit_chunk(model, piece)]


def _token_count(model: SentenceTransformer, text: str) -> int:
    return len(model.tokenizer.encode(text, add_special_tokens=True))


def _encode(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    vectors = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.astype(np.float32)
