import faiss
import numpy as np


def build_index(embeddings: np.ndarray) -> faiss.Index:
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Cannot build an index without embeddings.")
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
    # Vectors are normalized, so inner product equals cosine similarity.
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def search(index: faiss.Index, query_vector: np.ndarray, top_k: int) -> list[tuple[int, float]]:
    k = min(top_k, index.ntotal)
    if k < 1:
        return []
    scores, positions = index.search(np.ascontiguousarray(query_vector, dtype=np.float32), k)
    return [
        (int(position), float(score))
        for score, position in zip(scores[0], positions[0])
        if position >= 0
    ]
