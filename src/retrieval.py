import re

from sentence_transformers import SentenceTransformer

from src.chunking import Chunk
from src.config import MIN_SCORE, SCORE_WINDOW, TOP_K
from src.embedding_generator import embed_query
from src.ingest import KnowledgeBase
from src.vector_store import search

# Shortness is not a marker: a short unrelated question combined with the previous one
# would borrow its score and slip past MIN_SCORE.
FOLLOW_UP_MARKERS = re.compile(
    r"^\s*(and|also)\b|\b(it|its|that|this|those|they|them|what about|how about|and for)\b",
    re.IGNORECASE,
)


def build_retrieval_query(question: str, previous_question: str | None) -> str:
    if previous_question and _is_follow_up(question):
        return f"{previous_question} {question}"
    return question


def select_relevant(
    hits: list[tuple[int, float]], min_score: float, window: float
) -> list[tuple[int, float]]:
    if not hits or hits[0][1] < min_score:
        return []
    cutoff = max(min_score, hits[0][1] - window)
    return [hit for hit in hits if hit[1] >= cutoff]


def merge_hits(hit_lists: list[list[tuple[int, float]]], top_k: int) -> list[tuple[int, float]]:
    best: dict[int, float] = {}
    for hits in hit_lists:
        for position, score in hits:
            best[position] = max(score, best.get(position, score))
    return sorted(best.items(), key=lambda hit: hit[1], reverse=True)[:top_k]


def retrieve(
    question: str,
    previous_question: str | None,
    knowledge_base: KnowledgeBase,
    model: SentenceTransformer,
) -> list[Chunk]:
    if not question.strip():
        return []
    # The bare question is always searched too, so a new question that merely
    # looks like a follow-up is not dragged toward the previous topic.
    queries = {question, build_retrieval_query(question, previous_question)}
    hit_lists = [search(knowledge_base.index, embed_query(model, query), TOP_K) for query in queries]
    relevant = select_relevant(merge_hits(hit_lists, TOP_K), MIN_SCORE, SCORE_WINDOW)
    return [
        {**knowledge_base.chunks[position], "similarity_score": score}
        for position, score in relevant
    ]


def _is_follow_up(question: str) -> bool:
    return bool(FOLLOW_UP_MARKERS.search(question))
