import json
import os
import sys
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

from src.chunking import Chunk
from src.config import MAX_LLM_CALLS_PER_DAY, MAX_QUESTIONS_PER_SESSION
from src.ingest import IngestError, KnowledgeBase, UploadedFile, fingerprint

LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "query_logs.jsonl"
LOG_SWITCH = "POLICYSCOUT_LOG_QUERIES"
UPLOAD_FAILED_MESSAGE = "These files could not be processed. Please try different files."


@dataclass
class UploadState:
    knowledge_base: KnowledgeBase | None = None
    failed_fingerprint: str | None = None
    error: str | None = None


def sync_uploads(
    files: list[UploadedFile],
    state: UploadState,
    build: Callable[[list[UploadedFile]], KnowledgeBase],
) -> UploadState:
    if not files:
        return UploadState()
    current = fingerprint(files)
    # Streamlit reruns the whole script on every click, so neither a good nor a failed
    # set of files is processed twice.
    if state.knowledge_base is not None and state.knowledge_base.fingerprint == current:
        return state
    if state.failed_fingerprint == current:
        return state
    try:
        return UploadState(knowledge_base=build(files))
    except IngestError as error:
        return UploadState(failed_fingerprint=current, error=str(error))
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return UploadState(failed_fingerprint=current, error=UPLOAD_FAILED_MESSAGE)


def _utc_today() -> date:
    return datetime.now(timezone.utc).date()


class DailyCounter:
    def __init__(self, clock: Callable[[], date] = _utc_today):
        self._clock = clock
        self._lock = threading.Lock()
        self._day = clock()
        self._count = 0

    def used(self) -> int:
        with self._lock:
            self._roll_over()
            return self._count

    def increment(self) -> None:
        with self._lock:
            self._roll_over()
            self._count += 1

    def _roll_over(self) -> None:
        today = self._clock()
        if today != self._day:
            self._day, self._count = today, 0


def can_ask(questions_asked: int, daily: DailyCounter) -> bool:
    return questions_asked < MAX_QUESTIONS_PER_SESSION and daily.used() < MAX_LLM_CALLS_PER_DAY


def previous_question(messages: list[dict]) -> str | None:
    questions = [message["content"] for message in messages if message["role"] == "user"]
    return questions[-1] if questions else None


def history_pairs(messages: list[dict]) -> list[tuple[str, str]]:
    return [
        (question["content"], answer["content"])
        for question, answer in zip(messages, messages[1:])
        if question["role"] == "user" and answer["role"] == "assistant"
    ]


def log_query(question: str, chunks: list[Chunk], answer: str, log_file: Path = LOG_FILE) -> None:
    # Off unless explicitly enabled: on the public demo, visitors' questions must not be stored.
    if os.getenv(LOG_SWITCH) != "1":
        return
    log_file.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "timestamp": datetime.now().astimezone().isoformat(),
        "question": question,
        "chunk_ids": [chunk["chunk_id"] for chunk in chunks],
        "scores": [chunk.get("similarity_score") for chunk in chunks],
        "answer": answer,
    }
    with open(log_file, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")
