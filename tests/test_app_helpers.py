import json
from datetime import date

from src.config import MAX_LLM_CALLS_PER_DAY, MAX_QUESTIONS_PER_SESSION
from src.session import DailyCounter, can_ask, history_pairs, log_query, previous_question


class Clock:
    def __init__(self, today):
        self.today = today

    def __call__(self):
        return self.today


def test_can_ask_until_session_limit():
    daily = DailyCounter()
    assert can_ask(MAX_QUESTIONS_PER_SESSION - 1, daily)
    assert not can_ask(MAX_QUESTIONS_PER_SESSION, daily)


def test_can_ask_false_once_daily_limit_reached():
    daily = DailyCounter()
    for _ in range(MAX_LLM_CALLS_PER_DAY):
        daily.increment()
    assert not can_ask(0, daily)


def test_daily_counter_resets_on_new_utc_date():
    clock = Clock(date(2026, 12, 11))
    daily = DailyCounter(clock=clock)
    daily.increment()
    daily.increment()
    assert daily.used() == 2
    clock.today = date(2026, 12, 12)
    assert daily.used() == 0
    daily.increment()
    assert daily.used() == 1


def test_previous_question_is_last_user_message():
    messages = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    assert previous_question(messages) == "q2"
    assert previous_question([]) is None


def test_history_pairs_in_order_ignoring_unpaired():
    messages = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "q3"}]
    assert history_pairs(messages) == [("q1", "a1"), ("q2", "a2")]


def test_log_query_disabled_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("POLICYSCOUT_LOG_QUERIES", raising=False)
    log_file = tmp_path / "logs" / "q.jsonl"
    log_query("q", [{"chunk_id": "c1"}], "a", log_file=log_file)
    assert not log_file.exists()


def test_log_query_writes_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setenv("POLICYSCOUT_LOG_QUERIES", "1")
    log_file = tmp_path / "logs" / "q.jsonl"
    log_query("q", [{"chunk_id": "c1", "similarity_score": 0.7}], "a", log_file=log_file)
    entry = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
    assert entry["question"] == "q" and entry["answer"] == "a" and entry["chunk_ids"] == ["c1"]


from types import SimpleNamespace

from src.ingest import IngestError, fingerprint
from src.session import UPLOAD_FAILED_MESSAGE, UploadState, sync_uploads

FILES = [("a.txt", b"alpha")]


class FakeBuilder:
    def __init__(self, error=None):
        self.calls = 0
        self.error = error

    def __call__(self, files):
        self.calls += 1
        if self.error:
            raise self.error
        return SimpleNamespace(fingerprint=fingerprint(files))


def test_sync_builds_once_for_unchanged_files():
    build = FakeBuilder()
    state = sync_uploads(FILES, UploadState(), build)
    state = sync_uploads(FILES, state, build)
    assert build.calls == 1 and state.knowledge_base is not None and state.error is None


def test_sync_rebuilds_when_files_change():
    build = FakeBuilder()
    state = sync_uploads(FILES, UploadState(), build)
    sync_uploads([("b.txt", b"beta")], state, build)
    assert build.calls == 2


def test_sync_remembers_failed_upload_and_does_not_retry():
    build = FakeBuilder(IngestError("No readable text found in a.txt."))
    state = sync_uploads(FILES, UploadState(), build)
    state = sync_uploads(FILES, state, build)
    assert build.calls == 1 and state.knowledge_base is None
    assert state.error == "No readable text found in a.txt."


def test_sync_turns_unexpected_errors_into_friendly_message():
    state = sync_uploads(FILES, UploadState(), FakeBuilder(RuntimeError("boom")))
    assert state.error == UPLOAD_FAILED_MESSAGE and state.knowledge_base is None


def test_sync_clears_state_when_files_removed():
    build = FakeBuilder()
    state = sync_uploads(FILES, UploadState(), build)
    assert sync_uploads([], state, build) == UploadState()
