import os
import subprocess
import sys

import pytest

import src.llm
from src.config import LLM_MAX_TOKENS, LLM_MODEL, LLM_TEMPERATURE
from src.llm import (
    EMPTY_ANSWER_MESSAGE,
    SYSTEM_PROMPT,
    LLMNotConfigured,
    build_messages,
    cited_chunks,
    friendly_error,
    generate_answer,
    get_client,
    stream_answer,
)

CHUNK = {"document_name": "D", "section": "S", "text": "T"}


def test_messages_tag_sources_and_wrap_context():
    msgs = build_messages("Q?", [CHUNK, {"document_name": "E", "section": "", "text": "U"}], [])
    content = msgs[-1]["content"]
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert "<context>" in content and "</context>" in content
    assert "[S1] D > S\nT" in content and "[S2] E\nU" in content
    assert content.rstrip().endswith("Q?")


def test_history_limited_to_last_two_turns_and_truncated():
    hist = [(f"q{i}", "a" * 1000) for i in range(4)]
    msgs = build_messages("Q?", [], hist)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in msgs if m["role"] == "user"][:2] == ["q2", "q3"]
    assert all(len(m["content"]) <= 600 for m in msgs if m["role"] == "assistant")


def test_system_prompt_has_the_eight_rules():
    assert SYSTEM_PROMPT.startswith("You answer questions using only the documents in <context>.")
    assert all(f"\n{n}. " in SYSTEM_PROMPT for n in range(1, 9))
    assert "\n9. " not in SYSTEM_PROMPT
    assert "[S2]" in SYSTEM_PROMPT


def test_cited_chunks_out_of_range_and_none():
    chunks = [{"chunk_id": str(i)} for i in range(3)]
    assert cited_chunks("x [S2] y [S9] [S2] [S0]", chunks) == [chunks[1]]
    assert cited_chunks("no tags", chunks) == chunks


def test_cited_chunks_keep_order_of_first_citation():
    chunks = [{"chunk_id": str(i)} for i in range(3)]
    assert cited_chunks("[S3] then [S1]", chunks) == [chunks[2], chunks[0]]


@pytest.mark.parametrize("kind, message", [
    ("rate_limit", "The demo is busy, please try again in a minute."),
    ("timeout", "The answer service is slow right now. Please retry."),
    ("connection", "The answer service is slow right now. Please retry."),
    ("auth", "The demo is not configured correctly."),
])
def test_friendly_error_maps_api_errors(api_errors, kind, message):
    assert friendly_error(api_errors[kind]) == message


def test_friendly_error_not_configured_and_unknown():
    assert friendly_error(LLMNotConfigured()) == "The demo is not configured correctly."
    assert friendly_error(ValueError("x")) == "Something went wrong while generating the answer."


def test_stream_answer_sends_settings_and_skips_none(fake_client_factory, monkeypatch):
    monkeypatch.setattr(src.llm, "LLM_FALLBACK_MODELS", ["backup/model"])
    client = fake_client_factory(["Hi [S1]"])
    assert "".join(stream_answer(client, [{"role": "user", "content": "q"}])) == "Hi [S1]"
    call = client.chat.completions.calls[0]
    assert call["model"] == LLM_MODEL and call["stream"] is True
    assert call["temperature"] == LLM_TEMPERATURE and call["max_tokens"] == LLM_MAX_TOKENS
    assert call["extra_body"] == {"models": ["backup/model"]}


def test_stream_answer_omits_fallbacks_when_none(fake_client_factory, monkeypatch):
    monkeypatch.setattr(src.llm, "LLM_FALLBACK_MODELS", [])
    client = fake_client_factory(["ok"])
    list(stream_answer(client, []))
    assert "extra_body" not in client.chat.completions.calls[0]


def test_generate_answer_retries_once_on_empty(fake_client_factory):
    client = fake_client_factory(["", "Answer [S1]"])
    assert generate_answer(client, []) == "Answer [S1]"


def test_generate_answer_gives_up_after_second_empty(fake_client_factory):
    client = fake_client_factory(["", "   "])
    assert generate_answer(client, []) == EMPTY_ANSWER_MESSAGE


def test_import_does_not_require_key():
    environment = {key: value for key, value in os.environ.items() if key != "OPENROUTER_API_KEY"}
    result = subprocess.run([sys.executable, "-c", "import src.llm"], env=environment,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_get_client_raises_when_key_missing(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(src.llm, "load_dotenv", lambda: None)
    with pytest.raises(LLMNotConfigured):
        get_client()


def test_get_client_uses_openrouter(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    client = get_client()
    assert "openrouter.ai" in str(client.base_url) and client.api_key == "test-key"


def test_stream_answer_model_override(fake_client_factory):
    client = fake_client_factory(["ok"])
    list(stream_answer(client, [], model="other/model"))
    assert client.chat.completions.calls[0]["model"] == "other/model"


def test_generate_answer_passes_model_override(fake_client_factory):
    client = fake_client_factory(["ok"])
    generate_answer(client, [], model="other/model")
    assert client.chat.completions.calls[0]["model"] == "other/model"
