import pytest

from src.retrieval import build_retrieval_query, merge_hits, retrieve, select_relevant


def test_below_threshold_returns_nothing():
    assert select_relevant([(0, 0.50), (1, 0.45)], min_score=0.55, window=0.10) == []


def test_no_hits_returns_nothing():
    assert select_relevant([], 0.55, 0.10) == []


def test_keeps_only_hits_near_top():
    assert select_relevant([(0, 0.80), (1, 0.74), (2, 0.60)], 0.55, 0.10) == [(0, 0.80), (1, 0.74)]


def test_window_never_goes_below_min_score():
    assert select_relevant([(0, 0.60), (1, 0.52)], 0.55, 0.10) == [(0, 0.60)]


def test_follow_up_combines_with_previous_question():
    assert build_retrieval_query("What about on-site?", "How do I apply for WFH?") == \
        "How do I apply for WFH? What about on-site?"


def test_pronoun_follow_up_combines_even_when_long():
    q = "Does it also apply to contractors who work from the client site every day?"
    assert build_retrieval_query(q, "Who must regularize?") == f"Who must regularize? {q}"


def test_standalone_question_unchanged():
    q = "How many days of annual leave does a new employee get?"
    assert build_retrieval_query(q, "Earlier question") == q


def test_first_question_unchanged():
    assert build_retrieval_query("What about it?", None) == "What about it?"


def test_pronoun_inside_word_is_not_follow_up():
    q = "Which items are excluded from the travel reimbursement limits listed?"
    assert build_retrieval_query(q, "Earlier question") == q


def test_merge_hits_keeps_best_score_per_position():
    merged = merge_hits([[(0, 0.6), (1, 0.5)], [(1, 0.9), (2, 0.4)]], top_k=2)
    assert merged == [(1, 0.9), (0, 0.6)]


LEAVE = ("Leave:\nEmployees get twenty days of annual leave per year. "
         "Sick leave is ten days and needs a doctor's note after two days.\n").encode()
IT = ("Passwords:\nPasswords must be at least twelve characters and changed every ninety days. "
      "Never share your password with anyone.\n").encode()


@pytest.fixture(scope="module")
def kb(model):
    from src.ingest import build_knowledge_base

    return build_knowledge_base([("leave.txt", LEAVE), ("it.txt", IT)], model)


@pytest.mark.slow
def test_retrieve_returns_relevant_chunk_with_score(kb, model):
    results = retrieve("How many days of annual leave do employees get?", None, kb, model)
    assert results and results[0]["document_name"] == "leave"
    assert isinstance(results[0]["similarity_score"], float)


@pytest.mark.slow
def test_retrieve_does_not_mutate_knowledge_base(kb, model):
    retrieve("How long must passwords be?", None, kb, model)
    assert all("similarity_score" not in chunk for chunk in kb.chunks)


@pytest.mark.slow
def test_retrieve_off_topic_returns_nothing(kb, model):
    assert retrieve("What is the capital of France?", None, kb, model) == []


@pytest.mark.slow
def test_retrieve_blank_question_returns_nothing(kb, model):
    assert retrieve("   ", None, kb, model) == []


def test_short_unrelated_question_is_not_a_follow_up():
    question = "What is the capital of France?"
    assert build_retrieval_query(question, "What about sick leave?") == question


def test_leading_and_marks_a_follow_up():
    assert build_retrieval_query("And on weekends?", "What are the core hours?") == \
        "What are the core hours? And on weekends?"


@pytest.mark.slow
def test_short_off_topic_question_after_real_one_returns_nothing(kb, model):
    previous = "How many days of annual leave do employees get?"
    assert retrieve("What is the capital of France?", previous, kb, model) == []
