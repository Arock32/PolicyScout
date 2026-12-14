import re

REFUSAL = re.compile(r"\b(do not|don't|does not|doesn't) (cover|specify|contain|mention)", re.IGNORECASE)
TYPOGRAPHIC = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"',
                             "–": "-", "—": "-"})
SOURCE_SEPARATOR = re.compile(r"\s+[–—\->]\s+")
MIN_WORD_OVERLAP = 0.6
MIN_CONTENT_WORD_LETTERS = 4
STOPWORDS = {"with", "from", "that", "this", "they", "their", "there", "should", "must", "will",
             "have", "been", "into", "only", "than", "then", "when", "where", "which", "within"}


def key_fact_hits(answer: str, key_facts: list[str]) -> list[str]:
    # Expected key facts are paraphrased summaries, so exact substrings rarely match.
    # A fact counts as present when every number in it and most of its content words appear.
    answer_words = set(_words(answer))
    return [fact for fact in key_facts if _fact_present(fact, answer_words)]


def cites_expected_document(cited_sections: list[str], expected_sources: list[str]) -> bool:
    if not expected_sources:
        return True
    expected_documents = {_document_of(source) for source in expected_sources}
    return any(_document_of(section) in expected_documents for section in cited_sections)


def is_refusal(answer: str) -> bool:
    return bool(REFUSAL.search(answer))


def _fact_present(fact: str, answer_words: set[str]) -> bool:
    words = _words(fact)
    numbers = [w for w in words if w.isdigit()]
    content = [w for w in words if len(w) >= MIN_CONTENT_WORD_LETTERS and w not in STOPWORDS]
    if not all(number in answer_words for number in numbers):
        return False
    if not content:
        return bool(numbers)
    return sum(word in answer_words for word in content) / len(content) >= MIN_WORD_OVERLAP


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", _normalize(text))


def _normalize(text: str) -> str:
    return " ".join(text.translate(TYPOGRAPHIC).lower().split())


def _document_of(source: str) -> str:
    return _normalize(SOURCE_SEPARATOR.split(source, maxsplit=1)[0])
