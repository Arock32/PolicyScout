import pytest

from src.ingest import IngestError, build_knowledge_base, fingerprint, slug, validate_uploads

LEAVE_DOC = ("Leave:\nAnnual leave is twenty days per year for all staff.\n" * 20).encode()


@pytest.mark.parametrize("files", [
    [("a.txt", b"x")] * 6,
    [("a.txt", b"x" * (2 * 1024 * 1024 + 1))],
    [("a.exe", b"x")],
    [],
])
def test_validate_rejects_too_many_too_big_wrong_type_or_none(files):
    with pytest.raises(IngestError):
        validate_uploads(files)


def test_validate_accepts_allowed_types_case_insensitive():
    validate_uploads([("a.TXT", b"x"), ("b.docx", b"x"), ("c.Pdf", b"x")])


def test_fingerprint_stable_and_order_independent():
    a, b = ("a.txt", b"1"), ("b.txt", b"2")
    assert fingerprint([a, b]) == fingerprint([b, a]) != fingerprint([a])


def test_fingerprint_changes_with_content():
    assert fingerprint([("a.txt", b"1")]) != fingerprint([("a.txt", b"2")])


def test_slug():
    assert slug("Leave Policy (2)") == "leave_policy_2"


@pytest.mark.slow
def test_build_kb_duplicate_names_unique_ids(model):
    kb = build_knowledge_base([("p.txt", LEAVE_DOC), ("p.txt", LEAVE_DOC)], model)
    ids = [c["chunk_id"] for c in kb.chunks]
    assert len(ids) == len(set(ids)) == kb.index.ntotal
    assert {c["document_name"] for c in kb.chunks} == {"p", "p (2)"}


@pytest.mark.slow
def test_build_kb_colliding_slugs_unique_ids(model):
    kb = build_knowledge_base([("a b.txt", LEAVE_DOC), ("a-b.txt", LEAVE_DOC)], model)
    ids = [c["chunk_id"] for c in kb.chunks]
    assert len(ids) == len(set(ids))


@pytest.mark.slow
def test_build_kb_ids_and_fingerprint(model):
    files = [("Leave Policy.txt", LEAVE_DOC)]
    kb = build_knowledge_base(files, model)
    assert kb.chunks[0]["chunk_id"] == "leave_policy_001"
    assert kb.fingerprint == fingerprint(files)


@pytest.mark.slow
def test_build_kb_rejects_empty_document(model, make_docx):
    with pytest.raises(IngestError, match="No readable text found in empty.docx"):
        build_knowledge_base([("empty.docx", make_docx([]))], model)


@pytest.mark.slow
def test_build_kb_reports_unreadable_pdf_as_ingest_error(model):
    with pytest.raises(IngestError, match="bad.pdf"):
        build_knowledge_base([("bad.pdf", b"%PDF-1.4 broken")], model)


def test_build_kb_wraps_unexpected_processing_errors(monkeypatch):
    import src.ingest

    def broken(*_args):
        raise RuntimeError("boom")

    monkeypatch.setattr(src.ingest, "chunk_document", broken)
    with pytest.raises(IngestError, match="p.txt could not be processed"):
        build_knowledge_base([("p.txt", LEAVE_DOC)], model=None)


def test_build_kb_rejects_too_much_content_before_embedding(monkeypatch):
    import src.ingest

    monkeypatch.setattr(src.ingest, "MAX_CHUNKS", 1)
    with pytest.raises(IngestError, match="too large"):
        build_knowledge_base([("a.txt", LEAVE_DOC), ("b.txt", LEAVE_DOC)], model=None)
