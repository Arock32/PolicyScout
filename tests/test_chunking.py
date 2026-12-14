from src.blocks import Block
from src.chunking import chunk_document, recursive_split
from src.config import MAX_CHUNK_CHARS


def P(text):
    return Block("paragraph", text)


def H(text, level):
    return Block("heading", text, level)


def test_section_path_uses_parent_heading():
    blocks = [H("B. Conditions", 1), H("Sick leave:", 2), P("x" * 400)]
    assert chunk_document("Leave", blocks)[0]["section"] == "B. Conditions > Sick leave"


def test_small_sibling_sections_merge_with_headings_in_text():
    blocks = [H("A. Types", 1), H("Annual:", 2), P("a" * 100), H("Sick:", 2), P("s" * 100)]
    chunks = chunk_document("Leave", blocks)
    assert len(chunks) == 1
    assert chunks[0]["section"] == "A. Types > Annual, Sick"
    assert "Annual:\n" in chunks[0]["text"] and "Sick:\n" in chunks[0]["text"]


def test_small_parent_merges_with_its_children():
    blocks = [H("A. Preface", 1), P("p" * 100), H("Options:", 2), P("o" * 100)]
    chunks = chunk_document("M", blocks)
    assert len(chunks) == 1
    assert chunks[0]["section"] == "A. Preface > Options"
    assert chunks[0]["text"] == "p" * 100 + "\n\nOptions:\n" + "o" * 100


def test_sections_under_different_top_level_headings_do_not_merge():
    blocks = [H("A. One", 1), H("x:", 2), P("x" * 100), H("B. Two", 1), H("y:", 2), P("y" * 100)]
    assert [c["section"] for c in chunk_document("M", blocks)] == ["A. One > x", "B. Two > y"]


def test_preamble_merges_into_following_small_section():
    chunks = chunk_document("M", [P("Handbook title"), H("A. Preface", 1), P("p" * 100)])
    assert len(chunks) == 1 and chunks[0]["text"].startswith("Handbook title\n\n")


def test_merge_of_small_sections_splits_into_groups_within_max():
    blocks = []
    for n in range(8):
        blocks += [H(f"Rule {n}:", 2), P(str(n) * 250)]
    chunks = chunk_document("M", blocks)
    assert len(chunks) > 1 and all(len(c["text"]) <= MAX_CHUNK_CHARS for c in chunks)


def test_two_large_sections_do_not_merge():
    blocks = [H("One:", 2), P("a" * 400), H("Two:", 2), P("b" * 400)]
    assert len(chunk_document("M", blocks)) == 2


def test_long_section_split_within_max_with_line_overlap():
    lines = "\n".join(f"Rule {i} applies to all staff members" for i in range(80))
    chunks = chunk_document("Leave", [H("Rules:", 2), P(lines)])
    assert len(chunks) > 1 and all(len(c["text"]) <= MAX_CHUNK_CHARS for c in chunks)
    previous_lines = chunks[0]["text"].splitlines()
    overlap = [line for line in chunks[1]["text"].splitlines() if line in previous_lines]
    assert overlap and overlap == previous_lines[-len(overlap):]
    assert sum(len(line) + 1 for line in overlap) - 1 <= 150
    assert {c["section"] for c in chunks} == {"Rules"}


def test_recursive_split_prefers_paragraphs_then_lines():
    text = "a" * 50 + "\n\n" + "b" * 50 + "\n" + "c" * 50
    assert recursive_split(text, 60) == ["a" * 50, "b" * 50, "c" * 50]


def test_recursive_split_falls_back_to_spaces():
    pieces = recursive_split("word " * 100, 60)
    assert all(len(p) <= 60 for p in pieces) and " ".join(pieces).split() == ["word"] * 100


def test_embed_text_has_context_header():
    c = chunk_document("Leave", [H("Sick:", 2), P("y" * 400)])[0]
    assert c["embed_text"] == "Leave > Sick\n" + c["text"]


def test_heading_label_strips_spaced_colon():
    c = chunk_document("M", [H("Expense Submission :", 2), P("y" * 400)])[0]
    assert c["section"] == "Expense Submission"


def test_chunk_document_without_headings():
    chunks = chunk_document("Notes", [P("Plain prose. " * 50)])
    assert chunks and chunks[0]["section"] == "" and chunks[0]["embed_text"].startswith("Notes\n")


def test_heading_without_body_makes_no_chunk():
    blocks = [H("C. Workflow", 1), H("D. Steps", 1), P("z" * 400)]
    assert [c["section"] for c in chunk_document("M", blocks)] == ["D. Steps"]


def test_chunks_have_expected_keys_only():
    c = chunk_document("M", [P("text " * 80)])[0]
    assert set(c) == {"document_name", "section", "text", "embed_text"}


def test_small_leftover_stretches_group_up_to_max():
    blocks = [H("A. Types", 1)]
    for name in ("One", "Two", "Three", "Four"):
        blocks += [H(f"{name}:", 2), P(name[0] * 200)]
    blocks += [H("Five:", 2), P("v" * 120)]
    chunks = chunk_document("M", blocks)
    assert len(chunks) == 1 and len(chunks[0]["text"]) <= MAX_CHUNK_CHARS


def test_children_of_a_later_member_join_the_group():
    blocks = [P("Handbook title"), H("A. Preface", 1), P("p" * 100), H("Options:", 2), P("o" * 100)]
    chunks = chunk_document("M", blocks)
    assert len(chunks) == 1 and "Options:\n" in chunks[0]["text"]


def test_preamble_does_not_break_label_prefix():
    blocks = [P("Handbook title"), H("A. Preface", 1), P("p" * 100), H("Options:", 2), P("o" * 100)]
    assert chunk_document("M", blocks)[0]["section"] == "A. Preface > Options"


def test_large_preamble_not_stretched_into_following_sections():
    blocks = [P("i" * 800), H("Eligibility", 2), P("e" * 120), H("Scope", 2), P("s" * 120),
              H("Terms", 2), P("t" * 120)]
    sections = [c["section"] for c in chunk_document("M", blocks)]
    assert sections == ["", "Eligibility, Scope, Terms"]


def test_recursive_split_handles_huge_text_without_spaces():
    pieces = recursive_split("a" * 200_000, 100)
    assert all(len(piece) <= 100 for piece in pieces) and "".join(pieces) == "a" * 200_000
