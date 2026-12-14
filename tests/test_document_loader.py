import pytest

from src.document_loader import Block, UnsupportedFileError, extract_blocks


def test_docx_heading_style_becomes_heading_block(make_docx):
    data = make_docx([("Heading 2", "Leave Rules"), ("Normal", "Staff get 20 days.")])
    blocks = extract_blocks("leave.docx", data)
    assert blocks == [Block("heading", "Leave Rules", 2), Block("paragraph", "Staff get 20 days.")]


def test_docx_title_style_is_level_0(make_docx):
    blocks = extract_blocks("t.docx", make_docx([("Title", "Leave Policy")]))
    assert blocks == [Block("heading", "Leave Policy", 0)]


def test_docx_table_stays_in_reading_order(make_docx):
    data = make_docx([("Normal", "Before"), ("Normal", "After")],
                     tables=[[["Grade", "Days"], ["Band 3", "20"]]], table_after=0)
    kinds = [b.kind for b in extract_blocks("t.docx", data)]
    assert kinds == ["paragraph", "table", "paragraph"]


def test_docx_table_rows_joined_with_pipes(make_docx):
    data = make_docx([], tables=[[["Grade", "Days"], ["Band 3", "20"]]])
    assert extract_blocks("t.docx", data)[0].text == "Grade | Days\nBand 3 | 20"


def test_docx_all_bold_short_paragraph_is_heading(make_docx_bold):
    blocks = extract_blocks("b.docx", make_docx_bold("Eligibility"))
    assert blocks[0].kind == "heading" and blocks[0].level is None


def test_docx_long_bold_paragraph_stays_paragraph(make_docx_bold):
    text = "This whole sentence is bold but it is far too long to be a heading at all"
    assert extract_blocks("b.docx", make_docx_bold(text))[0].kind == "paragraph"


def test_docx_empty_paragraphs_skipped(make_docx):
    data = make_docx([("Normal", ""), ("Normal", "   "), ("Normal", "Text")])
    assert extract_blocks("e.docx", data) == [Block("paragraph", "Text")]


def test_txt_splits_on_blank_lines():
    blocks = extract_blocks("a.txt", "Eligibility\nBand 3 and above\n\nSecond para".encode())
    assert [b.text for b in blocks] == ["Eligibility\nBand 3 and above", "Second para"]


def test_extract_txt_cp1252():
    blocks = extract_blocks("a.txt", "Caf\xe9 policy".encode("cp1252"))
    assert blocks[0].text == "Café policy"


def test_extract_txt_strips_utf8_bom():
    blocks = extract_blocks("a.TXT", "﻿Hello".encode("utf-8"))
    assert blocks == [Block("paragraph", "Hello")]


def test_unsupported_extension_raises():
    with pytest.raises(UnsupportedFileError):
        extract_blocks("a.pdf", b"%PDF")


def test_docx_with_huge_uncompressed_xml_is_rejected(make_docx, monkeypatch):
    import src.document_loader

    monkeypatch.setattr(src.document_loader, "MAX_DOCX_XML_BYTES", 100)
    with pytest.raises(UnsupportedFileError, match="too large"):
        extract_blocks("big.docx", make_docx([("Normal", "x" * 500)]))
