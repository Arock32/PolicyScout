import pytest

from src.document_loader import Block, UnsupportedFileError, extract_blocks
from src.pdf_loader import font_weight


def text(y, value, size=11, bold=False):
    return ("text", y, value, size, bold)


def test_larger_font_line_is_heading(make_pdf):
    data = make_pdf([[text(100, "Leave Policy", 18), text(130, "Staff get twenty days of leave.")]])
    assert extract_blocks("p.pdf", data) == [
        Block("heading", "Leave Policy", 1),
        Block("paragraph", "Staff get twenty days of leave."),
    ]


def test_two_heading_sizes_give_levels(make_pdf):
    data = make_pdf([[text(100, "Leave Policy", 18), text(130, "Sick Leave", 14),
                      text(160, "Ten days per year for every employee."),
                      text(175, "Unused days do not carry over to next year.")]])
    headings = [(b.text, b.level) for b in extract_blocks("p.pdf", data) if b.kind == "heading"]
    assert headings == [("Leave Policy", 1), ("Sick Leave", 2)]


def test_bold_body_size_short_line_is_heading_without_level(make_pdf):
    data = make_pdf([[text(100, "Eligibility", bold=True),
                      text(115, "All permanent staff members are eligible."),
                      text(130, "Contractors are not covered by this policy.")]])
    assert extract_blocks("p.pdf", data)[0] == Block("heading", "Eligibility", None)


def test_wrapped_lines_join_into_one_paragraph(make_pdf):
    data = make_pdf([[text(100, "Requests must be submitted to the manager"),
                      text(114, "at least five days before the leave starts.")]])
    assert extract_blocks("p.pdf", data) == [Block(
        "paragraph", "Requests must be submitted to the manager at least five days before the leave starts.")]


def test_vertical_gap_starts_new_paragraph(make_pdf):
    data = make_pdf([[text(100, "First paragraph text is here."),
                      text(140, "Second paragraph text is here.")]])
    assert [b.text for b in extract_blocks("p.pdf", data)] == [
        "First paragraph text is here.", "Second paragraph text is here."]


def test_bullet_lines_joined_with_newlines(make_pdf):
    data = make_pdf([[text(100, "Bring the following documents:"),
                      text(114, "- Signed request form"),
                      text(128, "1. Manager approval email")]])
    assert extract_blocks("p.pdf", data)[0].text == (
        "Bring the following documents:\n- Signed request form\n1. Manager approval email")


def test_repeated_footer_and_page_numbers_dropped(make_pdf):
    pages = [[text(100, f"Body text on page {n} explains a rule."),
              text(760, "Acme Corp Internal"), text(775, str(n))] for n in (1, 2, 3)]
    texts = [b.text for b in extract_blocks("p.pdf", make_pdf(pages))]
    assert texts == [f"Body text on page {n} explains a rule." for n in (1, 2, 3)]


def test_table_extracted_in_position_with_pipes(make_pdf):
    data = make_pdf([[text(100, "Leave entitlement by band."),
                      ("table", 130, [["Band", "Days"], ["Band 3", "20"]]),
                      text(250, "Ask HR for exceptions.")]])
    blocks = extract_blocks("p.pdf", data)
    assert [b.kind for b in blocks] == ["paragraph", "table", "paragraph"]
    assert blocks[1].text == "Band | Days\nBand 3 | 20"


def test_pdf_without_text_is_rejected_as_scanned(make_pdf):
    with pytest.raises(UnsupportedFileError, match="scanned"):
        extract_blocks("scan.pdf", make_pdf([[]]))


def test_corrupt_pdf_raises_unsupported():
    with pytest.raises(UnsupportedFileError):
        extract_blocks("bad.pdf", b"%PDF-1.4 not really a pdf")


def test_large_font_multi_line_text_is_paragraph_not_headings(make_pdf):
    intro = ["This handbook explains the leave rules that apply",
             "to every employee in the company and how to request",
             "time off through the internal portal before the date"]
    body = [text(200 + 15 * i, "Normal body text line that is fairly long for weight.") for i in range(4)]
    data = make_pdf([[text(100 + 20 * i, line, 14) for i, line in enumerate(intro)] + body])
    blocks = extract_blocks("p.pdf", data)
    assert blocks[0] == Block("paragraph", " ".join(intro))
    assert all(b.kind == "paragraph" for b in blocks)


def test_two_line_large_heading_joined(make_pdf):
    data = make_pdf([[text(100, "Annual Leave Policy", 18), text(122, "for Permanent Staff", 18),
                      text(160, "Body text describing the annual leave rules for staff.")]])
    assert extract_blocks("p.pdf", data)[0] == Block("heading", "Annual Leave Policy for Permanent Staff", 1)


def test_symbol_font_bullets_become_dashes(make_pdf):
    data = make_pdf([[text(100, "Data types covered:"), ("bullet", 114, "Payroll"), ("bullet", 128, "Medical")]])
    assert extract_blocks("p.pdf", data)[0].text == "Data types covered:\n- Payroll\n- Medical"


@pytest.mark.parametrize("heavier, lighter", [
    ("ABCDEF+Flama-Book", "ABCDEF+Flama-Light"),
    ("Helvetica-Bold", "Helvetica"),
    ("Arial-BoldMT", "ArialMT"),
    ("Roboto-Medium", "Roboto-Regular"),
    ("Lato-Black", "Lato-Semibold"),
])
def test_font_weight_orders_common_weight_names(heavier, lighter):
    assert font_weight(heavier) > font_weight(lighter)


def test_font_weight_italic_same_as_upright():
    assert font_weight("Flama-LightItalic") == font_weight("Flama-Light")


def test_widely_spaced_large_list_is_one_paragraph(make_pdf):
    lines = ["The guide covers:", "1. Annual leave rules", "2. Sick leave rules", "3. Unpaid leave rules"]
    body = [text(300 + 15 * i, "Normal body text line that is fairly long for weight.") for i in range(4)]
    data = make_pdf([[text(100 + 26 * i, line, 14) for i, line in enumerate(lines)] + body])
    blocks = extract_blocks("p.pdf", data)
    assert blocks[0] == Block("paragraph", "The guide covers:\n1. Annual leave rules\n2. Sick leave rules\n3. Unpaid leave rules")


def test_same_size_headings_split_by_weight_heavier_is_parent(make_pdf):
    data = make_pdf([[text(100, "Leave Policy", 14, bold=True), text(118, "Using this policy", 14),
                      text(150, "Body text describing how to use the leave policy here.")]])
    headings = [(b.text, b.level) for b in extract_blocks("p.pdf", data) if b.kind == "heading"]
    assert headings == [("Leave Policy", 1), ("Using this policy", 2)]


def test_pdf_with_too_many_pages_is_rejected(make_pdf, monkeypatch):
    import src.pdf_loader

    monkeypatch.setattr(src.pdf_loader, "MAX_PDF_PAGES", 2)
    pages = [[text(100, f"Page {n} body text.")] for n in range(3)]
    with pytest.raises(UnsupportedFileError, match="more than 2 pages"):
        extract_blocks("long.pdf", make_pdf(pages))


def test_pdf_at_page_limit_is_accepted(make_pdf, monkeypatch):
    import src.pdf_loader

    monkeypatch.setattr(src.pdf_loader, "MAX_PDF_PAGES", 2)
    pages = [[text(100, f"Page {n} body text.")] for n in range(2)]
    assert len(extract_blocks("ok.pdf", make_pdf(pages))) == 2
