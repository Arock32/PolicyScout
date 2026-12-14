from src.blocks import Block
from src.preprocessing import clean_blocks


def P(text):
    return Block("paragraph", text)


def test_drops_table_of_contents_lines():
    assert clean_blocks([P("Table of Contents"), P("Real text here.")]) == [P("Real text here.")]


def test_drops_table_of_contents_heading():
    assert clean_blocks([Block("heading", "Contents"), P("Body.")]) == [P("Body.")]


def test_drops_image_captions_and_as_above_lines():
    out = clean_blocks([P("Pic1: Daily entry page"), P("Figure 2 - Menu"),
                        P("The screen is shown above for one month."), P("Keep me.")])
    assert out == [P("Keep me.")]


def test_keeps_long_paragraph_mentioning_as_above():
    text = ("Apply the same approval steps as above when the request is for more than five "
            "working days or crosses a payroll cut-off date.")
    assert clean_blocks([P(text)]) == [P(text)]


def test_drops_document_control_table():
    t = Block("table", "Document Name | Leave Manual\nVersion Number | V1.0\nAuthor | Jane Doe")
    assert clean_blocks([t, P("Body.")]) == [P("Body.")]


def test_keeps_normal_table():
    t = Block("table", "Grade | Days\nBand 3 | 20")
    assert clean_blocks([t]) == [t]


def test_normalizes_unicode_and_whitespace_and_drops_lone_dots():
    out = clean_blocks([P("A  \t b\n.\n\n\n\nc")])
    assert out == [P("A b\n\nc")]


def test_heading_kind_and_level_preserved():
    assert clean_blocks([Block("heading", "  Sick   Leave: ", 2)]) == [Block("heading", "Sick Leave:", 2)]


def test_unicode_composed_to_nfc():
    assert clean_blocks([P("Café")]) == [P("Café")]
