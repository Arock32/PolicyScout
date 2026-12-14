from src.blocks import Block
from src.headings import detect_headings


def P(text):
    return Block("paragraph", text)


def H(text, level=None):
    return Block("heading", text, level)


def heading_levels(blocks):
    return [(b.text, b.level) for b in blocks if b.kind == "heading"]


def test_letter_prefix_is_level_1():
    assert detect_headings([P("B. Conditions:"), P("Body text here.")])[0] == H("B. Conditions:", 1)


def test_colon_heading_and_number_prefix_levels():
    out = detect_headings([P("Leave:"), P("Body."), P("2. Sick leave:"), P("Body.")])
    assert [b.level for b in out if b.kind == "heading"] == [2, 3]


def test_dotted_number_prefix_is_heading():
    assert detect_headings([P("1.0 Purpose"), P("Body text here.")])[0] == H("1.0 Purpose", 3)


def test_plain_number_sentence_is_not_heading():
    assert detect_headings([P("3 days notice required"), P("Body.")])[0].kind == "paragraph"


def test_note_label_is_not_heading():
    assert detect_headings([P("Note:"), P("Body.")])[0].kind == "paragraph"


def test_bold_note_label_is_demoted():
    assert detect_headings([H("Note:"), P("Body.")])[0] == P("Note:")


def test_list_of_short_lines_is_not_headings():
    out = detect_headings([P("Options:"), P("Annual"), P("Sick"), P("Casual"), P("Maternity"), P("Leave:"), P("Body.")])
    assert [b.text for b in out if b.kind == "heading"] == ["Options:", "Leave:"]


def test_empty_heading_nests_following_same_rank_heading():
    out = detect_headings([P("To Request"), P("Sick leave:"), P("Steps here.")])
    assert [b.level for b in out if b.kind == "heading"] == [2, 3]


def test_empty_letter_heading_does_not_nest_next_letter_heading():
    out = detect_headings([P("C. Workflow:"), P("D. Steps:"), P("Body.")])
    assert heading_levels(out) == [("C. Workflow:", 1), ("D. Steps:", 1)]


def test_line_followed_by_heading_must_look_like_a_title():
    out = detect_headings([P("Click on the submit button for approval"), P("Approvals:"), P("Body.")])
    assert out[0].kind == "paragraph"


def test_txt_first_line_of_block_becomes_heading():
    out = detect_headings([P("Eligibility\nBand 3 and above\nAll support staff")])
    assert out == [H("Eligibility", 2), P("Band 3 and above\nAll support staff")]


def test_lead_in_line_before_list_is_not_split():
    block = P("Bring These Items:\n- Signed form\n- Manager email")
    assert detect_headings([block]) == [block]


def test_sentence_with_period_is_not_heading():
    assert detect_headings([P("Enter the reason."), P("Body.")])[0].kind == "paragraph"


def test_single_style_level_document_uses_patterns():
    out = detect_headings([H("A. Intro:", 1), P("Body."), H("Leave:", 1), P("Body."), H("2. Sick:", 1), P("Body.")])
    assert [b.level for b in out if b.kind == "heading"] == [1, 2, 3]


def test_multi_level_styles_kept_and_rule_headings_go_below():
    out = detect_headings([H("Leave Policy", 1), P("Body."), H("Using This Policy", 2), P("Body."),
                           H("1.0 Purpose"), P("Body.")])
    levels = dict(heading_levels(out))
    assert levels["Leave Policy"] == 1 and levels["Using This Policy"] == 2
    assert levels["1.0 Purpose"] > 2


def test_title_style_becomes_paragraph():
    assert detect_headings([H("Leave Handbook", 0), P("Body.")])[0] == P("Leave Handbook")


def test_every_heading_has_int_level():
    out = detect_headings([H("Bold Thing"), P("Body."), P("Leave:"), P("Body.")])
    assert all(isinstance(b.level, int) for b in out if b.kind == "heading")


def test_demoted_title_is_not_promoted_again():
    out = detect_headings([H("Handbook", 0), H("User Guide", 0), P("A. Preface:"), P("Body.")])
    assert heading_levels(out) == [("A. Preface:", 1)]


def test_numbered_sentence_item_is_not_heading():
    out = detect_headings([P("1. The tool of choice is listed below"), P("Body.")])
    assert out[0].kind == "paragraph"


def test_numbered_title_without_colon_is_heading():
    assert detect_headings([P("2. Annual Leave Rules"), P("Body.")])[0] == H("2. Annual Leave Rules", 3)
