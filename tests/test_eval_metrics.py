from evaluation.metrics import cites_expected_document, is_refusal, key_fact_hits


def test_key_fact_hits_case_and_space_insensitive():
    answer = "Submit within  30 DAYS of the trip [S1]."
    assert key_fact_hits(answer, ["within 30 days", "manager approval"]) == ["within 30 days"]


def test_key_fact_hits_ignores_curly_quotes_and_dashes():
    assert key_fact_hits("Select ‘Submit’ – then wait", ["select 'submit' - then"]) == \
        ["select 'submit' - then"]


def test_cites_expected_document_matches_on_document_name():
    expected = ["Travel Handbook – Expense Claims"]
    assert cites_expected_document(["Travel Handbook > Expense Claims"], expected)
    assert not cites_expected_document(["Leave Handbook > A. Overview"], expected)


def test_cites_expected_document_true_when_nothing_expected():
    assert cites_expected_document([], [])


def test_is_refusal():
    assert is_refusal("The uploaded documents do not cover this.")
    assert is_refusal("The uploaded documents don't cover this.")
    assert not is_refusal("Regularize within 30 days [S1].")


def test_cites_expected_document_handles_em_dash():
    assert cites_expected_document(["Travel Handbook > Expense Claims"],
                                   ["Travel Handbook — Expense Claims"])


def test_key_fact_found_by_word_overlap_with_numbers():
    answer = ("Remote campus learners: total study hours logged across every course combined "
              "must stay under 6 hours daily [S2]")
    fact = "Remote campus: maximum 6 Study Hours across every course combined"
    assert key_fact_hits(answer, [fact]) == [fact]


def test_key_fact_missing_number_is_not_found():
    answer = "Remote campus learners: study hours across every course combined are limited [S2]"
    assert key_fact_hits(answer, ["Remote campus: maximum 6 Study Hours across every course combined"]) == []


def test_key_fact_with_few_matching_words_is_not_found():
    assert key_fact_hits("Submit the claim on the dashboard [S1]",
                         ["Elective credits are reviewed yearly"]) == []
