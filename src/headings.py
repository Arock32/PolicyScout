import re
from dataclasses import replace

from src.blocks import Block

MAX_HEADING_WORDS = 10
NON_HEADING_LABELS = {"note", "notes", "example", "important", "tip"}
LETTER_PREFIX = re.compile(r"^[A-Z]\.\s+\S")
NUMBER_PREFIX = re.compile(r"^(\d+[.)]|\d+(\.\d+)+)\s+\S")
LIST_MARKER = re.compile(r"^([•\-*]|\d+[.)])\s")
MIN_LIST_RUN = 3
TITLE_WORD_MIN_LETTERS = 4
TITLE_CAPITALIZED_SHARE = 0.6

LETTER_RANK, PLAIN_RANK, NUMBER_RANK = 1, 2, 3


def detect_headings(blocks: list[Block]) -> list[Block]:
    blocks = _split_leading_title_lines(blocks)
    is_title = [b.kind == "heading" and b.level == 0 for b in blocks]
    blocks = [_demote_non_headings(block) for block in blocks]
    explicit_levels = {b.level for b in blocks if b.kind == "heading" and b.level is not None}
    # Word authors often style every heading as "Heading 1"; one level carries no hierarchy,
    # so the text patterns decide instead. Two or more levels (e.g. PDF font sizes) are kept.
    trust_explicit = len(explicit_levels) >= 2
    offset = max(explicit_levels) if trust_explicit else 0

    promoted = _promote_candidates(blocks, locked=is_title)
    leveled = [
        _with_level(block, offset, trust_explicit) if block.kind == "heading" else block
        for block in promoted
    ]
    return _nest_after_empty_headings(leveled, trust_explicit, explicit_by_index=promoted)


def has_letter_prefix(text: str) -> bool:
    return bool(LETTER_PREFIX.match(text))


def has_number_prefix(text: str) -> bool:
    return bool(NUMBER_PREFIX.match(text))


def rank(text: str) -> int:
    if has_letter_prefix(text):
        return LETTER_RANK
    if has_number_prefix(text):
        return NUMBER_RANK
    return PLAIN_RANK


def is_short_line(text: str) -> bool:
    return (
        "\n" not in text
        and len(text.split()) <= MAX_HEADING_WORDS
        and not text.endswith((".", ",", ";"))
        and not _is_non_heading_label(text)
    )


def looks_like_title(text: str) -> bool:
    if not (text[:1].isupper() or text[:1].isdigit()):
        return False
    long_words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", text) if len(w) >= TITLE_WORD_MIN_LETTERS]
    if not long_words:
        return True
    capitalized = sum(word[0].isupper() for word in long_words)
    return capitalized / len(long_words) >= TITLE_CAPITALIZED_SHARE


def is_heading_candidate(text: str) -> bool:
    return is_short_line(text) and (
        has_letter_prefix(text)
        or (has_number_prefix(text) and looks_like_title(text))
        or text.endswith(":")
        or (text.isupper() and len(text.split()) >= 2)
    )


def list_run_length(blocks: list[Block], start: int) -> int:
    end = start
    while end < len(blocks) and _is_plain_list_line(blocks[end]):
        end += 1
    length = end - start
    return length if length >= MIN_LIST_RUN else 0


def _is_non_heading_label(text: str) -> bool:
    return text.lower().rstrip(":").strip() in NON_HEADING_LABELS


def _demote_non_headings(block: Block) -> Block:
    if block.kind != "heading":
        return block
    if block.level == 0 or _is_non_heading_label(block.text):
        return Block("paragraph", block.text)
    return block


def _split_leading_title_lines(blocks: list[Block]) -> list[Block]:
    result = []
    for block in blocks:
        first, _, rest = block.text.partition("\n")
        if (
            block.kind == "paragraph"
            and rest.strip()
            and is_short_line(first)
            and looks_like_title(first)
            and not LIST_MARKER.match(rest.lstrip())
        ):
            result += [Block("heading", first), Block("paragraph", rest.strip())]
        else:
            result.append(block)
    return result


def _is_plain_list_line(block: Block) -> bool:
    text = block.text
    return (
        block.kind == "paragraph"
        and is_short_line(text)
        and not text.endswith(":")
        and not has_letter_prefix(text)
        and not has_number_prefix(text)
    )


def _promote_candidates(blocks: list[Block], locked: list[bool]) -> list[Block]:
    excluded = list(locked)
    index = 0
    while index < len(blocks):
        # Three or more short plain lines in a row are an enumeration, not a series of headings.
        run = list_run_length(blocks, index)
        for position in range(index, index + run):
            excluded[position] = True
        index += max(run, 1)

    first_pass = [
        block.kind == "heading" or (
            block.kind == "paragraph" and not excluded[i] and is_heading_candidate(block.text)
        )
        for i, block in enumerate(blocks)
    ]
    promoted = []
    for i, block in enumerate(blocks):
        followed_by_heading = i + 1 < len(blocks) and first_pass[i + 1]
        becomes_heading = block.kind == "paragraph" and not excluded[i] and (
            first_pass[i]
            or (followed_by_heading and is_short_line(block.text) and looks_like_title(block.text))
        )
        promoted.append(Block("heading", block.text) if becomes_heading else block)
    return promoted


def _with_level(block: Block, offset: int, trust_explicit: bool) -> Block:
    if trust_explicit and block.level is not None:
        return block
    return replace(block, level=offset + rank(block.text))


def _nest_after_empty_headings(
    blocks: list[Block], trust_explicit: bool, explicit_by_index: list[Block]
) -> list[Block]:
    result = []
    for i, block in enumerate(blocks):
        previous = result[-1] if result else None
        keeps_explicit_level = trust_explicit and explicit_by_index[i].level is not None
        if (
            block.kind == "heading"
            and previous is not None
            and previous.kind == "heading"
            and previous.level == block.level
            and rank(block.text) != LETTER_RANK
            and not keeps_explicit_level
        ):
            block = replace(block, level=previous.level + 1)
        result.append(block)
    return result
