import re
import unicodedata
from dataclasses import replace

from src.blocks import Block

TABLE_OF_CONTENTS_LABELS = {"contents", "table of contents"}
CAPTION = re.compile(r"^(pic|picture|fig|figure|image)\s*\d+\s*[:.\-]", re.IGNORECASE)
POINTS_TO_IMAGE = re.compile(r"\b(as above|shown above|displayed as above)\b", re.IGNORECASE)
MAX_POINTER_WORDS = 15
DOCUMENT_CONTROL_KEYS = {
    "document name", "version", "version number", "release date",
    "author", "reviewed by", "approved by",
}
MIN_DOCUMENT_CONTROL_ROWS = 2


def clean_blocks(blocks: list[Block]) -> list[Block]:
    cleaned = []
    for block in blocks:
        text = normalize_text(block.text)
        if text and not _is_noise(block.kind, text):
            cleaned.append(replace(block, text=text))
    return cleaned


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line != ".")
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _is_noise(kind: str, text: str) -> bool:
    if kind == "table":
        return _is_document_control_table(text)
    return (
        text.lower() in TABLE_OF_CONTENTS_LABELS
        or bool(CAPTION.match(text))
        or _points_to_image(text)
    )


def _points_to_image(text: str) -> bool:
    # Screenshots are not extracted, so a short line that only refers to one carries no information.
    return bool(POINTS_TO_IMAGE.search(text)) and len(text.split()) <= MAX_POINTER_WORDS


def _is_document_control_table(text: str) -> bool:
    first_cells = [row.split("|")[0].strip().lower() for row in text.splitlines()]
    return sum(cell in DOCUMENT_CONTROL_KEYS for cell in first_cells) >= MIN_DOCUMENT_CONTROL_ROWS
