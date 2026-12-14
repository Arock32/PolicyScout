import re
from collections import Counter
from dataclasses import dataclass
from io import BytesIO

import pdfplumber

from src.blocks import MAX_BOLD_HEADING_WORDS, Block, UnsupportedFileError
from src.config import MAX_PDF_PAGES

HEADING_SIZE_RATIO = 1.15
PARAGRAPH_GAP_RATIO = 0.8
# Large text is often set with loose leading, so its lines may sit a full line height apart.
LARGE_LINE_GAP_RATIO = 1.0
MARGIN_BAND = 0.10
MAX_HEADING_LINES = 2
MAX_LARGE_HEADING_WORDS = 15
SYMBOL_FONT_MARKERS = ("wingding", "symbol", "dingbat")
LIST_MARKER = re.compile(r"^([•\-*]|\d+[.)])\s")
PAGE_NUMBER = re.compile(r"^(page\s+)?\d+(\s+of\s+\d+)?$", re.IGNORECASE)
REGULAR_WEIGHT = 4
# Longer names come first so "extrabold" is not read as "bold", nor "ultralight" as "light".
FONT_WEIGHTS = (
    ("hairline", 1), ("thin", 1),
    ("extralight", 2), ("ultralight", 2),
    ("semibold", 6), ("demibold", 6),
    ("extrabold", 8), ("ultrabold", 8), ("heavy", 8),
    ("light", 3), ("book", 4), ("regular", 4), ("roman", 4),
    ("medium", 5), ("bold", 7), ("black", 9),
)


@dataclass
class _Line:
    text: str
    top: float
    bottom: float
    size: float
    weight: int
    page: int
    in_margin: bool


@dataclass
class _TableItem:
    text: str
    top: float
    page: int


def pdf_blocks(file_name: str, data: bytes) -> list[Block]:
    try:
        lines, tables = _read_pdf(file_name, data)
    except UnsupportedFileError:
        raise
    except Exception as error:
        raise UnsupportedFileError(f"{file_name} could not be read as a PDF.") from error
    if not lines and not tables:
        raise UnsupportedFileError(
            f"{file_name} has no selectable text (it may be a scanned PDF)."
        )
    lines = _drop_repeated_margin_lines(lines)
    return _assemble_blocks(lines, tables)


def font_weight(font_name: str) -> int:
    style = font_name.split("+")[-1].lower()
    for keyword, weight in FONT_WEIGHTS:
        if keyword in style:
            return weight
    return REGULAR_WEIGHT


def _read_pdf(file_name: str, data: bytes) -> tuple[list[_Line], list[_TableItem]]:
    lines, tables = [], []
    with pdfplumber.open(BytesIO(data)) as pdf:
        if len(pdf.pages) > MAX_PDF_PAGES:
            raise UnsupportedFileError(f"{file_name} has more than {MAX_PDF_PAGES} pages.")
        for page_number, page in enumerate(pdf.pages):
            found = page.find_tables()
            boxes = [table.bbox for table in found]
            tables.extend(
                _TableItem(_table_text(table.extract()), table.bbox[1], page_number)
                for table in found
            )
            outside_tables = page.filter(lambda obj: not _inside_any(obj, boxes))
            for raw in outside_tables.extract_text_lines(return_chars=True):
                line = _to_line(raw, page_number, page.height)
                if line is not None:
                    lines.append(line)
            page.close()
    return lines, [table for table in tables if table.text]


def _inside_any(obj: dict, boxes: list[tuple]) -> bool:
    if "x0" not in obj or "top" not in obj:
        return False
    x = (obj["x0"] + obj["x1"]) / 2
    y = (obj["top"] + obj["bottom"]) / 2
    return any(x0 <= x <= x1 and top <= y <= bottom for x0, top, x1, bottom in boxes)


def _table_text(rows: list[list[str | None]]) -> str:
    rendered = [
        " | ".join((cell or "").replace("\n", " ").strip() for cell in row)
        for row in rows
    ]
    return "\n".join(row for row in rendered if row.replace("|", "").strip())


def _to_line(raw: dict, page_number: int, page_height: float) -> _Line | None:
    chars = [char for char in raw["chars"] if char["text"].strip()]
    if not raw["text"].strip() or not chars:
        return None
    text_chars = [char for char in chars if not _is_symbol_font(char["fontname"])]
    if not text_chars:
        return None
    in_margin = (
        raw["top"] < page_height * MARGIN_BAND
        or raw["bottom"] > page_height * (1 - MARGIN_BAND)
    )
    return _Line(
        text=_line_text(raw["text"], chars),
        top=raw["top"],
        bottom=raw["bottom"],
        size=round(sum(char["size"] for char in text_chars) / len(text_chars), 1),
        weight=min(font_weight(char["fontname"]) for char in text_chars),
        page=page_number,
        in_margin=in_margin,
    )


def _is_symbol_font(font_name: str) -> bool:
    return any(marker in font_name.lower() for marker in SYMBOL_FONT_MARKERS)


def _line_text(text: str, chars: list[dict]) -> str:
    text = text.strip()
    # Symbol-font bullets (Wingdings and similar) decode to arbitrary characters.
    if _is_symbol_font(chars[0]["fontname"]):
        return "- " + text[1:].strip()
    return text


def _drop_repeated_margin_lines(lines: list[_Line]) -> list[_Line]:
    page_count = len({line.page for line in lines})
    if page_count < 2:
        return lines
    pages_by_text: dict[str, set[int]] = {}
    for line in lines:
        if line.in_margin:
            pages_by_text.setdefault(_without_digits(line.text), set()).add(line.page)
    repeated = {text for text, pages in pages_by_text.items() if len(pages) * 2 >= page_count}
    return [
        line for line in lines
        if not (line.in_margin and (
            PAGE_NUMBER.match(line.text) or _without_digits(line.text) in repeated
        ))
    ]


def _without_digits(text: str) -> str:
    return re.sub(r"\d+", "", text).strip().lower()


def _assemble_blocks(lines: list[_Line], tables: list[_TableItem]) -> list[Block]:
    body_size, body_weight = _body_style(lines)
    items = sorted([*lines, *tables], key=lambda item: (item.page, item.top))
    units = _group_large_lines(items, body_size)
    heading_styles = sorted(
        {_style(unit[0]) for unit in units if _is_large_heading(unit, body_size)}, reverse=True
    )
    levels = {style: level for level, style in enumerate(heading_styles, start=1)}

    blocks: list[Block] = []
    paragraph: list[_Line] = []

    def flush() -> None:
        if paragraph:
            blocks.append(Block("paragraph", _join_lines(paragraph)))
            paragraph.clear()

    for unit in units:
        if isinstance(unit, _TableItem):
            flush()
            blocks.append(Block("table", unit.text))
        elif _is_large_heading(unit, body_size):
            flush()
            blocks.append(Block("heading", " ".join(line.text for line in unit), levels[_style(unit[0])]))
        elif len(unit) == 1 and _is_emphasized_heading(unit[0], body_size, body_weight):
            flush()
            blocks.append(Block("heading", unit[0].text))
        elif _is_large(unit[0], body_size):
            flush()
            blocks.append(Block("paragraph", _join_lines(unit)))
        else:
            line = unit[0]
            if paragraph and _starts_new_paragraph(paragraph[-1], line, body_size):
                flush()
            paragraph.append(line)
    flush()
    return blocks


def _body_style(lines: list[_Line]) -> tuple[float, int]:
    sizes, weights = Counter(), Counter()
    for line in lines:
        sizes[line.size] += len(line.text)
    body_size = sizes.most_common(1)[0][0] if sizes else 0.0
    for line in lines:
        if line.size == body_size:
            weights[line.weight] += len(line.text)
    body_weight = weights.most_common(1)[0][0] if weights else REGULAR_WEIGHT
    return body_size, body_weight


def _style(line: _Line) -> tuple[float, int]:
    return line.size, line.weight


def _is_large(line: _Line, body_size: float) -> bool:
    return line.size >= body_size * HEADING_SIZE_RATIO


def _group_large_lines(items: list, body_size: float) -> list:
    units: list = []
    for item in items:
        previous = units[-1] if units else None
        if (
            isinstance(item, _Line)
            and isinstance(previous, list)
            and _is_large(item, body_size)
            and previous[-1].size == item.size
            and previous[-1].weight == item.weight
            and previous[-1].page == item.page
            and item.top - previous[-1].bottom <= item.size * LARGE_LINE_GAP_RATIO
        ):
            previous.append(item)
        else:
            units.append([item] if isinstance(item, _Line) else item)
    return units


def _is_large_heading(unit, body_size: float) -> bool:
    # A run of large-font lines is a heading only when it is short; long runs are
    # intro or callout text that happens to be set large.
    return (
        isinstance(unit, list)
        and _is_large(unit[0], body_size)
        and len(unit) <= MAX_HEADING_LINES
        and sum(len(line.text.split()) for line in unit) <= MAX_LARGE_HEADING_WORDS
    )


def _is_emphasized_heading(line: _Line, body_size: float, body_weight: int) -> bool:
    return (
        not _is_large(line, body_size)
        and line.weight > body_weight
        and len(line.text.split()) <= MAX_BOLD_HEADING_WORDS
    )


def _starts_new_paragraph(previous: _Line, line: _Line, reference_size: float) -> bool:
    return (
        line.page != previous.page
        or line.top - previous.bottom > reference_size * PARAGRAPH_GAP_RATIO
    )


def _join_lines(lines: list[_Line]) -> str:
    text = lines[0].text
    for line in lines[1:]:
        separator = "\n" if LIST_MARKER.match(line.text) else " "
        text += separator + line.text
    return text
