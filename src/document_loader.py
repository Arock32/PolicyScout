import re
import zipfile
from io import BytesIO
from pathlib import PurePath

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.blocks import MAX_BOLD_HEADING_WORDS, Block, UnsupportedFileError
from src.config import MAX_DOCX_XML_MB
from src.pdf_loader import pdf_blocks

__all__ = ["Block", "UnsupportedFileError", "extract_blocks"]

MAX_DOCX_XML_BYTES = MAX_DOCX_XML_MB * 1024 * 1024


def extract_blocks(file_name: str, data: bytes) -> list[Block]:
    extension = PurePath(file_name).suffix.lower()
    if extension == ".docx":
        _reject_oversized_docx(file_name, data)
        return _docx_blocks(data)
    if extension == ".txt":
        return _txt_blocks(data)
    if extension == ".pdf":
        return pdf_blocks(file_name, data)
    raise UnsupportedFileError(f"Unsupported file type: {file_name}")


def _reject_oversized_docx(file_name: str, data: bytes) -> None:
    with zipfile.ZipFile(BytesIO(data)) as archive:
        unpacked = sum(member.file_size for member in archive.infolist())
    if unpacked > MAX_DOCX_XML_BYTES:
        raise UnsupportedFileError(f"{file_name} is too large once unpacked.")


def _docx_blocks(data: bytes) -> list[Block]:
    document = Document(BytesIO(data))
    blocks = []
    # Walking the body element keeps tables in their reading position;
    # document.paragraphs and document.tables would separate them.
    for element in document.element.body.iterchildren():
        tag = element.tag.rsplit("}", 1)[-1]
        if tag == "p":
            block = _paragraph_block(Paragraph(element, document))
        elif tag == "tbl":
            block = _table_block(Table(element, document))
        else:
            block = None
        if block is not None:
            blocks.append(block)
    return blocks


def _paragraph_block(paragraph: Paragraph) -> Block | None:
    text = paragraph.text.strip()
    if not text:
        return None
    level = _heading_style_level(paragraph.style.name if paragraph.style else "")
    if level is not None:
        return Block("heading", text, level)
    if _is_bold_heading(paragraph, text):
        return Block("heading", text)
    return Block("paragraph", text)


def _heading_style_level(style_name: str) -> int | None:
    if style_name == "Title":
        return 0
    match = re.fullmatch(r"Heading (\d+)", style_name)
    return int(match.group(1)) if match else None


def _is_bold_heading(paragraph: Paragraph, text: str) -> bool:
    runs = [run for run in paragraph.runs if run.text.strip()]
    return (
        bool(runs)
        and all(run.bold for run in runs)
        and len(text.split()) <= MAX_BOLD_HEADING_WORDS
    )


def _table_block(table: Table) -> Block | None:
    rows = [
        " | ".join(cell.text.strip().replace("\n", " ") for cell in row.cells)
        for row in table.rows
    ]
    text = "\n".join(row for row in rows if row.replace("|", "").strip())
    return Block("table", text) if text else None


def _txt_blocks(data: bytes) -> list[Block]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252")
    return [
        Block("paragraph", part.strip())
        for part in re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
        if part.strip()
    ]
