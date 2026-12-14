import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path, PurePath

import faiss
from sentence_transformers import SentenceTransformer

from src.blocks import UnsupportedFileError
from src.chunking import Chunk, chunk_document
from src.config import ALLOWED_EXTENSIONS, MAX_CHUNKS, MAX_FILE_MB, MAX_FILES
from src.document_loader import extract_blocks
from src.embedding_generator import embed_chunks, enforce_token_limit, load_model
from src.headings import detect_headings
from src.preprocessing import clean_blocks
from src.vector_store import build_index

UploadedFile = tuple[str, bytes]


class IngestError(Exception):
    pass


@dataclass
class KnowledgeBase:
    chunks: list[Chunk]
    index: faiss.Index
    fingerprint: str


def validate_uploads(files: list[UploadedFile]) -> None:
    if not files:
        raise IngestError("Upload at least one document.")
    if len(files) > MAX_FILES:
        raise IngestError(f"Upload at most {MAX_FILES} files at a time.")
    for name, data in files:
        if PurePath(name).suffix.lower() not in ALLOWED_EXTENSIONS:
            raise IngestError(f"{name}: only {', '.join(ALLOWED_EXTENSIONS)} files are supported.")
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            raise IngestError(f"{name} is larger than {MAX_FILE_MB} MB.")


def fingerprint(files: list[UploadedFile]) -> str:
    digests = sorted((name, hashlib.sha256(data).hexdigest()) for name, data in files)
    return hashlib.sha256(repr(digests).encode()).hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "document"


def build_knowledge_base(files: list[UploadedFile], model: SentenceTransformer) -> KnowledgeBase:
    validate_uploads(files)
    chunks: list[Chunk] = []
    for document_name, (file_name, data) in zip(_document_names(files), files):
        document_chunks = _chunk_file(file_name, data, document_name)
        if not document_chunks:
            raise IngestError(f"No readable text found in {file_name}.")
        chunks.extend(document_chunks)
        _reject_oversized(chunks)
    chunks = enforce_token_limit(model, chunks)
    _reject_oversized(chunks)
    _assign_ids(chunks)
    return KnowledgeBase(chunks, build_index(embed_chunks(model, chunks)), fingerprint(files))


def _chunk_file(file_name: str, data: bytes, document_name: str) -> list[Chunk]:
    try:
        blocks = extract_blocks(file_name, data)
    except UnsupportedFileError as error:
        raise IngestError(str(error)) from error
    except Exception as error:
        raise IngestError(f"{file_name} could not be read.") from error
    try:
        return chunk_document(document_name, detect_headings(clean_blocks(blocks)))
    except Exception as error:
        raise IngestError(f"{file_name} could not be processed.") from error


def _reject_oversized(chunks: list[Chunk]) -> None:
    if len(chunks) > MAX_CHUNKS:
        raise IngestError(
            f"These documents are too large for the demo (more than {MAX_CHUNKS} sections). "
            "Please upload fewer or smaller files."
        )


def _document_names(files: list[UploadedFile]) -> list[str]:
    seen: dict[str, int] = {}
    names = []
    for file_name, _ in files:
        stem = PurePath(file_name).stem
        seen[stem] = seen.get(stem, 0) + 1
        names.append(stem if seen[stem] == 1 else f"{stem} ({seen[stem]})")
    return names


def _assign_ids(chunks: list[Chunk]) -> None:
    prefixes: dict[str, str] = {}
    counters: dict[str, int] = {}
    for chunk in chunks:
        name = chunk["document_name"]
        if name not in prefixes:
            prefixes[name] = _unique_prefix(slug(name), set(prefixes.values()))
        counters[name] = counters.get(name, 0) + 1
        chunk["chunk_id"] = f"{prefixes[name]}_{counters[name]:03d}"


def _unique_prefix(base: str, taken: set[str]) -> str:
    candidate, suffix = base, 2
    while candidate in taken:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    return candidate


def _preview(folder: Path) -> None:
    files = [(path.name, path.read_bytes()) for path in sorted(folder.iterdir()) if path.is_file()]
    knowledge_base = build_knowledge_base(files, load_model())
    for chunk in knowledge_base.chunks:
        print(f"{chunk['chunk_id']} | {chunk['section']} | {len(chunk['text'])}")
    print(f"{len(knowledge_base.chunks)} chunks, {knowledge_base.index.ntotal} vectors")


if __name__ == "__main__":
    _preview(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
