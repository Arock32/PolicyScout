import re
from dataclasses import dataclass, field

from src.blocks import Block
from src.config import MAX_CHUNK_CHARS, MIN_CHUNK_CHARS, OVERLAP_CHARS, TARGET_CHUNK_CHARS

PATH_SEPARATOR = " > "
SPLIT_PATTERNS = (r"\n\s*\n", r"\n", r"(?<=[.!?])\s+", r" ")
SPLIT_JOINERS = ("\n\n", "\n", " ", " ")

Chunk = dict


@dataclass
class Section:
    path: list[str]
    body: str


@dataclass
class _Group:
    members: list[Section] = field(default_factory=list)

    def prefix(self) -> list[str]:
        titled = [member.path for member in self.members if member.path]
        return _common_prefix(titled) if titled else []

    def text(self) -> str:
        prefix = self.prefix()
        return "\n\n".join(_member_text(member, prefix) for member in self.members)

    def label(self) -> str:
        prefix = self.prefix()
        relative = [
            PATH_SEPARATOR.join(member.path[len(prefix):])
            for member in self.members
            if len(member.path) > len(prefix)
        ]
        return PATH_SEPARATOR.join(part for part in [PATH_SEPARATOR.join(prefix), ", ".join(relative)] if part)


def chunk_document(document_name: str, blocks: list[Block]) -> list[Chunk]:
    sections = [piece for section in build_sections(blocks) for piece in split_section(section)]
    return [make_chunk(document_name, group.label(), group.text()) for group in merge_small_sections(sections)]


def build_sections(blocks: list[Block]) -> list[Section]:
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []

    def close() -> None:
        if body:
            sections.append(Section([text for _, text in stack], "\n\n".join(body)))
            body.clear()

    for block in blocks:
        if block.kind != "heading":
            body.append(block.text)
            continue
        close()
        while stack and stack[-1][0] >= block.level:
            stack.pop()
        stack.append((block.level, _heading_label(block.text)))
    close()
    return sections


def split_section(section: Section) -> list[Section]:
    if len(section.body) <= MAX_CHUNK_CHARS:
        return [section]
    # Leave room for the overlap so it can always be prepended without breaking the limit.
    pieces = add_line_overlap(recursive_split(section.body, MAX_CHUNK_CHARS - OVERLAP_CHARS))
    return [Section(section.path, piece) for piece in pieces]


def recursive_split(text: str, max_size: int, level: int = 0) -> list[str]:
    text = text.strip()
    if len(text) <= max_size:
        return [text] if text else []
    if level >= len(SPLIT_PATTERNS):
        return [text[start:start + max_size] for start in range(0, len(text), max_size)]
    parts = [part.strip() for part in re.split(SPLIT_PATTERNS[level], text) if part.strip()]
    if len(parts) == 1:
        return recursive_split(text, max_size, level + 1)
    return _pack(parts, max_size, SPLIT_JOINERS[level], level)


def add_line_overlap(pieces: list[str]) -> list[str]:
    result = pieces[:1]
    for previous, piece in zip(pieces, pieces[1:]):
        overlap = _trailing_lines(previous, OVERLAP_CHARS)
        combined = f"{overlap}\n{piece}" if overlap else piece
        result.append(combined if len(combined) <= MAX_CHUNK_CHARS else piece)
    return result


def merge_small_sections(sections: list[Section]) -> list[_Group]:
    groups: list[_Group] = []
    for section in sections:
        current = groups[-1] if groups else None
        if current is not None and _can_join(current, section):
            current.members.append(section)
        else:
            groups.append(_Group([section]))
    return _absorb_fragments(groups)


def _can_join(group: _Group, section: Section) -> bool:
    if not _is_related(group, section):
        return False
    if len(group.text()) >= MIN_CHUNK_CHARS and len(section.body) >= MIN_CHUNK_CHARS:
        return False
    return len(_Group([*group.members, section]).text()) <= TARGET_CHUNK_CHARS


def _absorb_fragments(groups: list[_Group]) -> list[_Group]:
    result: list[_Group] = []
    for group in groups:
        previous = result[-1] if result else None
        # A group still under the minimum may stretch its neighbour to the hard limit
        # rather than stay a fragment that carries too little meaning to retrieve.
        if (
            previous is not None
            and len(group.text()) < MIN_CHUNK_CHARS
            and _is_related(previous, group.members[0])
            and len(_Group([*previous.members, *group.members]).text()) <= MAX_CHUNK_CHARS
        ):
            previous.members.extend(group.members)
        else:
            result.append(group)
    return result


def _is_related(group: _Group, section: Section) -> bool:
    parent = section.path[:-1]
    return bool(section.path) and any(
        parent == member.path or parent == member.path[:-1] for member in group.members
    )


def _member_text(member: Section, prefix: list[str]) -> str:
    relative = member.path[len(prefix):]
    if not relative:
        return member.body
    return f"{PATH_SEPARATOR.join(relative)}:\n{member.body}"


def _common_prefix(paths: list[list[str]]) -> list[str]:
    prefix = paths[0]
    for path in paths[1:]:
        length = 0
        while length < min(len(prefix), len(path)) and prefix[length] == path[length]:
            length += 1
        prefix = prefix[:length]
    return prefix


def _heading_label(text: str) -> str:
    return text.strip().rstrip(":").strip()


def _pack(parts: list[str], max_size: int, joiner: str, level: int) -> list[str]:
    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= max_size:
            current = candidate
            continue
        if current:
            pieces.append(current)
        if len(part) > max_size:
            pieces.extend(recursive_split(part, max_size, level + 1))
            current = ""
        else:
            current = part
    if current:
        pieces.append(current)
    return pieces


def _trailing_lines(text: str, budget: int) -> str:
    kept: list[str] = []
    used = 0
    for line in reversed(text.splitlines()):
        cost = len(line) + (1 if kept else 0)
        if used + cost > budget:
            break
        kept.insert(0, line)
        used += cost
    return "\n".join(kept)


def make_chunk(document_name: str, section: str, text: str) -> Chunk:
    header = f"{document_name}{PATH_SEPARATOR}{section}" if section else document_name
    return {
        "document_name": document_name,
        "section": section,
        "text": text,
        "embed_text": f"{header}\n{text}",
    }
