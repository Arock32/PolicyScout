from dataclasses import dataclass
from typing import Literal

MAX_BOLD_HEADING_WORDS = 10


class UnsupportedFileError(Exception):
    pass


@dataclass(frozen=True)
class Block:
    kind: Literal["heading", "paragraph", "table"]
    text: str
    level: int | None = None
