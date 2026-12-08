"""Один чанк на каждый раздел Markdown уровня H2."""

from dataclasses import dataclass
from pathlib import Path

MAX_CHARS = 1200


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    section: str
    chunk_index: int
    content: str

    @property
    def key(self) -> str:
        return f"{self.doc_id}#{self.section}#{self.chunk_index}"


def _split(text: str) -> list[str]:
    """Упаковывает абзацы в куски не длиннее MAX_CHARS (более длинный абзац остаётся целым)."""
    pieces: list[str] = []
    for paragraph in text.split("\n\n"):
        if pieces and len(pieces[-1]) + len(paragraph) < MAX_CHARS:
            pieces[-1] += "\n\n" + paragraph
        else:
            pieces.append(paragraph)
    return pieces


def chunk_markdown(doc_id: str, markdown: str) -> list[Chunk]:
    head, *sections = markdown.split("\n## ")
    title = head.strip().splitlines()[0].lstrip("# ").strip()
    chunks = []
    for block in sections:
        section, _, body = block.partition("\n")
        for i, piece in enumerate(_split(body.strip())):
            # Заголовок переносит в каждый чанк контекст, например «(2025, устарело)».
            content = f"{title} — {section.strip()}\n{piece}"
            chunks.append(Chunk(doc_id, section.strip(), i, content))
    return chunks


def load_knowledge_base(directory: Path) -> list[Chunk]:
    chunks = [
        chunk
        for path in sorted(directory.glob("*.md"))
        for chunk in chunk_markdown(path.stem, path.read_text(encoding="utf-8"))
    ]
    if not chunks:
        raise FileNotFoundError(f"no Markdown sections found in {directory}")
    return chunks
