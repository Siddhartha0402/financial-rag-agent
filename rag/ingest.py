"""PDF ingestion: extract text per page, split into overlapping chunks.

Chunks carry the metadata needed to cite them later (doc_id, page, chunk_idx).
The doc_id mixes the filename stem with a short content hash so re-ingesting
the same file is idempotent and re-ingesting a *modified* file gets a new id.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass(frozen=True)
class Chunk:
    id: str           # f"{doc_id}#{chunk_idx}" — used in citations
    doc_id: str
    doc_path: str
    page: int         # 1-indexed
    chunk_idx: int
    text: str


def doc_id_from_path(path: Path) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", path.stem)
    h = hashlib.sha1(path.read_bytes()).hexdigest()[:8]
    return f"{stem}_{h}"


_WHITESPACE_RE = re.compile(r"[ \t]+")
_LINEBREAK_RE = re.compile(r"\n{3,}")


def _clean(text: str) -> str:
    text = text.replace("\r", "")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _LINEBREAK_RE.sub("\n\n", text)
    return text.strip()


def extract_pages(pdf_path: str | Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] with empty pages dropped."""
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages, start=1):
        text = _clean(page.extract_text() or "")
        if text:
            pages.append((i, text))
    return pages


def chunk_pages(
    pages: list[tuple[int, str]],
    *,
    target_chars: int = 1200,
    overlap_chars: int = 200,
) -> list[tuple[int, str]]:
    """Character-windowed chunker that respects page boundaries.

    Financial PDFs extract messily (tables linearise, headers repeat). A
    character window with overlap is robust to that: numbers and their
    captions tend to stay within the same window, and overlap means a
    figure on a page boundary is reachable from both sides.
    """
    out: list[tuple[int, str]] = []
    for page_num, text in pages:
        if len(text) <= target_chars:
            out.append((page_num, text))
            continue
        start = 0
        while start < len(text):
            end = min(start + target_chars, len(text))
            if end < len(text):
                # Back off to the last space inside the window so we don't
                # split words. Only back off if the result is still substantial.
                space = text.rfind(" ", start, end)
                if space > start + target_chars // 2:
                    end = space
            piece = text[start:end].strip()
            if piece:
                out.append((page_num, piece))
            if end >= len(text):
                break
            start = max(end - overlap_chars, start + 1)
    return out


def ingest(pdf_path: str | Path) -> list[Chunk]:
    """PDF → list[Chunk] ready to embed."""
    path = Path(pdf_path).resolve()
    doc_id = doc_id_from_path(path)
    pages = extract_pages(path)
    chunked = chunk_pages(pages)
    return [
        Chunk(
            id=f"{doc_id}#{i}",
            doc_id=doc_id,
            doc_path=str(path),
            page=page_num,
            chunk_idx=i,
            text=text,
        )
        for i, (page_num, text) in enumerate(chunked)
    ]
