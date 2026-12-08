"""PDF text extraction and splitting into searchable chunks.

Chunks never cross a page boundary, so every search result can cite an exact page.
Within a page, text is split on paragraph/sentence boundaries into pieces of roughly
``max_chars`` characters with a small overlap, so a fact cut in half still appears whole in
one of the two neighbouring chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    page: int  # 1-based page number
    index: int  # position of the chunk within the document
    text: str


def extract_pages(pdf_path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return [clean_text(page.extract_text() or "") for page in reader.pages]


def clean_text(text: str) -> str:
    """Normalise PDF text: join hyphenated line breaks, collapse runs of spaces."""
    text = text.replace(" ", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_units(text: str) -> list[str]:
    """Paragraphs, further split into sentences when a paragraph is very long."""
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) <= 600:
            units.append(para)
        else:
            units.extend(s for s in re.split(r"(?<=[.!?;:])\s+", para) if s)
    return units


def chunk_pages(pages: list[str], max_chars: int = 1200, overlap_chars: int = 200) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, text in enumerate(pages, start=1):
        current = ""
        for unit in _split_units(text):
            # A single unit longer than max_chars is hard-split.
            while len(unit) > max_chars:
                head, unit = unit[:max_chars], unit[max_chars - overlap_chars :]
                if current:
                    chunks.append(Chunk(page_no, len(chunks), current))
                    current = ""
                chunks.append(Chunk(page_no, len(chunks), head))
            if current and len(current) + 1 + len(unit) > max_chars:
                chunks.append(Chunk(page_no, len(chunks), current))
                tail = current[-overlap_chars:]
                tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
                current = f"{tail} {unit}"
            else:
                current = f"{current} {unit}".strip()
        if current:
            chunks.append(Chunk(page_no, len(chunks), current))
    return [c for c in chunks if len(c.text) >= 40]  # drop page-number/footer crumbs
