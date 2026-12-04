"""Interfaces for extracting and chunking text from PDF documents."""

from dataclasses import dataclass

import pymupdf


@dataclass
class Page:
    """Text extracted from a numbered PDF page."""

    num: int
    text: str


@dataclass
class Chunk:
    """A text chunk associated with a PDF page."""

    id: int
    page: int
    text: str


def extract_pages(data: bytes, max_pages: int = 300) -> list[Page]:
    """Extract up to ``max_pages`` pages of text from PDF bytes."""
    if not data.startswith(b"%PDF"):
        raise ValueError("The uploaded file is not a valid PDF.")

    document = pymupdf.open(stream=data, filetype="pdf")
    try:
        if len(document) > max_pages:
            raise ValueError(
                f"The PDF has more than {max_pages} pages. "
                "Please upload a shorter document."
            )

        pages: list[Page] = []
        for page_number in range(len(document)):
            text = document.load_page(page_number).get_text("text").strip()
            if text:
                pages.append(Page(num=page_number + 1, text=text))

        total_text = "".join(page.text for page in pages).strip()
        if len(total_text) < 20:
            raise ValueError(
                "Scanned PDFs aren't supported. Please upload a PDF with selectable text."
            )

        return pages
    finally:
        document.close()


def chunk_pages(pages: list[Page], size: int = 250, overlap: int = 40) -> list[Chunk]:
    """Split pages into overlapping text chunks."""
    if size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")
    if overlap >= size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks: list[Chunk] = []
    for page in pages:
        words = page.text.split()
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            chunk_text = " ".join(words[start:end])
            if chunk_text:
                chunks.append(
                    Chunk(id=len(chunks), page=page.num, text=chunk_text)
                )
            if end == len(words):
                break
            start = end - overlap

    return chunks
