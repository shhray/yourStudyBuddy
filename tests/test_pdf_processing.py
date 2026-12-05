import pymupdf

from src.pdf_processing import Page, chunk_pages, extract_pages


def test_extract_pages_rejects_non_pdf():
    try:
        extract_pages(b"not a PDF")
    except ValueError as exc:
        assert "not a valid PDF" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_extract_pages_rejects_empty_pdf():
    document = pymupdf.open()
    document.new_page()
    data = document.tobytes()
    document.close()

    try:
        extract_pages(data)
    except ValueError as exc:
        assert "Scanned PDFs aren't supported" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_chunk_pages_overlap():
    pages = [Page(num=1, text="one two three four five six")]

    chunks = chunk_pages(pages, size=4, overlap=2)

    assert [chunk.text for chunk in chunks] == [
        "one two three four",
        "three four five six",
    ]
    assert [chunk.id for chunk in chunks] == [0, 1]
