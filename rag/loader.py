from pypdf import PdfReader


def load_pdf(file):
    """Read a PDF (path or uploaded file) and return a list of {page, text}."""
    reader = PdfReader(file)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages
