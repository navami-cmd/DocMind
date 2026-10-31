def chunk_pages(pages, source, chunk_size=200, overlap=40):
    """Split each page into overlapping word chunks, remembering source + page."""
    chunks = []
    step = max(chunk_size - overlap, 1)
    for p in pages:
        words = p["text"].split()
        for start in range(0, len(words), step):
            piece = words[start:start + chunk_size]
            chunks.append({"text": " ".join(piece), "source": source, "page": p["page"]})
            if start + chunk_size >= len(words):
                break
    return chunks
