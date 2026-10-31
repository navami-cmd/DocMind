"""Compare retrieval settings on your own test questions.

Put PDFs in data/ and list questions in tests.json, e.g.
[{"question": "What is overfitting?", "source": "ml_notes.pdf", "page": 12}]

Run:  python eval.py
"""
import glob
import json
import os

from rag.chunker import chunk_pages
from rag.index import Index
from rag.loader import load_pdf


def main(pdf_dir="data", tests_file="tests.json", k=5):
    chunks = []
    for path in glob.glob(os.path.join(pdf_dir, "*.pdf")):
        chunks += chunk_pages(load_pdf(path), os.path.basename(path))
    index = Index(chunks)
    tests = json.load(open(tests_file))

    print(f"{len(tests)} questions, {len(chunks)} chunks\n")
    for mode, rr in [("vector", False), ("keyword", False), ("hybrid", False), ("hybrid", True)]:
        hits, mrr = 0, 0.0
        for t in tests:
            res = index.search(t["question"], k=k, mode=mode, rerank=rr)
            rank = next((n for n, c in enumerate(res, 1)
                         if c["source"] == t["source"] and c["page"] == t["page"]), None)
            if rank:
                hits += 1
                mrr += 1 / rank
        print(f"{mode:8} reranker={str(rr):5} hit@{k}={hits/len(tests):.2f}  MRR={mrr/len(tests):.2f}")


if __name__ == "__main__":
    main()
