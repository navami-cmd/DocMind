import re
from functools import lru_cache

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(RERANK_MODEL)


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class Index:
    """Vector (FAISS) + keyword (BM25) index over chunks."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.embedder = get_embedder()
        emb = self.embedder.encode(
            [c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=False
        )
        self.emb = np.asarray(emb, dtype="float32")
        self.faiss = faiss.IndexFlatIP(self.emb.shape[1])  # inner product = cosine (normalized)
        self.faiss.add(self.emb)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def search(self, query, k=5, mode="hybrid", rerank=False, pool=20):
        pool = min(pool, len(self.chunks))
        q = np.asarray(
            self.embedder.encode([query], normalize_embeddings=True), dtype="float32"
        )
        _, ids = self.faiss.search(q, pool)
        vec_rank = [int(i) for i in ids[0]]

        bm = self.bm25.get_scores(tokenize(query))
        bm_rank = [int(i) for i in np.argsort(bm)[::-1][:pool]]

        if mode == "vector":
            order = vec_rank
        elif mode == "keyword":
            order = bm_rank
        else:  # hybrid: reciprocal rank fusion of both rankings
            fused = {}
            for ranking in (vec_rank, bm_rank):
                for rank, i in enumerate(ranking):
                    fused[i] = fused.get(i, 0) + 1 / (60 + rank + 1)
            order = sorted(fused, key=fused.get, reverse=True)

        results = []
        for i in order[:pool]:
            results.append({
                **self.chunks[i],
                "id": i,
                "vector_score": float(self.emb[i] @ q[0]),
                "bm25_score": float(bm[i]),
            })

        if rerank and results:
            scores = get_reranker().predict([(query, r["text"]) for r in results])
            for r, s in zip(results, scores):
                r["rerank_score"] = float(s)
            results.sort(key=lambda r: r["rerank_score"], reverse=True)

        return results[:k]
