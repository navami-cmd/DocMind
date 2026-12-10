---
title: Marginalia
emoji: ✦
colorFrom: red
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# ✦ Marginalia

*your notes, in conversation.*

Upload your own PDFs and ask questions. Every answer is built only from your documents
and comes with page citations plus a **retrieval inspector** that shows how it was found.

## How it works
`PDF → chunks → embeddings (FAISS) + keywords (BM25) → hybrid fusion → cross-encoder rerank → LLM → cited answer`

## Run locally
```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --reload
```
Open http://localhost:8000

Choose a language model with environment variables (see `rag/llm.py`): Ollama (default, local),
any OpenAI-compatible API (Groq, OpenRouter…), Anthropic, or `none`.

## Evaluate retrieval
Put PDFs in `data/`, questions in `tests.json`, then run `python eval.py`.

| Mode | Reranker | hit@5 | MRR |
|------|----------|-------|-----|
| *fill in with your results* | | | |

## Limitations
Scanned PDFs need OCR; tables and formulas extract poorly. Libraries live in memory per browser session.
