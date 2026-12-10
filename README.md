<div align="center">

# ✦ Marginalia

### *your notes, in conversation*

Upload your PDFs and ask questions in plain language.
Every answer comes **only from your documents**, with page citations and a built-in
**retrieval inspector** that shows exactly how the answer was found.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-vector%20search-7a4342)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)

</div>

<!-- After you run the site, take a screenshot, save it as docs/screenshot.png,
     then delete this comment line and the closing one, so the image shows up:
![Marginalia screenshot](docs/screenshot.png)
-->

---

## Why this exists

General chatbots guess. When you are studying, a confident wrong answer is worse than no answer.
Marginalia is a **Retrieval-Augmented Generation (RAG)** system built from scratch to be honest:

- It answers only from the pages you upload.
- It cites the **file and page** for every claim, so you can verify it.
- It says *"I couldn't find this in your documents"* when the answer is not there.
- It lets you **inspect the retrieval** (passages and scores) instead of treating the model as a black box.

## Features

| | |
|---|---|
| **Hybrid retrieval** | Semantic search (FAISS + MiniLM embeddings) combined with keyword search (BM25) using reciprocal rank fusion |
| **Cross-encoder re-ranking** | A second model re-scores the top passages for precision |
| **Grounded answers** | Prompt and similarity threshold keep answers inside your documents |
| **Clickable citations** | `[1]`, `[2]` in the answer open the exact source passage |
| **Retrieval inspector** | Table of meaning, keyword and re-rank scores behind every answer |
| **Private libraries** | Each visitor gets a separate in-memory library; nothing is shared between sessions |
| **Pluggable LLM** | Ollama (local, free), any OpenAI-compatible API (Groq, OpenRouter...), Anthropic, or none |
| **Evaluation script** | Benchmark vector vs keyword vs hybrid vs re-ranked search on your own questions |

## How it works

```mermaid
flowchart LR
    A[PDF upload] --> B[Extract text per page]
    B --> C[Overlapping chunks]
    C --> D[Embeddings<br/>all-MiniLM-L6-v2]
    C --> E[BM25 keyword index]
    D --> F[FAISS vector search]
    F --> G[Reciprocal rank fusion]
    E --> G
    G --> H[Cross-encoder re-rank]
    H --> I[LLM writes cited answer]
```

1. **Ingest:** text is extracted page by page, so every chunk remembers its file and page number.
2. **Chunk:** pages are split into overlapping word windows so ideas are not cut in half.
3. **Index:** chunks are embedded into vectors (FAISS) and indexed for keywords (BM25).
4. **Retrieve:** a question is searched both ways, and the two rankings are fused.
5. **Re-rank:** a cross-encoder reads the question with each candidate passage and re-orders them.
6. **Generate:** the best passages go to an LLM with strict instructions to answer only from them and cite sources.

## Quick start

**Requirements:** Python 3.10+ and (optional) [Ollama](https://ollama.com) for local answers.

```bash
git clone https://github.com/navami-cmd/DocMind.git
cd DocMind

python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
python -m pip install -r requirements.txt

ollama pull llama3.2             # optional, for written answers
python -m uvicorn server:app --reload
```

Open **http://localhost:8000**, drop in a PDF, click **Build my library**, and ask away.
The first build downloads two small models (about 100 MB), so allow a minute.

## Choose a language model

Set environment variables before starting the server. With no setup, it uses local Ollama.
If no model is reachable, the app still works and shows the best matching passages.

| `LLM_PROVIDER` | Needs | Notes |
|---|---|---|
| `ollama` (default) | Ollama running locally | Free and private. Optional: `OLLAMA_MODEL` |
| `openai` | `LLM_API_KEY`, optional `LLM_MODEL`, `LLM_BASE_URL` | Works with Groq, OpenRouter and other OpenAI-compatible APIs |
| `anthropic` | `LLM_API_KEY`, optional `LLM_MODEL` | Claude models |
| `none` | nothing | Retrieval only, no written answer |

PowerShell example (free Groq key):

```powershell
$env:LLM_PROVIDER="openai"
$env:LLM_API_KEY="your-key-here"
$env:LLM_MODEL="llama-3.1-8b-instant"
python -m uvicorn server:app --reload
```

> Never commit API keys. Keep them in environment variables or your host's secrets settings.

## Evaluation

Retrieval quality is measured, not assumed. Put PDFs in `data/`, list questions with the
expected file and page in `tests.json`, then run:

```bash
python eval.py
```

| Search setup | hit@5 | MRR |
|---|---|---|
| Vector only | _run `eval.py`_ | _run `eval.py`_ |
| Keyword only (BM25) | _run `eval.py`_ | _run `eval.py`_ |
| Hybrid | _run `eval.py`_ | _run `eval.py`_ |
| Hybrid + re-rank | _run `eval.py`_ | _run `eval.py`_ |

*hit@5: the correct page appears in the top 5. MRR: how high the correct page ranks on average.*

## Project structure

```
.
├── server.py          FastAPI app: upload, session and ask endpoints
├── index.html         Landing page and study desk (vanilla HTML, CSS, JS)
├── eval.py            Retrieval benchmark
├── tests.json         Your test questions
├── Dockerfile         Container for deployment
├── requirements.txt
└── rag/
    ├── loader.py      PDF text extraction
    ├── chunker.py     Overlapping chunks with file + page metadata
    ├── index.py       FAISS + BM25 + fusion + cross-encoder re-ranker
    ├── generator.py   Grounded prompt builder
    └── llm.py         Pluggable LLM providers
```

## API

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status and active LLM provider |
| `GET` | `/api/session` | Whether this browser already has a library |
| `POST` | `/api/upload` | Upload up to 5 PDFs (25 MB each) and build the index |
| `POST` | `/api/ask` | Ask a question; returns the answer and ranked sources |

Interactive docs are available at `/api/docs` while the server runs.

## Deploy (Hugging Face Spaces, free)

1. Create a new **Docker** Space on [huggingface.co](https://huggingface.co).
2. Add your LLM settings under **Settings, Variables and secrets** (for example `LLM_PROVIDER`, `LLM_API_KEY`).
3. Upload the project files. In the **Space's copy** of this README, put these lines at the very top:

```yaml
---
title: Marginalia
emoji: ✦
sdk: docker
app_port: 7860
---
```

The included `Dockerfile` installs CPU-only PyTorch and pre-downloads the models so the first visit is fast.

## Limitations

- **Scanned PDFs** need OCR, which is not implemented yet. Only PDFs with selectable text work.
- **Tables and formulas** extract poorly from PDFs and can reduce answer quality.
- **Libraries live in memory.** They are cleared when the server restarts, and the oldest sessions are evicted.
- Answer quality depends on the connected language model.

## Roadmap

- [ ] OCR support for scanned notes
- [ ] Study tools: summaries, quizzes and revision checklists
- [ ] Multilingual questions over English documents
- [ ] Thumbs up/down feedback to track real-world answer quality
- [ ] Persistent libraries with a vector database

## Built with

FastAPI · FAISS · sentence-transformers · rank-bm25 · pypdf · vanilla JavaScript

---

<div align="center">

Built as a hands-on project to learn retrieval, embeddings, re-ranking and LLM grounding end to end.

</div>
