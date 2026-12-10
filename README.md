<div align="center">

# ✦ Marginalia

*your notes, in conversation*

Upload your PDFs. Ask anything. Get answers from **your own pages**, with the page number.

![Python](https://img.shields.io/badge/python-3.11-7a4342?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/fastapi-e8c9a0?style=flat-square&logo=fastapi&logoColor=4a2423)
![RAG](https://img.shields.io/badge/RAG-hybrid%20search-4a2423?style=flat-square)

</div>

<!-- Add a screenshot: save it as docs/screenshot.png, then remove these comment markers
<p align="center"><img src="docs/screenshot.png" width="760"></p>
-->

&nbsp;

### ✦ What it does

- **Answers only from your documents**, and says so when it can't find something
- **Cites the file and page** for every answer, so you can check it
- **Hybrid search** (meaning + keywords) with a **re-ranker** for accuracy
- **Retrieval inspector** shows exactly how each answer was found

&nbsp;

### ✦ Run it

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements.txt
python -m uvicorn server:app --reload
```

Open **http://localhost:8000**, drop in a PDF, and start asking.

For written answers, install [Ollama](https://ollama.com) and run `ollama pull llama3.2`.
Prefer an API? Set `LLM_PROVIDER` (`openai`, `anthropic` or `none`) and `LLM_API_KEY` as environment variables. See `rag/llm.py`.

&nbsp;

### ✦ Under the hood

`PDF → chunks → embeddings + BM25 → rank fusion → cross-encoder → LLM → cited answer`

Built with FastAPI, FAISS, sentence-transformers and rank-bm25.
Measure it yourself: add questions to `tests.json` and run `python eval.py`.

&nbsp;

<div align="center">

<sub>Scanned PDFs need OCR (coming soon) · libraries live in memory per session</sub>

</div>
