# 📚 DocMind

Chat with your own PDFs. Answers come only from your documents, with page citations
and a **retrieval inspector** that shows exactly how each answer was found.

## Features
- Hybrid search (FAISS vectors + BM25 keywords, fused with reciprocal rank fusion)
- Optional cross-encoder reranker
- Refuses to answer when nothing relevant is found
- Local LLM via Ollama (free, private)
- `eval.py` benchmarks retrieval settings on your own question set

## Run it
```bash
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2         # install Ollama first from ollama.com
streamlit run app.py
```

## Results (fill in after running eval.py)
| Mode | Reranker | hit@5 | MRR |
|------|----------|-------|-----|

## Limitations
TODO: scanned PDFs need OCR, tables and formulas extract badly, etc.
