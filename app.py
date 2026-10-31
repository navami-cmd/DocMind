import pandas as pd
import streamlit as st

from rag.chunker import chunk_pages
from rag.generator import ask_ollama, build_prompt
from rag.index import Index
from rag.loader import load_pdf

st.set_page_config(page_title="DocMind", page_icon="📚", layout="wide")
st.title("📚 DocMind: chat with your documents")

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox("Search mode", ["hybrid", "vector", "keyword"])
    rerank = st.checkbox("Use cross-encoder reranker", value=True)
    k = st.slider("Chunks sent to the LLM (top-k)", 1, 10, 4)
    chunk_size = st.slider("Chunk size (words)", 100, 400, 200, step=50)
    min_score = st.slider("Minimum similarity to answer", 0.0, 1.0, 0.25, 0.05)
    use_llm = st.checkbox("Generate answer with LLM (needs Ollama)", value=True)
    model = st.text_input("Ollama model", "llama3.2")

files = st.file_uploader("Upload your PDFs", type="pdf", accept_multiple_files=True)

if st.button("Build index") and files:
    with st.spinner("Reading and indexing..."):
        chunks = []
        for f in files:
            chunks += chunk_pages(load_pdf(f), f.name, chunk_size, chunk_size // 5)
        if not chunks:
            st.error("No text found. Scanned PDFs need OCR (a future upgrade!).")
        else:
            st.session_state.index = Index(chunks)
            st.success(f"Indexed {len(chunks)} chunks from {len(files)} file(s).")

index = st.session_state.get("index")
if index is None:
    st.info("Upload one or more PDFs and click **Build index** to start.")
else:
    question = st.chat_input("Ask something about your documents")
    if question:
        results = index.search(question, k=k, mode=mode, rerank=rerank)
        best = max(r["vector_score"] for r in results)

        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            if best < min_score:
                st.warning("I couldn't find this in your documents.")
            elif use_llm:
                try:
                    st.write(ask_ollama(build_prompt(question, results), model))
                except Exception as e:
                    st.error(f"Could not reach Ollama ({e}). Showing passages only.")

            st.subheader("Sources")
            for i, r in enumerate(results, 1):
                with st.expander(f"[{i}] {r['source']}, page {r['page']}"):
                    st.write(r["text"])

            with st.expander("🔍 Retrieval inspector (how the answer was found)"):
                st.caption(f"mode={mode}, reranker={'on' if rerank else 'off'}, "
                           f"best similarity={best:.2f}")
                df = pd.DataFrame(results).drop(columns=["text"])
                st.dataframe(df, use_container_width=True)
