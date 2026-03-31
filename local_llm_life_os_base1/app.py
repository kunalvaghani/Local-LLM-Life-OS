from __future__ import annotations

from pathlib import Path

import streamlit as st

from ollama_client import OllamaClient, OllamaError
from rag_engine import RagEngine, RagStore


st.set_page_config(page_title="Local LLM Life OS — Base 1", page_icon="🧠", layout="wide")


@st.cache_resource
def get_engine(db_path: str, ollama_url: str) -> RagEngine:
    store = RagStore(db_path=db_path)
    ollama = OllamaClient(base_url=ollama_url)
    return RagEngine(store=store, ollama=ollama)


def render_source_card(index: int, source) -> None:
    with st.expander(f"[S{index}] {source.source_ref} · score={source.score:.3f}"):
        st.code(source.text, language="markdown")


st.title("🧠 Local LLM Life OS — Base 1")
st.caption("Private local RAG over your files with Streamlit + Python + Ollama.")

with st.sidebar:
    st.header("Settings")
    data_folder = st.text_input("Folder to index", value=str(Path.home()))
    db_path = st.text_input("SQLite DB path", value="rag_store.db")
    ollama_url = st.text_input("Ollama URL", value="http://127.0.0.1:11434")
    chat_model = st.text_input("Chat model", value="llama3.1:8b")
    embed_model = st.text_input("Embedding model", value="nomic-embed-text")
    top_k = st.slider("Retrieved chunks", min_value=3, max_value=10, value=5)
    chunk_size = st.slider("Chunk size", min_value=300, max_value=1800, value=900, step=50)
    overlap = st.slider("Chunk overlap", min_value=50, max_value=400, value=180, step=10)

engine = get_engine(db_path=db_path, ollama_url=ollama_url)

col_a, col_b = st.columns([1, 1])

with col_a:
    st.subheader("1) Index your folder")
    st.write(
        "Supported file types: txt, md, pdf, py, json, csv, html, yaml, sql, js/ts, css and similar text files."
    )

    if st.button("Check Ollama connection", use_container_width=True):
        try:
            engine.ollama.ensure_connection()
            models = engine.ollama.list_models()
            if models:
                st.success("Connected to Ollama.")
                st.write("Available models:")
                st.code("\n".join(models))
            else:
                st.warning("Connected to Ollama, but no local models were listed.")
        except Exception as exc:
            st.error(str(exc))

    if st.button("Ingest / Refresh index", type="primary", use_container_width=True):
        try:
            with st.spinner("Indexing files locally..."):
                report = engine.ingest_folder(
                    folder_path=data_folder,
                    embed_model=embed_model,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
            st.success("Indexing complete.")
            st.json(report)
        except Exception as exc:
            st.error(str(exc))

    stats = engine.store.stats()
    st.metric("Indexed files", stats["files"])
    st.metric("Indexed chunks", stats["chunks"])

with col_b:
    st.subheader("2) Chat with your files")
    question = st.text_area(
        "Ask a question about your indexed content",
        placeholder="What did I write about my startup ideas?",
        height=140,
    )

    if st.button("Ask local LLM", use_container_width=True):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            try:
                with st.spinner("Retrieving sources and asking the local model..."):
                    result = engine.answer_question(
                        question=question.strip(),
                        chat_model=chat_model,
                        embed_model=embed_model,
                        top_k=top_k,
                    )
                st.markdown("### Answer")
                st.write(result["answer"])
                st.markdown("### Sources")
                for idx, source in enumerate(result["sources"], start=1):
                    render_source_card(idx, source)
            except OllamaError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error: {exc}")

st.divider()

st.markdown(
    """
### Suggested first run
1. Pull local models in Ollama, for example `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text`.
2. Set the folder you want to index.
3. Click **Ingest / Refresh index**.
4. Ask questions and inspect the retrieved source chunks.

### Notes
- The app stores chunk embeddings in a local SQLite database.
- Re-ingesting skips unchanged files automatically.
- PDF citations are shown per page when text extraction succeeds.
"""
)
