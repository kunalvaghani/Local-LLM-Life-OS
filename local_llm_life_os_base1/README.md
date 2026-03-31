# Local LLM Life OS — Base 1

A local-first Python RAG app that lets you ingest your files, embed them locally, retrieve relevant chunks, and chat over them with source citations.

## What this MVP includes
- Folder/file ingestion
- Recursive indexing for common text files and PDFs
- Chunking with overlap
- Local embeddings via Ollama
- Local chat via Ollama
- Source-grounded answers with citation labels like `[S1]`
- Basic Streamlit UI
- SQLite-based local storage
- Incremental refresh that skips unchanged files

## Stack
- Python
- Streamlit
- SQLite
- Ollama
- pypdf

## Requirements
- Python 3.10+
- [Ollama](https://ollama.com/) running locally
- At least one chat model and one embedding model pulled locally

Example:
```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows PowerShell
pip install -r requirements.txt
```

## Run
```bash
streamlit run app.py
```

## How to use
1. Start Ollama.
2. Launch the Streamlit app.
3. Enter a folder path to index.
4. Click **Check Ollama connection**.
5. Click **Ingest / Refresh index**.
6. Ask questions about your files.
7. Expand the source panels to inspect retrieved chunks.

## Supported file types
- `.txt`, `.md`, `.py`, `.json`, `.csv`, `.html`, `.htm`, `.yaml`, `.yml`, `.rst`, `.sql`, `.js`, `.ts`, `.tsx`, `.jsx`, `.css`, `.pdf`

## Project structure
```text
local_llm_life_os_base1/
├── app.py
├── file_ingest.py
├── ollama_client.py
├── rag_engine.py
├── requirements.txt
└── README.md
```

## Notes
- PDF extraction depends on text actually being present in the PDF. Scanned PDFs will need OCR later.
- This MVP uses brute-force cosine similarity over stored embeddings. That keeps it simple. You can later swap this for FAISS or Chroma.
- Answers are instructed to cite sources inline, but the UI always shows the retrieved source chunks separately as the ground-truth backing.

## Strong next upgrades
- Conversation memory
- File watcher auto-refresh
- Better metadata filters
- FAISS/Chroma vector index
- Whisper voice notes
- Daily summary / quest mode
- Graph of entities and ideas
