from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

from file_ingest import TextChunk, build_chunks, iter_supported_files
from ollama_client import OllamaClient


SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    path TEXT PRIMARY KEY,
    fingerprint TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    path TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    FOREIGN KEY(path) REFERENCES files(path)
);

CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path);
"""


@dataclass
class SearchResult:
    source_ref: str
    path: str
    chunk_index: int
    score: float
    text: str


class RagStore:
    def __init__(self, db_path: str = "rag_store.db") -> None:
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    @staticmethod
    def fingerprint_file(path: Path) -> str:
        stat = path.stat()
        payload = f"{path.resolve()}::{stat.st_size}::{stat.st_mtime_ns}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def get_file_fingerprint(self, rel_path: str) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT fingerprint FROM files WHERE path = ?", (rel_path,)).fetchone()
        return row[0] if row else None

    def replace_chunks(self, rel_path: str, fingerprint: str, chunks: Sequence[TextChunk], embeddings: Sequence[List[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")

        with self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE path = ?", (rel_path,))
            conn.execute(
                "INSERT OR REPLACE INTO files(path, fingerprint, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP)",
                (rel_path, fingerprint),
            )
            conn.executemany(
                "INSERT INTO chunks(path, source_ref, chunk_index, text, embedding_json) VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        chunk.path,
                        chunk.source_ref,
                        chunk.chunk_index,
                        chunk.text,
                        json.dumps(embedding),
                    )
                    for chunk, embedding in zip(chunks, embeddings)
                ],
            )
            conn.commit()

    def delete_missing_files(self, rel_paths_on_disk: Sequence[str]) -> int:
        rel_paths_set = set(rel_paths_on_disk)
        deleted = 0
        with self._connect() as conn:
            rows = conn.execute("SELECT path FROM files").fetchall()
            db_paths = {row[0] for row in rows}
            to_delete = db_paths - rel_paths_set
            deleted = len(to_delete)
            for path in to_delete:
                conn.execute("DELETE FROM chunks WHERE path = ?", (path,))
                conn.execute("DELETE FROM files WHERE path = ?", (path,))
            conn.commit()
        return deleted

    def stats(self) -> Dict[str, int]:
        with self._connect() as conn:
            files_count = conn.execute("SELECT COUNT(*) FROM files").fetchone()[0]
            chunks_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"files": files_count, "chunks": chunks_count}

    def all_chunks(self) -> List[sqlite3.Row]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path, source_ref, chunk_index, text, embedding_json FROM chunks ORDER BY path, chunk_index"
            ).fetchall()
        return rows


class RagEngine:
    def __init__(self, store: RagStore, ollama: OllamaClient) -> None:
        self.store = store
        self.ollama = ollama

    def ingest_folder(
        self,
        folder_path: str,
        embed_model: str,
        chunk_size: int = 900,
        overlap: int = 180,
    ) -> Dict[str, int]:
        root = Path(folder_path).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"Folder does not exist or is not a directory: {root}")

        indexed_files = 0
        indexed_chunks = 0
        skipped_files = 0
        rel_paths_on_disk: List[str] = []

        for path in iter_supported_files(root):
            rel_path = str(path.relative_to(root))
            rel_paths_on_disk.append(rel_path)
            fingerprint = self.store.fingerprint_file(path)
            if self.store.get_file_fingerprint(rel_path) == fingerprint:
                skipped_files += 1
                continue

            chunks = build_chunks(path, root, chunk_size=chunk_size, overlap=overlap)
            if not chunks:
                continue

            embeddings = [self.ollama.embed(embed_model, chunk.text) for chunk in chunks]
            self.store.replace_chunks(rel_path, fingerprint, chunks, embeddings)
            indexed_files += 1
            indexed_chunks += len(chunks)

        removed_files = self.store.delete_missing_files(rel_paths_on_disk)
        return {
            "indexed_files": indexed_files,
            "indexed_chunks": indexed_chunks,
            "skipped_files": skipped_files,
            "removed_files": removed_files,
        }

    @staticmethod
    def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, embed_model: str, top_k: int = 5) -> List[SearchResult]:
        rows = self.store.all_chunks()
        if not rows:
            return []

        query_embedding = self.ollama.embed(embed_model, query)
        scored: List[SearchResult] = []

        for row in rows:
            embedding = json.loads(row["embedding_json"])
            score = self._cosine_similarity(query_embedding, embedding)
            scored.append(
                SearchResult(
                    source_ref=row["source_ref"],
                    path=row["path"],
                    chunk_index=row["chunk_index"],
                    score=score,
                    text=row["text"],
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def answer_question(
        self,
        question: str,
        chat_model: str,
        embed_model: str,
        top_k: int = 5,
    ) -> Dict[str, object]:
        matches = self.search(question, embed_model=embed_model, top_k=top_k)
        if not matches:
            return {
                "answer": "I don't have any indexed content yet. Ingest a folder first.",
                "sources": [],
            }

        context_blocks = []
        for idx, match in enumerate(matches, start=1):
            context_blocks.append(
                f"[S{idx}] Source: {match.source_ref}\n"
                f"Relevance: {match.score:.4f}\n"
                f"Content:\n{match.text}"
            )

        system_prompt = (
            "You are a precise local RAG assistant. Use only the provided sources. "
            "If the answer is not supported by the sources, say so clearly. "
            "Cite supporting sources inline using labels like [S1] or [S2]. "
            "Do not invent file names, facts, or citations."
        )

        user_prompt = (
            f"Question: {question}\n\n"
            f"Sources:\n\n{'\n\n'.join(context_blocks)}\n\n"
            "Write a concise answer grounded in the sources above."
        )

        answer = self.ollama.chat(
            chat_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        return {
            "answer": answer,
            "sources": matches,
        }
