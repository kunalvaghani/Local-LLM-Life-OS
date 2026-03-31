from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".py",
    ".json",
    ".csv",
    ".html",
    ".htm",
    ".yaml",
    ".yml",
    ".rst",
    ".pdf",
    ".sql",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".css",
}


@dataclass
class RawDocument:
    path: str
    source_ref: str
    text: str


@dataclass
class TextChunk:
    path: str
    source_ref: str
    chunk_index: int
    text: str



def iter_supported_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            yield path



def read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_bytes().decode("utf-8", errors="ignore")



def extract_documents(path: Path, root: Path) -> List[RawDocument]:
    rel_path = str(path.relative_to(root))

    if path.suffix.lower() != ".pdf":
        return [RawDocument(path=rel_path, source_ref=rel_path, text=read_text_file(path))]

    documents: List[RawDocument] = []
    reader = PdfReader(str(path))
    for page_index, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            documents.append(
                RawDocument(
                    path=rel_path,
                    source_ref=f"{rel_path} (page {page_index})",
                    text=page_text,
                )
            )
    return documents



def chunk_text(text: str, chunk_size: int = 900, overlap: int = 180) -> List[str]:
    cleaned = "\n".join(line.rstrip() for line in text.splitlines())
    cleaned = cleaned.strip()
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(text_len, start + chunk_size)
        if end < text_len:
            candidate_break = cleaned.rfind("\n", start, end)
            if candidate_break <= start:
                candidate_break = cleaned.rfind(" ", start, end)
            if candidate_break > start + max(50, chunk_size // 3):
                end = candidate_break

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks



def build_chunks(path: Path, root: Path, chunk_size: int = 900, overlap: int = 180) -> List[TextChunk]:
    chunks: List[TextChunk] = []
    for raw_doc in extract_documents(path, root):
        for idx, chunk in enumerate(chunk_text(raw_doc.text, chunk_size=chunk_size, overlap=overlap)):
            chunks.append(
                TextChunk(
                    path=raw_doc.path,
                    source_ref=raw_doc.source_ref,
                    chunk_index=idx,
                    text=chunk,
                )
            )
    return chunks
