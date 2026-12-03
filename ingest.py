"""Split markdown text into chunks and save them safely to ChromaDB."""

from __future__ import annotations

import argparse
from pathlib import Path
import chromadb

DEFAULT_KB_DIR = Path(__file__).resolve().parent / "knowledge_base"
DEFAULT_DB_DIR = Path(__file__).resolve().parent / "chroma_db"


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-boundary chunks, preserving technical tokens and numbers."""
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        current: list[str] = []
        length = 0
        idx = start
        while idx < len(words):
            word = words[idx]
            added = len(word) + (1 if current else 0)
            if current and length + added > chunk_size:
                break
            current.append(word)
            length += added
            idx += 1

        chunks.append(" ".join(current))
        if idx >= len(words):
            break

        # Step back by ~overlap characters of trailing words for context continuity
        overlap_chars = 0
        next_start = idx
        while next_start > start + 1 and overlap_chars < overlap:
            next_start -= 1
            overlap_chars += len(words[next_start]) + 1
        start = next_start

    return chunks


def ingest_directory(
    kb_dir: Path = DEFAULT_KB_DIR,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = "ece_knowledge",
    chunk_size: int = 500,
    overlap: int = 50,
) -> int:
    """Save .md and .txt files into ChromaDB with idempotent upsert and stale-chunk cleanup."""
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_or_create_collection(collection_name)

    docs, ids, metas = [], [], []
    for path in sorted(kb_dir.glob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        for idx, chunk in enumerate(chunk_text(text, chunk_size=chunk_size, overlap=overlap)):
            docs.append(chunk)
            ids.append(f"{path.name}::chunk_{idx}")
            metas.append({"source": path.name, "chunk_index": idx})

    existing_ids = set(collection.get(include=[])["ids"])
    stale_ids = sorted(existing_ids - set(ids))
    if stale_ids:
        collection.delete(ids=stale_ids)

    if docs:
        collection.upsert(documents=docs, ids=ids, metadatas=metas)
    return collection.count()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest ECE knowledge base into ChromaDB.")
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    args = parser.parse_args()

    total = ingest_directory(args.kb_dir, args.db_dir)
    print(f"Ingestion complete. Collection 'ece_knowledge' now holds {total} chunks.")


if __name__ == "__main__":
    main()
