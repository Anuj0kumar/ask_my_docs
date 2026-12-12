"""
Builds the search index.

    python -m src.ingest                      # sample report
    python -m src.ingest a.pdf b.pdf          # your own files
"""
import hashlib
import sys
from pathlib import Path

from src import config
from src.database.vector_store import add_document_chunks, open_vector_store
from src.ingestion.document_loader import chunk_documents, load_pdf


def prepare_chunks(file_path):
    """Returns (chunks, ids, source). IDs depend only on file content and position."""
    path = Path(file_path)
    file_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    chunks = chunk_documents(load_pdf(str(path)))

    for chunk in chunks:
        chunk.metadata["source"] = path.name
        # PyMuPDF counts pages from 0; PDF viewers count from 1
        chunk.metadata["page"] = chunk.metadata["page"] + 1

    ids = [f"{file_hash}-{chunk.metadata['page']}-{i}" for i, chunk in enumerate(chunks)]
    return chunks, ids, path.name


def ingest(file_paths, vector_store=None):
    vector_store = vector_store or open_vector_store()
    for file_path in file_paths:
        chunks, ids, source = prepare_chunks(file_path)
        if not chunks:
            print(f"Skipped {source}: no text found (scanned PDF?)")
            continue
        add_document_chunks(vector_store, chunks, ids, source)
        print(f"Indexed {source}: {len(chunks)} chunks")


if __name__ == "__main__":
    ingest(sys.argv[1:] or [config.DEFAULT_PDF])
