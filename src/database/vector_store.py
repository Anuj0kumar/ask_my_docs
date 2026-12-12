from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from src import config

BATCH_SIZE = 500


def get_embedding_model():
    """Local embedding model via Ollama."""
    return OllamaEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.OLLAMA_BASE_URL)


def open_vector_store(embedding_model=None):
    """Opens (or creates) the Chroma collection on disk."""
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        persist_directory=config.DB_DIR,
        embedding_function=embedding_model or get_embedding_model(),
    )


def add_document_chunks(vector_store, chunks, ids, source):
    """Replaces everything stored for `source`, so re-running ingestion never duplicates."""
    old_ids = vector_store.get(where={"source": source})["ids"]

    for start in range(0, len(chunks), BATCH_SIZE):
        end = start + BATCH_SIZE
        vector_store.add_documents(chunks[start:end], ids=ids[start:end])

    # Remove leftovers only after the new chunks are saved
    stale = list(set(old_ids) - set(ids))
    if stale:
        vector_store.delete(ids=stale)


def load_existing_vector_store():
    """Loads the database and fails loudly if nothing has been ingested."""
    vector_store = open_vector_store()
    if not vector_store.get(limit=1)["ids"]:
        raise RuntimeError("Vector database is empty. Run: python -m src.ingest")
    return vector_store
