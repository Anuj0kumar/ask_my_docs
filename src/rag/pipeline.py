"""The one RAG pipeline used by the API, the UI and the evaluation script."""
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document

from src.database.vector_store import load_existing_vector_store
from src.llm import PROMPT, AnswerParser, get_llm
from src.retrieval.hybrid_retriever import build_hybrid_retriever
from src.retrieval.reranker import build_advanced_retriever


def build_pipeline():
    """Hybrid search -> cross-encoder rerank (top 3) -> LLM."""
    db = load_existing_vector_store()

    # BM25 lives in memory, so rebuild it from the chunks stored in Chroma
    data = db.get()
    chunks = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(data["documents"], data["metadatas"])
    ]

    retriever = build_advanced_retriever(build_hybrid_retriever(chunks, db), top_k=3)
    qa_chain = create_stuff_documents_chain(get_llm(), PROMPT, output_parser=AnswerParser())
    return create_retrieval_chain(retriever, qa_chain)


def format_sources(documents, snippet_length=200):
    """Turns retrieved chunks into citations: file, PDF page and a short snippet."""
    return [
        {
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "snippet": " ".join(doc.page_content.split())[:snippet_length],
        }
        for doc in documents
    ]
