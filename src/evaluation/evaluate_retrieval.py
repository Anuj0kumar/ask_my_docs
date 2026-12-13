"""
Measures the search step alone, without the LLM.

    python -m src.evaluation.evaluate_retrieval

hit@k : share of questions where one of the top k chunks contains the evidence
MRR   : how high the first correct chunk is ranked (1.0 = always first)
"""
import json
import re
import unicodedata

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from src import config
from src.database.vector_store import load_existing_vector_store
from src.retrieval.hybrid_retriever import build_hybrid_retriever, tokenize
from src.retrieval.reranker import build_advanced_retriever

GOLDEN_DATASET = config.ROOT_DIR / "data" / "evaluation" / "golden_dataset.json"


def normalize(text):
    """PDF text has ligatures and line breaks, so clean it before matching."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def is_relevant(chunk_text, evidence):
    text = normalize(chunk_text)
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in evidence)


def load_questions():
    """Only the questions whose answer is in the document."""
    items = json.loads(GOLDEN_DATASET.read_text(encoding="utf-8"))
    return [item for item in items if item.get("answerable", True)]


def score(retriever, questions, k):
    hits, reciprocal_ranks, misses = 0, 0.0, []
    for item in questions:
        documents = retriever.invoke(item["question"])[:k]
        rank = next(
            (i for i, doc in enumerate(documents, 1) if is_relevant(doc.page_content, item["evidence"])),
            None,
        )
        if rank:
            hits += 1
            reciprocal_ranks += 1 / rank
        else:
            misses.append(item["question"])
    return hits / len(questions), reciprocal_ranks / len(questions), misses


def main():
    db = load_existing_vector_store()
    data = db.get()
    chunks = [Document(page_content=t, metadata=m) for t, m in zip(data["documents"], data["metadatas"])]
    questions = load_questions()

    bm25 = BM25Retriever.from_documents(chunks, preprocess_func=tokenize, k=3)
    vector = db.as_retriever(search_kwargs={"k": 3})
    hybrid = build_hybrid_retriever(chunks, db)
    reranked = build_advanced_retriever(hybrid, top_k=3)

    runs = [
        ("BM25 only", bm25, 3),
        ("Vector only", vector, 3),
        ("Hybrid", hybrid, 3),
        ("Hybrid, all candidates", hybrid, 10),
        ("Hybrid + reranker", reranked, 3),
    ]

    print(f"\n{len(questions)} questions\n")
    print(f"{'Setup':<26}{'k':>4}{'hit@k':>8}{'MRR':>7}")
    misses = []
    for name, retriever, k in runs:
        hit, mrr, misses = score(retriever, questions, k)
        print(f"{name:<26}{k:>4}{hit:>8.2f}{mrr:>7.2f}")

    print("\nMissed by the full pipeline:")
    for question in misses or ["none"]:
        print(f"  - {question}")


if __name__ == "__main__":
    main()
