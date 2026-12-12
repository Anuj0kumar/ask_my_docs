"""Fast tests: no Ollama and no model downloads needed."""
import threading

import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from src import api, config, ingest
from src.database.vector_store import open_vector_store
from src.llm import PROMPT, AnswerParser
from src.retrieval.hybrid_retriever import tokenize

KEY = {"X-API-Key": "test-key"}


class FakeChain:
    def invoke(self, _):
        doc = Document(page_content="Methane (CH4) rose.", metadata={"source": "a.pdf", "page": 1})
        return {"answer": "ok", "context": [doc]}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "test-key")
    monkeypatch.setattr(api, "build_pipeline", lambda: FakeChain())
    api.limiter.reset()
    with TestClient(api.app) as test_client:
        yield test_client


def ask(client, question="What rose?", headers=KEY):
    return client.post("/api/v1/ask", json={"question": question}, headers=headers)


def test_answer_has_sources(client):
    body = ask(client).json()
    assert body["sources"] == [{"source": "a.pdf", "page": 1, "snippet": "Methane (CH4) rose."}]


def test_wrong_key_and_bad_question_are_rejected(client):
    assert ask(client, headers={"X-API-Key": "nope"}).status_code == 403
    assert ask(client, question="   ").status_code == 422


def test_wrong_keys_are_rate_limited(client):
    codes = [ask(client, headers={"X-API-Key": "nope"}).status_code for _ in range(12)]
    assert 429 in codes


def test_slow_requests_run_in_parallel(client):
    barrier = threading.Barrier(3, timeout=10)

    class WaitingChain(FakeChain):
        def invoke(self, payload):
            barrier.wait()  # passes only if 3 requests are inside at the same time
            return super().invoke(payload)

    api.ml_models["rag_chain"] = WaitingChain()
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(ask(client).status_code)) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert codes == [200, 200, 200]


def test_not_ready_without_backend(monkeypatch):
    def broken():
        raise RuntimeError("no database")

    monkeypatch.setattr(api, "build_pipeline", broken)
    with TestClient(api.app) as test_client:
        assert test_client.get("/health").status_code == 200
        assert test_client.get("/ready").status_code == 503


def test_tokenizer_ignores_case_and_punctuation():
    assert tokenize("Methane (CH4),") == ["methane", "ch4"]


def test_ingest_is_repeatable_and_pages_start_at_1(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_DIR", str(tmp_path / "db"))
    pdf_path = tmp_path / "doc.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Global temperature rose.")
    pdf.save(pdf_path)

    store = open_vector_store(DeterministicFakeEmbedding(size=8))
    ingest.ingest([pdf_path], store)
    ingest.ingest([pdf_path], store)

    data = store.get()
    assert len(data["ids"]) == 1
    assert data["metadatas"][0]["page"] == 1
    assert data["metadatas"][0]["source"] == "doc.pdf"


@pytest.mark.parametrize(
    "raw", ["<think>\nlong thinking\n</think>\n1.1°C.", "long thinking </think>\n1.1°C.", "1.1°C."]
)
def test_reasoning_is_removed_from_the_answer(raw):
    chain = create_stuff_documents_chain(FakeListChatModel(responses=[raw]), PROMPT, output_parser=AnswerParser())
    assert chain.invoke({"input": "q", "context": [Document(page_content="c")]}) == "1.1°C."
