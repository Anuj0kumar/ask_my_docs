"""LLM and prompt, shared by every RAG chain."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from src import config

SYSTEM_PROMPT = (
    "You are a precise environmental policy assistant. "
    "Use ONLY the retrieved context to answer the question. Do not use outside knowledge. "
    "Reply with the answer only, in 1 to 3 short sentences. "
    "Do not describe your reasoning and do not mention the context. "
    "If the answer is not in the context, say "
    "'I cannot answer this based on the provided documents.'\n\n"
    "Context:\n{context}"
)

PROMPT = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{input}")])


def get_llm():
    """temperature=0 keeps answers factual and repeatable."""
    # reasoning=False stops "thinking" models such as qwen3 from reasoning at length before answering
    return ChatOllama(
        model=config.LLM_MODEL,
        temperature=0,
        reasoning=False,
        base_url=config.OLLAMA_BASE_URL,
    )


class AnswerParser(StrOutputParser):
    """Removes reasoning that some models write into the answer, ending with </think>."""

    def parse(self, text):
        return text.split("</think>")[-1].strip()
