import os
import sys
import json
import pandas as pd
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage data sent out
from datasets import Dataset

# --- 1. MONKEY PATCH FOR RAGAS BUG (MUST BE ABSOLUTELY FIRST) ---
# This prevents the VertexAI crash before Ragas even loads.
import types
if "langchain_community.chat_models.vertexai" not in sys.modules:
    dummy_module = types.ModuleType("langchain_community.chat_models.vertexai")
    dummy_module.ChatVertexAI = type("ChatVertexAI", (object,), {})
    sys.modules["langchain_community.chat_models.vertexai"] = dummy_module
# -----------------------------------------------------------------

from ragas import evaluate
from ragas.metrics import faithfulness, context_precision
from ragas.run_config import RunConfig  # <-- This is the key to preventing timeouts

# Import Local Wrappers for our Judge
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

# Import our backend pipeline
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.rag.pipeline import build_pipeline
from src.llm import get_llm
from src.database.vector_store import get_embedding_model

def get_judge_llm():
    """JUDGE_PROVIDER=gemini uses Google's API; the default is the local Ollama model."""
    provider = os.getenv("JUDGE_PROVIDER", "ollama").lower()
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")):
            raise SystemExit("Set GOOGLE_API_KEY in .env to use the Gemini judge.")
        model = os.getenv("JUDGE_MODEL", "gemini-3.8-flash")
        print(f"   Judge: {model} (questions, answers and retrieved chunks are sent to Google)")
        return ChatGoogleGenerativeAI(model=model)

    print("   Judge: local Ollama model")
    return get_llm()


def load_golden_dataset(filepath: str):
    """Loads the manually verified Q&A pairs."""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def run_evaluation():
    judge = get_judge_llm()  # first, so a missing key fails before the slow part
    print("1. Initializing Local Backend Pipeline...")
    rag_chain = build_pipeline()
    
    dataset_path = os.path.join(os.path.dirname(__file__), "../../data/evaluation/golden_dataset.json")
    all_items = load_golden_dataset(dataset_path)
    golden_data = [item for item in all_items if item.get("answerable", True)]
    unanswerable = [item for item in all_items if not item.get("answerable", True)]

    refused = sum(
        "cannot answer" in rag_chain.invoke({"input": item["question"]})["answer"].lower()
        for item in unanswerable
    )
    print(f"   Correctly refused {refused}/{len(unanswerable)} out-of-document questions")

    # EVAL_LIMIT=5 gives a quick run on a slow machine
    golden_data = golden_data[: int(os.getenv("EVAL_LIMIT", len(golden_data)))]
    
    print(f"2. Processing {len(golden_data)} test cases via Local Ollama...")
    data_samples = {
        "question": [],
        "answer": [],
        "contexts": [],
        "ground_truth": []
    }
    
    for item in golden_data:
        question = item["question"]
        print(f"   Asking: '{question}'")
        
        response = rag_chain.invoke({"input": question})
        retrieved_contexts = [doc.page_content for doc in response["context"]]
        
        data_samples["question"].append(question)
        data_samples["answer"].append(response["answer"])
        data_samples["contexts"].append(retrieved_contexts)
        data_samples["ground_truth"].append(item["ground_truth"])
        
    eval_dataset = Dataset.from_dict(data_samples)
    
    print("\n3. Initializing Ragas Judge...")
    # The judge is chosen by JUDGE_PROVIDER; embeddings stay local
    judge_llm = LangchainLLMWrapper(judge)
    judge_embeddings = LangchainEmbeddingsWrapper(get_embedding_model())
    
    print("4. Running Ragas Evaluation (Sequential processing, this will take a few minutes)...")
    
    # --- The Hardware Fix ---
    # max_workers=1 forces Ragas to process one question at a time so Ollama doesn't crash.
    # timeout=600 gives Ollama a full 10 minutes per question if needed.
    local_config = RunConfig(timeout=600, max_workers=1)
    
    results = evaluate(
        dataset=eval_dataset,
        metrics=[faithfulness, context_precision],
        llm=judge_llm,
        embeddings=judge_embeddings,
        run_config=local_config
    )
    
    print("\n--- EVALUATION RESULTS ---")
    df = results.to_pandas()
    # Newer ragas versions call the question column "user_input"
    columns = [c for c in ("user_input", "faithfulness", "context_precision") if c in df.columns]
    print(df[columns].to_string())
    df.to_csv("evaluation_results.csv", index=False)
    print("Saved to evaluation_results.csv")
    print("\n--- AGGREGATE SCORES ---")
    print(results)

if __name__ == "__main__":
    run_evaluation()