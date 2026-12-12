import os
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

# Import our database loader from the previous module
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from src.database.vector_store import load_existing_vector_store
from src.llm import PROMPT, get_llm

def build_rag_chain(vector_store):
    """
    Simple vector-only baseline (no hybrid search, no reranking).
    The real pipeline is in src/rag/pipeline.py.
    """
    question_answer_chain = create_stuff_documents_chain(get_llm(), PROMPT)
    
    # 4. Turn the vector store into a retriever
    # search_kwargs={"k": 3} means we only grab the top 3 chunks to save context window space
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    
    # 5. Combine them into the final RAG chain
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)
    
    return rag_chain


    


# --- Local Testing Block ---
if __name__ == "__main__":
    try:
        print("Loading Chroma Database...")
        db = load_existing_vector_store()
        
        print("Building RAG Chain...")
        chain = build_rag_chain(db)
        
        test_query = "What are the impacts of greenhouse gas emissions?"
        print(f"\nUser Query: {test_query}")
        print("Thinking...\n")
        
        # Execute the chain
        response = chain.invoke({"input": test_query})

        """    
            When you pass an {"input": query} to it, it automatically takes the query, 
            searches the vector store, grabs the top 3 chunks, 
            stuffs them into the prompt, and sends the whole package to the LLM.
            LLM will generate responce based on that.
            
        """
        
        print("--- FINAL ANSWER ---")
        print(response["answer"])
        print("--------------------")
        
        print("\n--- CITED SOURCES ---")
        for doc in response["context"]:
            print(f"- Page {doc.metadata.get('page', 'Unknown')}")
            
    except Exception as e:
        print(f"Failed during RAG execution: {e}")


    