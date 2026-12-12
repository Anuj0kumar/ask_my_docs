import streamlit as st
import os
import sys

# Ensure Python can find our src modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.rag.pipeline import build_pipeline, format_sources

# --- 1. UI Configuration ---
st.set_page_config(page_title="Ask My Docs", page_icon="🌍", layout="centered")
st.title("🌍 Ask My Docs: Climate Policy")
st.markdown("Ask questions about the IPCC Synthesis Report. Answers are strictly cited.")

# --- 2. Application State Management ---
# @st.cache_resource loads the models and DB once, not on every click.
@st.cache_resource
def initialize_backend():
    return build_pipeline()

# Load the backend into Streamlit's memory
try:
    rag_chain = initialize_backend()
except Exception as e:
    st.error(f"Backend failed to load. Did you run `python -m src.ingest`? Error: {e}")
    st.stop()

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 3. UI Render Loop ---
# Display previous chat messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle new user input
if user_query := st.chat_input("Ask a question about the climate report..."):
    # Add user message to UI and state
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and analyzing..."):
            response = rag_chain.invoke({"input": user_query})
            answer = response["answer"]
            
            # Format the citations
            citations = "\n\n**Sources:**\n"
            for src in format_sources(response["context"]):
                citations += f"- {src['source']}, PDF page {src['page']}\n"
            
            full_response = answer + citations
            st.markdown(full_response)
            
    # Save AI response to state
    st.session_state.messages.append({"role": "assistant", "content": full_response})