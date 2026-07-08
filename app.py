"""
app.py
------
Streamlit UI for the AI PDF Chat Assistant (RAG).

Flow:
1. User uploads a PDF and provides a (free) Groq API key.
2. PDF is loaded, chunked, and embedded into a FAISS vector store.
3. User asks questions in a chat interface.
4. The retriever pulls the most relevant chunks; the LLM answers
   using ONLY those chunks, with sources shown for transparency.
"""

import os
import streamlit as st
from dotenv import load_dotenv

from pdf_processor import load_and_split_pdf
from vector_store import build_vectorstore
from rag_chain import build_qa_chain

load_dotenv()

st.set_page_config(page_title="AI PDF Chat Assistant", page_icon="📄", layout="wide")

st.title("📄 AI PDF Chat Assistant (RAG)")
st.caption("Upload a PDF and ask questions in natural language — answers are grounded only in your document.")

# ---------------- Sidebar: setup ----------------
with st.sidebar:
    st.header("⚙️ Setup")

    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Free key from console.groq.com/keys — used to run the LLM.",
    )
    st.markdown("[Get a free Groq API key](https://console.groq.com/keys)")

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
    process_btn = st.button("🔍 Process Document", type="primary", use_container_width=True)

    st.divider()
    if st.button("🗑️ Clear Chat / Start Over", use_container_width=True):
        st.session_state.pop("chat_history", None)
        st.session_state.pop("qa_chain", None)
        st.rerun()

    with st.expander("ℹ️ How it works"):
        st.markdown(
            """
            1. **Chunking** – the PDF is split into ~1000-character overlapping chunks.
            2. **Embedding** – each chunk is converted into a vector using a local
               HuggingFace model (`all-MiniLM-L6-v2`).
            3. **Retrieval** – on each question, the 4 most similar chunks are
               fetched from a FAISS vector index.
            4. **Generation** – an LLM (Llama 3 via Groq) answers using *only*
               those retrieved chunks.
            """
        )

# ---------------- Session state ----------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------- Document processing ----------------
if process_btn:
    if not api_key_input:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not uploaded_file:
        st.error("Please upload a PDF file.")
    else:
        with st.spinner("Reading and indexing your PDF... this can take a few seconds."):
            chunks = load_and_split_pdf(uploaded_file)
            vectorstore = build_vectorstore(chunks)
            st.session_state.qa_chain = build_qa_chain(vectorstore, api_key_input)
            st.session_state.chat_history = []
            st.session_state.doc_name = uploaded_file.name
        st.success(f"'{uploaded_file.name}' processed into {len(chunks)} chunks. Ask away below!")

if "doc_name" in st.session_state:
    st.info(f"📄 Currently loaded: **{st.session_state.doc_name}**")

# ---------------- Chat history render ----------------
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("View sources"):
                for s in msg["sources"]:
                    st.markdown(f"**Page {s['page']}:** {s['content']}")

# ---------------- Chat input ----------------
question = st.chat_input("Ask a question about the document...")

if question:
    if "qa_chain" not in st.session_state:
        st.error("Please upload and process a PDF first (see sidebar).")
    else:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.qa_chain.invoke({"question": question})
                answer = result["answer"]
                sources = [
                    {
                        "page": d.metadata.get("page", "?"),
                        "content": d.page_content[:250] + "...",
                    }
                    for d in result.get("source_documents", [])
                ]
                st.markdown(answer)
                if sources:
                    with st.expander("View sources"):
                        for s in sources:
                            st.markdown(f"**Page {s['page']}:** {s['content']}")

        st.session_state.chat_history.append(
            {"role": "assistant", "content": answer, "sources": sources}
        )
