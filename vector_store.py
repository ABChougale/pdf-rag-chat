"""
vector_store.py
----------------
Builds a FAISS vector index from document chunks using a local,
free HuggingFace embedding model (no API key/cost needed for this step).
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

_embeddings = None  # cached so the model loads only once per process


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        # all-MiniLM-L6-v2: small, fast, runs on CPU, good enough quality
        # for this use case. Free and local -> no API key required.
        _embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
    return _embeddings


def build_vectorstore(chunks):
    """
    Embeds each chunk into a vector and stores it in an in-memory FAISS index.
    FAISS does an approximate-nearest-neighbor search over these vectors
    at query time to find the chunks most relevant to a question.
    """
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore
