"""
pdf_processor.py
----------------
Handles loading a PDF and splitting it into overlapping text chunks
that are small enough to embed and retrieve accurately.
"""

import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_and_split_pdf(uploaded_file, chunk_size: int = 1000, chunk_overlap: int = 150):
    """
    Takes a Streamlit UploadedFile, saves it temporarily, extracts text
    page-by-page, and splits it into overlapping chunks for embedding.

    chunk_size / chunk_overlap matter a lot in interviews:
    - Too large -> irrelevant text gets pulled into context, answers get vague.
    - Too small -> context gets fragmented, answers miss information that
      spans chunk boundaries.
    - Overlap preserves continuity across chunk boundaries.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    try:
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()  # one Document per page, with page metadata

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)
        return chunks
    finally:
        os.remove(tmp_path)
