"""
create_memory_for_llm.py
------------------------
Stage 1 of the MediRAG pipeline.

This script implements the data ingestion stages described in
Phase 1 §1.1–§1.4 of the project report:

    1. Load medical PDFs from ./data
    2. Split into overlapping chunks (RecursiveCharacterTextSplitter)
    3. Embed chunks with sentence-transformers/all-MiniLM-L6-v2
    4. Persist embeddings to a local FAISS vector store

Run once before launching the chatbot. Re-run if the corpus changes.
"""

import os
import sys
import time

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ---- Configuration ----------------------------------------------------------
DATA_PATH = "data/"
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
# -----------------------------------------------------------------------------


def load_pdf_files(data_path: str):
    """Load every PDF in `data_path` using PyPDFLoader."""
    print(f"\n[1/4] Loading PDFs from '{data_path}'…")
    loader = DirectoryLoader(
        data_path,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    documents = loader.load()
    print(f"      → loaded {len(documents)} pages across all PDFs")
    return documents


def create_chunks(documents):
    """Split documents into 500-char chunks with 50-char overlap."""
    print(f"\n[2/4] Chunking text "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})…")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    print(f"      → produced {len(chunks)} chunks")
    return chunks


def get_embedding_model():
    """Return the MiniLM embedding model (384-dim, CPU-friendly)."""
    print(f"\n[3/4] Initializing embedding model '{EMBEDDING_MODEL}'…")
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def build_vectorstore(chunks, embedding_model, save_path: str):
    """Embed chunks and persist as a FAISS index."""
    print(f"\n[4/4] Building FAISS vector store at '{save_path}'…")
    t0 = time.time()
    db = FAISS.from_documents(chunks, embedding_model)
    db.save_local(save_path)
    elapsed = time.time() - t0
    print(f"      → vector store written in {elapsed:.1f}s")
    return db


def main():
    if not os.path.isdir(DATA_PATH) or not any(
        f.endswith(".pdf") for f in os.listdir(DATA_PATH)
    ):
        print(f"\n✗ No PDF files found in '{DATA_PATH}'.")
        print("  Run `python download_data.py` first to fetch the dataset.\n")
        sys.exit(1)

    documents = load_pdf_files(DATA_PATH)
    chunks = create_chunks(documents)
    embedding_model = get_embedding_model()
    build_vectorstore(chunks, embedding_model, DB_FAISS_PATH)

    print("\n✓ Memory created successfully.")
    print(f"  → next step: `python connect_memory_with_llm.py` "
          f"or `streamlit run medibot.py`\n")


if __name__ == "__main__":
    main()
