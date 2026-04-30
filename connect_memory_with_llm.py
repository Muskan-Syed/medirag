"""
connect_memory_with_llm.py
--------------------------
Stage 2 of the MediRAG pipeline.

Implements §1.5–§1.6 of the Phase 1 report:
    - Loads google/flan-t5-base via HuggingFace Transformers
    - Wires it to the FAISS vector store as a RetrievalQA chain
    - Exposes a simple CLI for testing the chatbot

Sample queries (matching Phase 1 §3.4):
    > What are the symptoms of malaria?
    > What causes diabetes?
    > How is dengue prevented?
"""

import os
import sys
import time

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ---- Configuration ----------------------------------------------------------
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"
TOP_K = 5
MAX_NEW_TOKENS = 256
# -----------------------------------------------------------------------------

CUSTOM_PROMPT_TEMPLATE = """Use the medical context below to answer the
user's question concisely and accurately. If the context does not contain
the answer, say "I don't have enough information to answer that." Do not
fabricate information.

Context:
{context}

Question: {question}

Answer:"""


def load_llm():
    """Load FLAN-T5-base as a HuggingFace pipeline wrapped for LangChain."""
    print(f"  • Loading LLM: {LLM_MODEL}…")
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.3,
    )
    return HuggingFacePipeline(pipeline=pipe)


def load_vectorstore():
    """Load the persisted FAISS index built by create_memory_for_llm.py."""
    print(f"  • Loading FAISS index from '{DB_FAISS_PATH}'…")
    if not os.path.isdir(DB_FAISS_PATH):
        print(f"\n✗ FAISS index not found at '{DB_FAISS_PATH}'.")
        print("  Run `python create_memory_for_llm.py` first.\n")
        sys.exit(1)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )


def build_qa_chain():
    """Compose RetrievalQA chain: retriever + custom prompt + FLAN-T5."""
    db = load_vectorstore()
    llm = load_llm()
    prompt = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever(search_kwargs={"k": TOP_K}),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )


def medical_chatbot(qa_chain, question: str) -> dict:
    """Run a single query and return answer + source documents + latency."""
    t0 = time.time()
    result = qa_chain.invoke({"query": question})
    elapsed_ms = (time.time() - t0) * 1000
    return {
        "answer": result["result"].strip(),
        "sources": result["source_documents"],
        "latency_ms": elapsed_ms,
    }


def main():
    print("\n=== MediRAG · CLI ===\n")
    print("Initializing pipeline…")
    qa_chain = build_qa_chain()
    print("\n✓ Ready. Type a medical question (or 'exit' to quit).\n")

    while True:
        try:
            q = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break

        out = medical_chatbot(qa_chain, q)
        print(f"\nMediRAG: {out['answer']}")
        print(f"  └─ retrieved {len(out['sources'])} chunks "
              f"in {out['latency_ms']:.0f} ms\n")


if __name__ == "__main__":
    main()
