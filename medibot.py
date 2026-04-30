"""
medibot.py
----------
Streamlit interface for the MediRAG medical chatbot.

Run:
    streamlit run medibot.py

Prerequisites:
    1. python download_data.py
    2. python create_memory_for_llm.py
"""

import os
import time
import streamlit as st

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


# ---- Cached pipeline construction -------------------------------------------
@st.cache_resource(show_spinner="Loading FLAN-T5 + FAISS…")
def get_qa_chain():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    db = FAISS.load_local(
        DB_FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
    pipe = pipeline(
        "text2text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=0.3,
    )
    llm = HuggingFacePipeline(pipeline=pipe)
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


# ---- UI ---------------------------------------------------------------------
st.set_page_config(
    page_title="MediRAG · AI Medical Chatbot",
    page_icon="⊕",
    layout="centered",
)

st.markdown(
    """
    <style>
    .main { background: #f6f3ec; }
    .stChatMessage { border-radius: 16px; }
    .badge {
        display: inline-block;
        padding: 2px 10px;
        background: #a8d8c7;
        color: #0d6e5a;
        border-radius: 6px;
        font-family: monospace;
        font-size: 11px;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("⊕ MediRAG")
st.caption(
    "Retrieval-Augmented Medical Chatbot · "
    "FLAN-T5 + FAISS + MiniLM Embeddings"
)

with st.expander("ℹ About this chatbot"):
    st.markdown(
        """
        **MediRAG** is a Phase 1 implementation of a Retrieval-Augmented
        Generation (RAG) medical chatbot. It answers queries by retrieving
        relevant context from the *Gale Encyclopedia of Medicine* and
        synthesizing a response using **google/flan-t5-base**.

        - **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`
        - **Vector store:** FAISS (top-k = 5)
        - **Generator:** `google/flan-t5-base`

        ⚠ For research and educational use only — not a substitute for
        professional medical advice.
        """
    )

# Sidebar — sample queries
with st.sidebar:
    st.header("Sample Queries")
    samples = [
        "What are the symptoms of malaria?",
        "What causes diabetes?",
        "How is dengue prevented?",
        "What are signs of heart disease?",
        "Treatment for hypertension?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state["pending_query"] = s

    st.divider()
    st.caption(
        "Built by Shaik Salma & Syed Muskan\n\n"
        "Under the guidance of\n"
        "Prof. E. Sreenivasa Reddy\n"
        "SCOPE · VIT-AP"
    )

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello — I'm MediRAG. Ask me about symptoms, causes, "
                "prevention, or treatment of common conditions and I'll "
                "answer using the indexed medical literature."
            ),
            "meta": None,
        }
    ]

# Render history
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("meta"):
            st.markdown(
                f"<span class='badge'>↳ {m['meta']['chunks']} chunks</span>"
                f"<span class='badge'>{m['meta']['latency']:.0f} ms</span>"
                f"<span class='badge'>FAISS · k={TOP_K}</span>",
                unsafe_allow_html=True,
            )

# Process pending query (from sidebar) or new input
prompt = st.chat_input("Ask a medical question…")
if "pending_query" in st.session_state:
    prompt = st.session_state.pop("pending_query")

if prompt:
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "meta": None}
    )
    with st.chat_message("user"):
        st.write(prompt)

    if not os.path.isdir(DB_FAISS_PATH):
        with st.chat_message("assistant"):
            st.error(
                "Vector store not found. Please run "
                "`python create_memory_for_llm.py` first."
            )
    else:
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and generating…"):
                qa_chain = get_qa_chain()
                t0 = time.time()
                result = qa_chain.invoke({"query": prompt})
                latency = (time.time() - t0) * 1000
                answer = result["result"].strip()
                n_sources = len(result["source_documents"])

            st.write(answer)
            st.markdown(
                f"<span class='badge'>↳ {n_sources} chunks</span>"
                f"<span class='badge'>{latency:.0f} ms</span>"
                f"<span class='badge'>FAISS · k={TOP_K}</span>",
                unsafe_allow_html=True,
            )

            with st.expander("View retrieved sources"):
                for i, doc in enumerate(result["source_documents"], 1):
                    st.markdown(f"**Chunk {i}** — page {doc.metadata.get('page', '?')}")
                    st.caption(doc.page_content[:500] + "…")

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "meta": {"chunks": n_sources, "latency": latency},
            })
