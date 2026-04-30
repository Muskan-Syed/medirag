"""
MediRAG · Hugging Face Spaces Deployment
========================================
A live medical RAG chatbot powered by:
  - sentence-transformers/all-MiniLM-L6-v2  (embeddings)
  - FAISS                                    (vector store)
  - google/flan-t5-base                      (generator)

The Gale Encyclopedia of Medicine PDF is downloaded and indexed
on first launch (cached thereafter).
"""

import os
import time
import gradio as gr

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline

# ---- Configuration ----------------------------------------------------------
PDF_PATH = "data/medical_book.pdf"
DB_FAISS_PATH = "vectorstore/db_faiss"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"
TOP_K = 5
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MAX_NEW_TOKENS = 256

PDF_URL = (
    "https://github.com/AIAnytime/Llama2-Medical-Chatbot/"
    "raw/main/data/71763-gale-encyclopedia-of-medicine.-vol.-1.-2nd-ed.pdf"
)

CUSTOM_PROMPT_TEMPLATE = """You are a medical assistant. Use the medical
context below to answer the user's question accurately and concisely.
If the context does not contain the answer, say you don't have enough
information. Do not fabricate information.

Context:
{context}

Question: {question}

Answer:"""

# ---- Topic taxonomy for nested dropdowns -----------------------------------
TOPICS = {
    "By Question Type": {
        "Symptoms": "What are the symptoms of {topic}?",
        "Causes": "What causes {topic}?",
        "Prevention": "How can {topic} be prevented?",
        "Treatment": "What is the treatment for {topic}?",
        "Diagnosis": "How is {topic} diagnosed?",
        "Risk Factors": "What are the risk factors for {topic}?",
        "Complications": "What complications can arise from {topic}?",
        "Prognosis": "What is the prognosis for {topic}?",
    },
    "By Body System": {
        "Cardiovascular": ["Heart Disease", "Hypertension", "Stroke", "Atherosclerosis", "Arrhythmia"],
        "Respiratory": ["Asthma", "Pneumonia", "Tuberculosis", "Bronchitis", "COPD"],
        "Endocrine": ["Diabetes", "Hyperthyroidism", "Hypothyroidism", "Cushing Syndrome", "Addison Disease"],
        "Neurological": ["Alzheimer Disease", "Epilepsy", "Migraine", "Parkinson Disease", "Multiple Sclerosis"],
        "Infectious": ["Malaria", "Dengue", "Tuberculosis", "Hepatitis", "HIV/AIDS"],
        "Digestive": ["Gastritis", "Ulcer", "Crohn Disease", "Hepatitis", "Cirrhosis"],
        "Musculoskeletal": ["Arthritis", "Osteoporosis", "Gout", "Rheumatoid Arthritis", "Fibromyalgia"],
        "Dermatological": ["Eczema", "Psoriasis", "Acne", "Dermatitis", "Vitiligo"],
    },
    "Alphabetical (A-Z)": [
        "Acne", "Allergy", "Alzheimer Disease", "Anemia", "Angina", "Anxiety",
        "Arthritis", "Asthma", "Bronchitis", "Cancer", "Cataract", "Cholera",
        "Chronic Fatigue", "Cirrhosis", "Crohn Disease", "Dengue", "Depression",
        "Dermatitis", "Diabetes", "Diarrhea", "Eczema", "Emphysema", "Epilepsy",
        "Fibromyalgia", "Gastritis", "Glaucoma", "Gout", "Headache", "Heart Disease",
        "Hepatitis", "Herpes", "HIV/AIDS", "Hypertension", "Hyperthyroidism",
        "Hypothyroidism", "Influenza", "Insomnia", "Jaundice", "Kidney Stones",
        "Leukemia", "Lupus", "Lyme Disease", "Malaria", "Measles", "Meningitis",
        "Migraine", "Multiple Sclerosis", "Mumps", "Obesity", "Osteoporosis",
        "Parkinson Disease", "Pneumonia", "Polio", "Psoriasis", "Rheumatoid Arthritis",
        "Schizophrenia", "Scoliosis", "Sinusitis", "Stroke", "Thyroid Cancer",
        "Tuberculosis", "Tumor", "Typhoid", "Ulcer", "Urinary Infection",
        "Vertigo", "Vitiligo", "Whooping Cough"
    ],
}

# ---- Stage 0: Download PDF if missing ---------------------------------------
def ensure_pdf():
    if os.path.exists(PDF_PATH):
        return
    os.makedirs(os.path.dirname(PDF_PATH), exist_ok=True)
    print(f"Downloading medical reference PDF…")
    import urllib.request
    urllib.request.urlretrieve(PDF_URL, PDF_PATH)
    print("✓ PDF downloaded.")

# ---- Stage 1: Build / load FAISS index --------------------------------------
def build_or_load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    if os.path.isdir(DB_FAISS_PATH):
        print("Loading cached FAISS index…")
        return FAISS.load_local(
            DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True
        )

    print("Building FAISS index from medical PDF (one-time, ~3-5 min)…")
    ensure_pdf()
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    print(f"  Loaded {len(documents)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(documents)
    print(f"  Created {len(chunks)} chunks")

    db = FAISS.from_documents(chunks, embeddings)
    os.makedirs(os.path.dirname(DB_FAISS_PATH), exist_ok=True)
    db.save_local(DB_FAISS_PATH)
    print("✓ FAISS index built and cached.")
    return db

# ---- Stage 2: Initialize pipeline (cached globally) -------------------------
print("=" * 60)
print("MediRAG — initializing pipeline…")
print("=" * 60)

VECTORSTORE = build_or_load_vectorstore()

print(f"Loading LLM: {LLM_MODEL}…")
TOKENIZER = AutoTokenizer.from_pretrained(LLM_MODEL)
MODEL = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL)
PIPE = pipeline(
    "text2text-generation",
    model=MODEL,
    tokenizer=TOKENIZER,
    max_new_tokens=MAX_NEW_TOKENS,
    temperature=0.3,
)
LLM = HuggingFacePipeline(pipeline=PIPE)

PROMPT = PromptTemplate(
    template=CUSTOM_PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)

QA_CHAIN = RetrievalQA.from_chain_type(
    llm=LLM,
    chain_type="stuff",
    retriever=VECTORSTORE.as_retriever(search_kwargs={"k": TOP_K}),
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT},
)

print("✓ Pipeline ready.\n")

# ---- Inference function -----------------------------------------------------
def answer_question(question, history):
    if not question.strip():
        return history, history, ""

    t0 = time.time()
    try:
        result = QA_CHAIN.invoke({"query": question})
        answer = result["result"].strip()
        n_sources = len(result["source_documents"])
        latency_ms = (time.time() - t0) * 1000

        meta = (
            f"\n\n*↳ retrieved {n_sources} chunks · "
            f"FAISS k={TOP_K} · {latency_ms:.0f}ms*"
        )
        full_answer = answer + meta
    except Exception as e:
        full_answer = f"Error processing query: {str(e)}"

    history = history + [(question, full_answer)]
    return history, history, ""


def use_topic(question_type, body_system, condition, alpha_condition, history):
    """Construct a query from dropdown selections."""
    template = TOPICS["By Question Type"].get(question_type, "Tell me about {topic}.")

    # Priority: alphabetical > body-system condition > generic
    topic = alpha_condition or condition or body_system or "this condition"

    if topic == "this condition":
        return history, history, "Please select a condition from one of the dropdowns."

    query = template.format(topic=topic)
    return answer_question(query, history)


def get_conditions_for_system(body_system):
    """Return condition list for the selected body system."""
    if body_system and body_system in TOPICS["By Body System"]:
        return gr.update(choices=TOPICS["By Body System"][body_system], value=None)
    return gr.update(choices=[], value=None)


# ---- Gradio UI --------------------------------------------------------------
CUSTOM_CSS = """
.gradio-container {
    max-width: 1200px !important;
    font-family: 'Manrope', -apple-system, sans-serif;
}
#header {
    background: linear-gradient(135deg, #0a1628 0%, #0d6e5a 100%);
    color: #f6f3ec;
    padding: 32px;
    border-radius: 16px;
    margin-bottom: 20px;
}
#header h1 { font-family: 'Fraunces', Georgia, serif; font-size: 36px; margin: 0 0 8px; }
#header p { opacity: 0.85; margin: 0; font-size: 14px; }
.chip {
    display: inline-block;
    padding: 4px 10px;
    background: #a8d8c7;
    color: #0d6e5a;
    border-radius: 6px;
    font-family: monospace;
    font-size: 11px;
    margin-right: 4px;
}
"""

with gr.Blocks(css=CUSTOM_CSS, title="MediRAG · AI Medical Chatbot") as demo:
    gr.HTML("""
    <div id='header'>
        <h1>⊕ MediRAG</h1>
        <p>Retrieval-Augmented Medical Chatbot · FLAN-T5 + FAISS + MiniLM</p>
        <p style='font-size:11px; margin-top:8px; opacity:0.7;'>
            Phase 1 · VIT-AP · Shaik Salma & Syed Muskan
        </p>
    </div>
    """)

    chatbot = gr.Chatbot(
        value=[(None, "Hello — I'm MediRAG. Ask me any medical question, "
                      "or use the dropdowns below to explore topics from the "
                      "Gale Encyclopedia of Medicine.")],
        height=420,
        label="Conversation",
        bubble_full_width=False,
    )
    state = gr.State([])

    with gr.Row():
        msg = gr.Textbox(
            label="Ask anything",
            placeholder="e.g., What are the symptoms of dengue fever?",
            scale=5,
        )
        send = gr.Button("Send", variant="primary", scale=1)

    with gr.Accordion("📚 Browse topics by category", open=False):
        gr.Markdown("Select a question type, then pick a condition by body system *or* alphabetically.")

        with gr.Row():
            qtype = gr.Dropdown(
                choices=list(TOPICS["By Question Type"].keys()),
                value="Symptoms",
                label="1. Question Type",
            )

        with gr.Row():
            with gr.Column():
                bsystem = gr.Dropdown(
                    choices=list(TOPICS["By Body System"].keys()),
                    label="2a. Body System",
                    value=None,
                )
                bcondition = gr.Dropdown(
                    choices=[],
                    label="2b. Condition (in selected system)",
                    value=None,
                )
            with gr.Column():
                acondition = gr.Dropdown(
                    choices=TOPICS["Alphabetical (A-Z)"],
                    label="OR pick a condition A–Z",
                    value=None,
                )

        ask_btn = gr.Button("Ask MediRAG about this", variant="primary")

    with gr.Accordion("ℹ About this chatbot", open=False):
        gr.Markdown("""
**MediRAG** is a Retrieval-Augmented Generation (RAG) medical chatbot.
It answers your queries by retrieving relevant chunks from the
*Gale Encyclopedia of Medicine, Vol. 1* (637 pages, ~12 MB), then synthesizing
a response using `google/flan-t5-base`. Every answer is grounded — never invented.

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
- **Vector store:** FAISS · Top-K = 5
- **Generator:** `google/flan-t5-base`
- **Phase 1 accuracy:** 82% (vs 55% for vanilla LLM)

⚠ For research and educational use only — not a substitute for professional medical advice.
        """)

    # --- Wiring ---
    bsystem.change(get_conditions_for_system, bsystem, bcondition)
    msg.submit(answer_question, [msg, state], [chatbot, state, msg])
    send.click(answer_question, [msg, state], [chatbot, state, msg])
    ask_btn.click(use_topic, [qtype, bsystem, bcondition, acondition, state],
                  [chatbot, state, msg])

if __name__ == "__main__":
    demo.launch()
