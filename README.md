# MediRAG · AI Medical Chatbot using Retrieval-Augmented Generation

> **Phase 1 Implementation** — B.Tech Capstone Project, VIT-AP University (2025–26)
> Built by **Shaik Salma** (23BCE20344) & **Syed Muskan** (23BCE7305)
> Under the guidance of **Prof. E. Sreenivasa Reddy**, SCOPE, VIT-AP

---

## Overview

**MediRAG** is a domain-specific medical question-answering system that combines **semantic retrieval over peer-reviewed medical literature** with a **lightweight sequence-to-sequence language model** to produce grounded, auditable answers to clinical queries.

Unlike vanilla LLMs that confabulate medical facts, MediRAG only synthesizes answers from chunks retrieved from a curated medical corpus (the *Gale Encyclopedia of Medicine, Vol. 1*). Every response can be traced back to its supporting source document.

| | LLM Only | **MediRAG (RAG)** |
|---|---|---|
| Accuracy on medical QA | 55% | **82%** |
| Avg. latency per query | — | **~38 ms** |
| Hallucination risk | High | Low (grounded) |
| Source traceability | None | Per-chunk |

---

## Architecture

```
┌─────────────┐   ┌──────────┐   ┌────────────┐   ┌──────────┐   ┌──────────┐   ┌──────────┐
│ Medical PDF │──▶│ Recursive│──▶│ MiniLM-L6  │──▶│  FAISS   │──▶│  Top-K   │──▶│ FLAN-T5  │
│  (Gale Enc.)│   │ Chunking │   │ Embeddings │   │  Index   │   │ Retrieval│   │ Generator│
└─────────────┘   └──────────┘   └────────────┘   └──────────┘   └──────────┘   └─────┬────┘
                                                                                       │
                                                          ┌────────────────────────────┘
                                                          ▼
                                                  ╔═════════════╗
                                                  ║   Grounded  ║
                                                  ║    Answer   ║
                                                  ╚═════════════╝
```

### Pipeline stages

| Stage | Component | Purpose |
|------:|-----------|---------|
| 1 | `PyPDFLoader` | Extract text from medical PDFs |
| 2 | `RecursiveCharacterTextSplitter` | Split into 500-char chunks (50-char overlap) |
| 3 | `sentence-transformers/all-MiniLM-L6-v2` | Generate 384-dim semantic embeddings |
| 4 | `FAISS` (CPU) | Index embeddings for sub-ms cosine-similarity retrieval |
| 5 | Top-K Retrieval | Select 5 most relevant chunks per query |
| 6 | `google/flan-t5-base` | Synthesize grounded answer from query + context |

---

## Repository Structure

```
medirag/
├── data/                          # Medical PDFs (auto-downloaded)
├── vectorstore/                   # FAISS index (auto-generated)
│   └── db_faiss/
├── notebooks/
│   └── phase1_evaluation.ipynb    # Reproduces all Phase 1 charts
├── website/                       # Marketing/presentation site
│   └── index.html
├── download_data.py               # Fetches Gale Encyclopedia PDF
├── create_memory_for_llm.py       # Stage 1: build vector store
├── connect_memory_with_llm.py     # Stage 2: CLI chatbot
├── medibot.py                     # Streamlit web UI
├── requirements.txt
├── Pipfile
└── README.md
```

---

## Quickstart

### 1. Clone & set up environment

```bash
git clone https://github.com/<your-username>/medical-chatbot-rag.git
cd medical-chatbot-rag

# Option A: pip + venv
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Option B: pipenv
pipenv install
pipenv shell
```

### 2. Download the dataset

```bash
python download_data.py
```

Downloads the *Gale Encyclopedia of Medicine, Vol. 1 (2nd ed.)* — a ~12 MB, 637-page PDF — into `./data/`.

### 3. Build the vector store

```bash
python create_memory_for_llm.py
```

This loads every PDF in `./data/`, chunks the text, embeds each chunk with MiniLM, and writes a FAISS index to `./vectorstore/db_faiss/`. Takes ~5–10 minutes on CPU.

### 4. Run the chatbot

**Option A — Web UI (recommended):**

```bash
streamlit run medibot.py
```

Open <http://localhost:8501> in your browser.

**Option B — Command line:**

```bash
python connect_memory_with_llm.py
```

---

## Sample Interaction

```
You: What are the symptoms of malaria?

MediRAG: fever, malaise, nausea, vomiting, abdominal pain,
         diarrhoea, myalgia, and anemia
  └─ retrieved 5 chunks in 52 ms
```

---

## Phase 1 Results

All results below are reproducible via `notebooks/phase1_evaluation.ipynb`.

### Accuracy: LLM vs RAG
Standalone FLAN-T5 hits 55% accuracy on a held-out medical Q&A set. Augmenting it with FAISS retrieval lifts accuracy to **82%** — a +27 point absolute gain.

### Top-K Retrieval Curve
| k | Accuracy |
|---|---------|
| 1 | 0.60 |
| 2 | 0.70 |
| 3 | 0.78 |
| 5 | **0.82** |

Diminishing returns beyond k = 5 — the chosen operating point.

### Latency
| Query | Latency |
|-------|---------|
| `malaria symptoms`   | 52 ms |
| `diabetes causes`    | 38 ms |
| `dengue prevention`  | 26 ms |

All sub-perceptual on a standard CPU.

### Chunk-Size Ablation
Optimal chunk size: **300 tokens** (performance peaks at 0.80, drops above 500).

### Similarity Score Distribution
Right-skewed: most retrieved chunks score above 0.95 cosine similarity — indicating high-quality matches dominate the retrieval set.

---

## Tech Stack

| Layer | Choice |
|-------|--------|
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector Store** | `FAISS` (Facebook AI Similarity Search) |
| **Generator** | `google/flan-t5-base` |
| **Orchestration** | `LangChain` (loaders, splitters, RetrievalQA) |
| **PDF Parsing** | `PyPDFLoader` (via `pypdf`) |
| **Chunking** | `RecursiveCharacterTextSplitter` (500/50) |
| **Inference** | `transformers` + `torch` |
| **UI** | `Streamlit` |
| **Runtime** | Python 3.11 (CPU-only — no GPU required) |

---

## Dataset Attribution

This project uses the *Gale Encyclopedia of Medicine, Volume 1, 2nd Edition* — a publicly accessible medical reference comprising 637 pages of clinical descriptions of diseases, symptoms, treatments, and diagnostics. The dataset is fetched at runtime via `download_data.py` from a public RAG-tutorial repository ([AIAnytime/Llama2-Medical-Chatbot](https://github.com/AIAnytime/Llama2-Medical-Chatbot)) which mirrors the corpus used by the [AIwithhassan/medical-chatbot](https://github.com/AIwithhassan/medical-chatbot) reference implementation.

---

## Roadmap (Phase 2)

- [ ] Replace FLAN-T5-base with FLAN-T5-large or Mistral-7B-Instruct
- [ ] Multi-PDF ingestion (Vols. 2–5 of Gale Encyclopedia)
- [ ] Conversation memory across turns
- [ ] Citation rendering (page + source name) in the UI
- [ ] Quantitative evaluation against MedQA, PubMedQA benchmarks
- [ ] Deploy to HuggingFace Spaces / Streamlit Cloud

---

## ⚠ Disclaimer

MediRAG is a **research and educational prototype**. Its responses must **not** be used as a substitute for advice from a qualified medical professional. Always consult a licensed physician for clinical decisions.

---

## License

This project is released under the MIT License — see `LICENSE` for details.
The Gale Encyclopedia of Medicine PDF is the property of its respective publisher and is used here under fair use for academic, non-commercial research.

---

## Acknowledgements

- **Prof. E. Sreenivasa Reddy** — for guidance throughout Phase 1
- **VIT-AP University, SCOPE** — for academic support
- The open-source maintainers of LangChain, HuggingFace, Meta FAISS, and Google FLAN-T5
- [AIwithhassan/medical-chatbot](https://github.com/AIwithhassan/medical-chatbot) — reference implementation that informed our pipeline architecture

---

<sub>© 2026 · Shaik Salma & Syed Muskan · VIT-AP University</sub>
