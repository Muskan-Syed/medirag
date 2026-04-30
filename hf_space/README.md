---
title: MediRAG Medical Chatbot
emoji: ⊕
colorFrom: green
colorTo: indigo
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
short_description: RAG medical chatbot · FAISS + FLAN-T5
---

# MediRAG · AI Medical Chatbot using RAG

A Retrieval-Augmented Generation (RAG) medical chatbot that answers clinical
questions grounded in the *Gale Encyclopedia of Medicine, Vol. 1*.

**Phase 1 · B.Tech Capstone · VIT-AP University**
- Shaik Salma (23BCE20344)
- Syed Muskan (23BCE7305)
- Guide: Prof. E. Sreenivasa Reddy, SCOPE

## How it works
1. PDF → chunks → MiniLM embeddings → FAISS index
2. User query → top-5 relevant chunks retrieved
3. FLAN-T5 synthesizes a grounded answer from the retrieved context

## Tech
| Layer | Component |
|---|---|
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector store | FAISS (top-k=5) |
| Generator | google/flan-t5-base |
| UI | Gradio 4 |

⚠ Educational use only. Not a substitute for medical advice.

## Links
- **GitHub:** https://github.com/YOUR-USERNAME/medical-chatbot-rag
- **Project website:** https://medirag-vitap.netlify.app
