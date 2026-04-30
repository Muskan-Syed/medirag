# About the medical_book.pdf

The medical knowledge base for MediRAG is the **Gale Encyclopedia of Medicine, Volume 1** — approximately 12 MB and 637 pages.

This file is **NOT bundled** in this ZIP for two reasons:

1. The encyclopedia is a copyrighted reference work redistributed by the open-source community for academic research only. Bundling it directly into a public repository inherits the original's licensing constraints.

2. The reference implementation (`AIwithhassan/medical-chatbot`) follows the same pattern: download via script, do not commit binary.

## How to fetch it (one command)

```bash
cd medirag-repo
python download_data.py
```

This downloads the PDF from a public mirror and places it at `data/medical_book.pdf`. After this, every other script in the repo just works.

The Hugging Face Space deployment (`hf_space/app.py`) handles this automatically on its first launch — you do not need to commit the PDF to the Space either.

## Verifying after download

```bash
ls -la data/
# Should show:
#   medical_book.pdf  ~12 MB
```
