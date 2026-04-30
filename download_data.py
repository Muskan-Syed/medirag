"""
download_data.py
----------------
Downloads the Gale Encyclopedia of Medicine, Volume 1 (2nd Edition)
PDF dataset used for the MediRAG medical chatbot. The PDF is sourced
from a public RAG-tutorial repository (AIAnytime/Llama2-Medical-Chatbot)
which mirrors the same corpus referenced by AIwithhassan/medical-chatbot.

Usage:
    python download_data.py
"""

import os
import sys
import urllib.request

DATA_DIR = "data"
PDF_NAME = "gale_encyclopedia_of_medicine_vol1.pdf"
PDF_URL = (
    "https://github.com/AIAnytime/Llama2-Medical-Chatbot/"
    "raw/main/data/71763-gale-encyclopedia-of-medicine.-vol.-1.-2nd-ed.pdf"
)


def progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 / total_size)
        mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  ↓ {mb:6.2f} / {total_mb:6.2f} MB  ({pct:5.1f}%)")
        sys.stdout.flush()


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, PDF_NAME)

    if os.path.exists(out_path):
        size_mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"✓ Dataset already exists: {out_path}  ({size_mb:.1f} MB)")
        return

    print("Downloading Gale Encyclopedia of Medicine, Vol. 1 (2nd ed.)")
    print(f"  source: {PDF_URL}")
    print(f"  target: {out_path}")
    try:
        urllib.request.urlretrieve(PDF_URL, out_path, reporthook=progress)
        print("\n✓ Download complete.")
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        print("\n  Manual fallback:")
        print(f"  1. Download the PDF from: {PDF_URL}")
        print(f"  2. Save it as: {out_path}")
        sys.exit(1)


if __name__ == "__main__":
    main()
