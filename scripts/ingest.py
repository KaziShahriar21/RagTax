"""
scripts/ingest.py
-----------------
Re-embeds all cases using dual embedding:
  English text → all-MiniLM-L6-v2
  Bengali text → BanglishBERT

IMPORTANT: This will delete the existing ChromaDB
and rebuild from scratch with dual embeddings.

Usage:
    python scripts/ingest.py
"""

import sys
import os
import shutil

sys.path.insert(0, os.path.join(
    os.path.dirname(__file__), "..", "backend"))

import pandas as pd

if __name__ == "__main__":
    BASE_DIR   = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__)))
    TRAIN_CSV  = os.path.join(
        BASE_DIR, "data", "processed", "train.csv")
    CHROMA_DIR = os.path.join(BASE_DIR, "data", "chroma_db")

    print("=" * 60)
    print("Building RAG Vector Database with Dual Embedding ...")
    print("  English text → all-MiniLM-L6-v2")
    print("  Bengali text → BanglishBERT")
    print("=" * 60)

    # ── Check train.csv ────────────────────────────────────────────
    if not os.path.exists(TRAIN_CSV):
        print("ERROR: train.csv not found.")
        sys.exit(1)

    # ── Delete old ChromaDB ────────────────────────────────────────
    if os.path.exists(CHROMA_DIR):
        print(f"\nDeleting old ChromaDB at {CHROMA_DIR} ...")
        shutil.rmtree(CHROMA_DIR)
        print("Old ChromaDB deleted.")

    # ── Load data ──────────────────────────────────────────────────
    df = pd.read_csv(TRAIN_CSV)
    print(f"\nLoaded {len(df)} cases from train.csv")

    # ── Build new index ────────────────────────────────────────────
    from rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    rag.ingest_dataframe(df)

    print(f"\nIngestion complete!")
    print(f"Total chunks stored: {rag.collection.count()}")
    print(f"\nNext step: python backend/main.py")