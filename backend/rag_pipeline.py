"""
rag_pipeline.py
---------------
Builds and queries the RAG pipeline using dual embeddings:
  - all-MiniLM-L6-v2    : for English text chunks
  - BanglishBERT         : for Bengali/mixed text chunks

This ensures both English legal terminology and Bengali
words are properly captured in the vector database.
"""

import os
import gc
import numpy as np
import chromadb
import torch
from chromadb.config        import Settings
from sentence_transformers  import SentenceTransformer
from transformers           import AutoTokenizer, AutoModel
import pandas as pd
from typing                 import List, Dict

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR          = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH       = os.path.join(BASE_DIR, "..", "data", "chroma_db")
COLLECTION_NAME   = "legal_cases"

# English embedding model
ENGLISH_MODEL     = "all-MiniLM-L6-v2"

# Bengali/mixed embedding model
BENGALI_MODEL     = "sagorsarker/bangla-bert-base"

CHUNK_SIZE        = 512
CHUNK_OVERLAP     = 64
BATCH_SIZE        = 16
MAX_LENGTH        = 128
# ───────────────────────────────────────────────────────────────────────────────


class RAGPipeline:
    """
    Dual-embedding RAG pipeline.
    Uses MiniLM for English and BanglishBERT for Bengali text.
    """

    def __init__(self):
        # ── Load English model ─────────────────────────────────────────────────
        print(f"[RAG] Loading English embedding model: {ENGLISH_MODEL} ...")
        self.english_embedder = SentenceTransformer(ENGLISH_MODEL)

        # ── Load BanglishBERT ──────────────────────────────────────────────────
        print(f"[RAG] Loading BanglishBERT: {BENGALI_MODEL} ...")
        self.bengali_tokenizer = AutoTokenizer.from_pretrained(
            BENGALI_MODEL, use_fast=True)
        self.bengali_model     = AutoModel.from_pretrained(
            BENGALI_MODEL)
        self.bengali_model.eval()
        print("[RAG] Both embedding models loaded.")

        # ── Connect to ChromaDB ────────────────────────────────────────────────
        print(f"[RAG] Connecting to ChromaDB at {CHROMA_PATH} ...")
        self.client = chromadb.PersistentClient(
            path     = CHROMA_PATH,
            settings = Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name     = COLLECTION_NAME,
            metadata = {"hnsw:space": "cosine"}
        )
        print(f"[RAG] Collection ready. "
              f"Documents stored: {self.collection.count()}")

    # ── Language detection ─────────────────────────────────────────────────────

    def detect_language(self, text: str) -> str:
        """Detect if text is Bengali or English."""
        import re
        bengali_chars = len(re.findall(r'[\u0980-\u09FF]', text))
        total_chars   = len(text.replace(" ", ""))
        if total_chars == 0:
            return "english"
        ratio = bengali_chars / total_chars
        return "bengali" if ratio >= 0.15 else "english"

    # ── Embedding methods ──────────────────────────────────────────────────────

    def get_english_embedding(self,
                              texts: List[str]) -> np.ndarray:
        """Get embeddings using MiniLM for English text."""
        return self.english_embedder.encode(
            texts,
            show_progress_bar = False,
            batch_size        = BATCH_SIZE
        )

    def get_bengali_embedding(self,
                              texts: List[str]) -> np.ndarray:
        """Get embeddings using BanglishBERT for Bengali text."""
        all_embeddings = []

        for i in range(0, len(texts), BATCH_SIZE):
            batch   = texts[i:i + BATCH_SIZE]
            encoded = self.bengali_tokenizer(
                batch,
                padding        = True,
                truncation     = True,
                max_length     = MAX_LENGTH,
                return_tensors = "pt"
            )

            with torch.no_grad():
                output = self.bengali_model(**encoded)

            attention_mask   = encoded["attention_mask"]
            token_embeddings = output.last_hidden_state

            input_mask_expanded = (
                attention_mask
                .unsqueeze(-1)
                .expand(token_embeddings.size())
                .float()
            )
            sum_embeddings  = torch.sum(
                token_embeddings * input_mask_expanded, 1)
            sum_mask        = torch.clamp(
                input_mask_expanded.sum(1), min=1e-9)
            embeddings      = (sum_embeddings / sum_mask)

            all_embeddings.append(embeddings.numpy())

            del encoded, output, attention_mask
            del token_embeddings, input_mask_expanded
            del sum_embeddings, sum_mask, embeddings

        gc.collect()
        return np.vstack(all_embeddings)

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Get embedding for a single text.
        Automatically selects model based on language.
        """
        lang = self.detect_language(text)
        if lang == "bengali":
            emb = self.get_bengali_embedding([text])
        else:
            emb = self.get_english_embedding([text])
        return emb[0]

    def get_embedding_for_batch(
            self,
            texts: List[str]) -> np.ndarray:
        """
        Get embeddings for a batch of texts.
        Uses appropriate model per text based on language.
        """
        # Separate by language
        english_indices = []
        bengali_indices = []
        english_texts   = []
        bengali_texts   = []

        for i, text in enumerate(texts):
            lang = self.detect_language(text)
            if lang == "bengali":
                bengali_indices.append(i)
                bengali_texts.append(text)
            else:
                english_indices.append(i)
                english_texts.append(text)

        # Initialize result array
        embedding_dim = 768  # Both models output 768 dims
        results       = np.zeros((len(texts), embedding_dim))

        # Get English embeddings
        if english_texts:
            eng_embs = self.get_english_embedding(english_texts)
            # MiniLM outputs 384 dims — pad to 768
            if eng_embs.shape[1] == 384:
                eng_embs = np.pad(
                    eng_embs,
                    ((0, 0), (0, 384)),
                    mode="constant"
                )
            for idx, emb in zip(english_indices, eng_embs):
                results[idx] = emb

        # Get Bengali embeddings
        if bengali_texts:
            ben_embs = self.get_bengali_embedding(bengali_texts)
            for idx, emb in zip(bengali_indices, ben_embs):
                results[idx] = emb

        return results

    # ── Chunking ───────────────────────────────────────────────────────────────

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks."""
        chunks = []
        start  = 0
        while start < len(text):
            end = start + CHUNK_SIZE
            chunks.append(text[start:end])
            start += CHUNK_SIZE - CHUNK_OVERLAP
        return [c for c in chunks if len(c.strip()) > 20]

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def ingest_dataframe(self, df: pd.DataFrame) -> None:
        """
        Ingest all cases using dual embedding.
        English chunks → MiniLM
        Bengali chunks → BanglishBERT
        """
        print(f"[RAG] Ingesting {len(df)} cases "
              f"with dual embedding ...")
        print(f"[RAG] English text → MiniLM")
        print(f"[RAG] Bengali text → BanglishBERT")

        existing_ids = set(
            self.collection.get(include=[])["ids"])

        docs       = []
        embeddings = []
        metadatas  = []
        ids        = []
        batch_size = 50

        english_count = 0
        bengali_count = 0

        for _, row in df.iterrows():
            text    = str(row.get(
                "case_description_clean",
                row.get("case_description", "")))
            case_id = str(row.get("case_id", f"case_{_}"))

            if "label" in row and str(row["label"]) not in ("", "nan"):
                label = int(row["label"])
            elif "outcome" in row:
                outcome = str(row["outcome"]).strip().lower()
                label   = (1 if outcome in ("allowed", "win")
                           else 0 if outcome in ("dismissed", "lose")
                           else -1)
            else:
                label = -1

            outcome_str = str(row.get("outcome", "unknown"))
            chunks      = self.chunk_text(text)

            for i, chunk in enumerate(chunks):
                doc_id = f"{case_id}_chunk_{i}"
                if doc_id in existing_ids:
                    continue

                # Detect language and get embedding
                lang = self.detect_language(chunk)
                if lang == "bengali":
                    emb = self.get_bengali_embedding([chunk])[0]
                    bengali_count += 1
                else:
                    emb = self.get_english_embedding([chunk])[0]
                    english_count += 1

                    # Pad MiniLM 384 → 768
                    if len(emb) == 384:
                        emb = np.pad(
                            emb, (0, 384), mode="constant")

                docs.append(chunk)
                embeddings.append(emb.tolist())
                metadatas.append({
                    "case_id"    : case_id,
                    "label"      : label,
                    "outcome"    : outcome_str,
                    "chunk_idx"  : i,
                    "language"   : lang,
                    "case_type"  : str(row.get(
                        "case_type",  "unknown")),
                    "court_level": str(row.get(
                        "court_level", "unknown")),
                })
                ids.append(doc_id)

                # Batch insert
                if len(docs) >= batch_size:
                    self.collection.add(
                        documents  = docs,
                        embeddings = embeddings,
                        metadatas  = metadatas,
                        ids        = ids
                    )
                    docs       = []
                    embeddings = []
                    metadatas  = []
                    ids        = []

        # Insert remaining
        if docs:
            self.collection.add(
                documents  = docs,
                embeddings = embeddings,
                metadatas  = metadatas,
                ids        = ids
            )

        print(f"\n[RAG] Ingestion complete!")
        print(f"[RAG] English chunks (MiniLM)     : {english_count}")
        print(f"[RAG] Bengali chunks (BanglishBERT): {bengali_count}")
        print(f"[RAG] Total docs in DB             : "
              f"{self.collection.count()}")

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def query(self, query_text: str,
              top_k: int = 5) -> List[Dict]:
        """
        Retrieve similar cases using dual embedding.
        Detects language of query and uses appropriate model.
        """
        if self.collection.count() == 0:
            print("[RAG] Warning: Vector store is empty.")
            return []

        # Detect query language
        lang = self.detect_language(query_text)
        print(f"[RAG] Query language: {lang}")

        # Get query embedding
        if lang == "bengali":
            print("[RAG] Using BanglishBERT for query ...")
            query_emb = self.get_bengali_embedding(
                [query_text])[0]
        else:
            print("[RAG] Using MiniLM for query ...")
            query_emb = self.get_english_embedding(
                [query_text])[0]
            # Pad to 768 if needed
            if len(query_emb) == 384:
                query_emb = np.pad(
                    query_emb, (0, 384), mode="constant")

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings = [query_emb.tolist()],
            n_results        = top_k,
            include          = ["documents", "metadatas",
                                "distances"]
        )

        retrieved = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            retrieved.append({
                "text"       : doc,
                "outcome"    : meta.get("outcome",     "unknown"),
                "case_id"    : meta.get("case_id",     "unknown"),
                "case_type"  : meta.get("case_type",   "unknown"),
                "court_level": meta.get("court_level", "unknown"),
                "language"   : meta.get("language",    "english"),
                "distance"   : round(float(dist), 4),
                "similarity" : round(1 - float(dist),  4)
            })

        return retrieved

    def build_rag_context(self,
                          retrieved: List[Dict]) -> str:
        """Format retrieved cases into context string."""
        if not retrieved:
            return "No similar past cases found."

        lines = ["SIMILAR PAST LEGAL CASES:\n"]
        for i, case in enumerate(retrieved, 1):
            lines.append(
                f"Case {i} [ID: {case['case_id']}] | "
                f"Type: {case['case_type']} | "
                f"Court: {case['court_level']} | "
                f"Outcome: {case['outcome'].upper()} | "
                f"Language: {case['language']} | "
                f"Similarity: {case['similarity']:.0%}\n"
                f"Description: {case['text'][:400]}...\n"
            )
        return "\n".join(lines)


# ── Singleton ──────────────────────────────────────────────────────────────────
_rag_instance = None


def get_rag() -> RAGPipeline:
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = RAGPipeline()
    return _rag_instance