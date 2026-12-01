"""
rag_pipeline.py
---------------
Builds and queries the RAG pipeline using dual embeddings:
  - all-MiniLM-L6-v2              : for English text chunks (384-d, zero-padded to 768)
  - sagorsarker/bangla-bert-base  : for Bengali text chunks (768-d, mean-pooled)

The two models produce unrelated vector spaces, so a query is only ever
compared against chunks of its own language (Chroma `where` filter on the
"language" metadata field). Comparing across the two spaces gives
meaningless similarity scores.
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

# Bengali embedding model (Bangla-BERT base, not BanglishBERT)
BENGALI_MODEL     = "sagorsarker/bangla-bert-base"

CHUNK_SIZE        = 512   # characters
CHUNK_OVERLAP     = 64    # characters
BATCH_SIZE        = 16
MAX_LENGTH        = 512   # tokens; 128 cut most Bengali chunks short
EMBEDDING_DIM     = 768
INGEST_BATCH      = 64    # chunks embedded + inserted per batch
QUERY_OVERFETCH   = 4     # fetch top_k * this many chunks, then dedupe by case
# ───────────────────────────────────────────────────────────────────────────────


class RAGPipeline:
    """
    Dual-embedding RAG pipeline.
    Uses MiniLM for English and Bangla-BERT for Bengali text.
    """

    def __init__(self):
        # ── Load English model ─────────────────────────────────────────────────
        print(f"[RAG] Loading English embedding model: {ENGLISH_MODEL} ...")
        self.english_embedder = SentenceTransformer(ENGLISH_MODEL)

        # ── Load BanglishBERT ──────────────────────────────────────────────────
        print(f"[RAG] Loading Bangla-BERT: {BENGALI_MODEL} ...")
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
        self._lang_counts: Dict[str, int] = {}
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
        """Get embeddings using Bangla-BERT (mean-pooled) for Bengali text."""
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

    def _pad_english(self, embs: np.ndarray) -> np.ndarray:
        """Zero-pad MiniLM 384-d vectors to 768-d so both fit one collection.
        Zero-padding leaves cosine similarity between two MiniLM vectors unchanged."""
        if embs.shape[1] < EMBEDDING_DIM:
            embs = np.pad(embs, ((0, 0), (0, EMBEDDING_DIM - embs.shape[1])),
                          mode="constant")
        return embs

    def embed(self, texts: List[str], lang: str) -> np.ndarray:
        """Embed a list of texts that are all in `lang`."""
        if lang == "bengali":
            return self.get_bengali_embedding(texts)
        return self._pad_english(self.get_english_embedding(texts))

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Get embedding for a single text.
        Automatically selects model based on language.
        """
        return self.embed([text], self.detect_language(text))[0]

    # ── Chunking ───────────────────────────────────────────────────────────────

    def chunk_text(self, text: str) -> List[str]:
        """Split text into overlapping chunks of ~CHUNK_SIZE characters,
        breaking on whitespace so words are not cut in half."""
        chunks = []
        start  = 0
        n      = len(text)
        while start < n:
            end = min(start + CHUNK_SIZE, n)
            if end < n:
                cut = text.rfind(" ", start + CHUNK_SIZE // 2, end)
                if cut != -1:
                    end = cut
            chunks.append(text[start:end].strip())
            if end >= n:
                break
            nxt = max(end - CHUNK_OVERLAP, start + 1)
            # move the start forward to a word boundary
            space = text.find(" ", nxt, end)
            start = space + 1 if space != -1 else nxt
        return [c for c in chunks if len(c) > 20]

    # ── Ingestion ──────────────────────────────────────────────────────────────

    def _flush(self, pending: List[Dict]) -> None:
        """Embed (batched per language) and insert pending chunks."""
        if not pending:
            return
        embeddings: List = [None] * len(pending)
        for lang in ("english", "bengali"):
            idx = [i for i, p in enumerate(pending) if p["meta"]["language"] == lang]
            if not idx:
                continue
            embs = self.embed([pending[i]["doc"] for i in idx], lang)
            for i, emb in zip(idx, embs):
                embeddings[i] = emb.tolist()
        self.collection.add(
            documents  = [p["doc"]  for p in pending],
            embeddings = embeddings,
            metadatas  = [p["meta"] for p in pending],
            ids        = [p["id"]   for p in pending],
        )
        pending.clear()
        self._lang_counts.clear()

    def _count_language(self, lang: str) -> int:
        """Number of stored chunks in `lang` (cached; reset on ingest)."""
        if lang not in self._lang_counts:
            self._lang_counts[lang] = len(self.collection.get(
                where={"language": lang}, include=[])["ids"])
        return self._lang_counts[lang]

    def ingest_dataframe(self, df: pd.DataFrame) -> None:
        """
        Ingest all cases using dual embedding.
        English chunks → MiniLM
        Bengali chunks → Bangla-BERT
        """
        print(f"[RAG] Ingesting {len(df)} cases "
              f"with dual embedding ...")
        print(f"[RAG] English text → MiniLM")
        print(f"[RAG] Bengali text → Bangla-BERT")

        existing_ids = set(
            self.collection.get(include=[])["ids"])

        pending: List[Dict] = []
        english_count = 0
        bengali_count = 0

        for row_idx, row in df.iterrows():
            text    = str(row.get(
                "case_description_clean",
                row.get("case_description", "")))
            case_id = str(row.get("case_id", f"case_{row_idx}"))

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

            for i, chunk in enumerate(self.chunk_text(text)):
                doc_id = f"{case_id}_chunk_{i}"
                if doc_id in existing_ids:
                    continue

                lang = self.detect_language(chunk)
                if lang == "bengali":
                    bengali_count += 1
                else:
                    english_count += 1

                pending.append({
                    "id"  : doc_id,
                    "doc" : chunk,
                    "meta": {
                        "case_id"    : case_id,
                        "label"      : label,
                        "outcome"    : outcome_str,
                        "chunk_idx"  : i,
                        "language"   : lang,
                        "case_type"  : str(row.get("case_type",   "unknown")),
                        "court_level": str(row.get("court_level", "unknown")),
                    },
                })
                if len(pending) >= INGEST_BATCH:
                    self._flush(pending)

        self._flush(pending)

        print(f"\n[RAG] Ingestion complete!")
        print(f"[RAG] English chunks (MiniLM)      : {english_count}")
        print(f"[RAG] Bengali chunks (Bangla-BERT) : {bengali_count}")
        print(f"[RAG] Total docs in DB             : "
              f"{self.collection.count()}")

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def query(self, query_text: str,
              top_k: int = 5) -> List[Dict]:
        """
        Retrieve the top_k most similar *cases* (not chunks).

        The query is embedded with the model for its language and compared
        only against chunks of that same language. Several chunks of one case
        can match, so we over-fetch and keep the best chunk per case.
        """
        if self.collection.count() == 0:
            print("[RAG] Warning: Vector store is empty.")
            return []

        lang = self.detect_language(query_text)
        print(f"[RAG] Query language: {lang}")
        query_emb = self.embed([query_text], lang)[0]

        n_same_lang = self._count_language(lang)
        if n_same_lang == 0:
            print(f"[RAG] Warning: no {lang} chunks in the vector store.")
            return []

        results = self.collection.query(
            query_embeddings = [query_emb.tolist()],
            n_results        = min(top_k * QUERY_OVERFETCH, n_same_lang),
            where            = {"language": lang},
            include          = ["documents", "metadatas", "distances"]
        )

        retrieved = []
        seen_cases = set()
        # Chroma returns results sorted by distance, so the first chunk
        # seen for a case is its best match.
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            case_id = meta.get("case_id", "unknown")
            if case_id in seen_cases:
                continue
            seen_cases.add(case_id)
            retrieved.append({
                "text"       : doc,
                "outcome"    : meta.get("outcome",     "unknown"),
                "case_id"    : case_id,
                "case_type"  : meta.get("case_type",   "unknown"),
                "court_level": meta.get("court_level", "unknown"),
                "language"   : meta.get("language",    lang),
                "distance"   : round(float(dist), 4),
                "similarity" : round(1 - float(dist),  4)
            })
            if len(retrieved) >= top_k:
                break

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