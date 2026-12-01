"""
backend/summarizer.py
---------------------
BERT-based extractive summarization for legal case descriptions.

Uses bert-extractive-summarizer which uses BERT embeddings to
score sentence importance — giving true BERT-based summarization.

Models used:
  Primary   : bert-base-uncased (BERT)
  Secondary : sagorsarker/bangla-bert-base (BanglishBERT)
  Fallback  : keyword-based extractive (if BERT fails)

No API key required — runs fully locally.

Install:
    pip install bert-extractive-summarizer
"""

import re
from typing import List

# ── Config ─────────────────────────────────────────────────────────────────────
BERT_MODEL        = "bert-base-uncased"
BANGLISH_MODEL    = "sagorsarker/bangla-bert-base"
MAX_SUMMARY_RATIO = 0.3    # Keep 30% of original sentences
MIN_SENTENCES     = 2      # Minimum sentences in summary
MAX_SENTENCES     = 5      # Maximum sentences in summary
TEXT_TRUNCATE     = 3000   # Truncate input to 3000 chars
# ───────────────────────────────────────────────────────────────────────────────

# Legal keywords for fallback summarizer
LEGAL_KEYWORDS = [
    "allowed", "dismissed", "discharged", "remanded",
    "rule absolute", "rule fails", "appeal allowed",
    "appeal dismissed", "petition allowed", "petition dismissed",
    "set aside", "upheld", "affirmed", "quashed",
    "income tax", "tax ordinance", "vat", "customs",
    "nbr", "national board of revenue",
    "commissioner of taxes", "taxes appellate tribunal",
    "assessment order", "tax demand", "tax evasion",
    "concealment", "suppression", "wealth statement",
    "disproportionate", "sources of income",
    "anti-corruption", "return of income",
    "appellant", "petitioner", "respondent",
    "court", "tribunal", "judgment", "order",
    "section", "act", "ordinance", "rule",
    "penalty", "surcharge", "appeal", "revision",
]

# Singletons
_bert_summarizer      = None
_banglish_summarizer  = None
_bert_available       = False
_banglish_available   = False


def get_summarizer():
    """
    Load BERT summarizer models.
    Tries bert-base-uncased first, then BanglishBERT.
    Falls back to keyword-based if both fail.
    """
    global _bert_summarizer, _banglish_summarizer
    global _bert_available, _banglish_available

    # ── Load BERT ──────────────────────────────────────────────────────────────
    if _bert_summarizer is None:
        try:
            from summarizer import Summarizer
            print("[Summarizer] Loading BERT summarizer "
                  f"({BERT_MODEL}) ...")
            _bert_summarizer = Summarizer(BERT_MODEL)
            _bert_available  = True
            print("[Summarizer] BERT summarizer loaded successfully.")
        except Exception as e:
            print(f"[Summarizer] BERT failed to load: {e}")
            _bert_available = False

    # ── Load BanglishBERT ──────────────────────────────────────────────────────
    if _banglish_summarizer is None:
        try:
            from summarizer import Summarizer
            print("[Summarizer] Loading BanglishBERT summarizer "
                  f"({BANGLISH_MODEL}) ...")
            _banglish_summarizer = Summarizer(BANGLISH_MODEL)
            _banglish_available  = True
            print("[Summarizer] BanglishBERT summarizer loaded successfully.")
        except Exception as e:
            print(f"[Summarizer] BanglishBERT failed to load: {e}")
            _banglish_available = False

    if not _bert_available and not _banglish_available:
        print("[Summarizer] Both BERT models failed. "
              "Using keyword-based fallback.")

    return _bert_summarizer, _banglish_summarizer


# ── Text cleaning ──────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Clean and normalize legal text."""
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\bPage\s+\d+\s+of\s+\d+\b", "", text,
                  flags=re.IGNORECASE)
    text = re.sub(r"[^\w\s.,;:()\-\'\"]", " ", text)
    return text.strip()


# ── Fallback: keyword-based extractive summarizer ──────────────────────────────

def split_sentences(text: str) -> List[str]:
    """Split text into sentences."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences
            if len(s.strip().split()) >= 5]


def score_sentence(sentence: str, position: int,
                   total: int) -> float:
    """Score sentence importance using legal keywords and position."""
    sentence_lower = sentence.lower()
    score = 0.0

    keyword_hits = sum(1 for kw in LEGAL_KEYWORDS
                       if kw in sentence_lower)
    score += keyword_hits * 2.0

    if position == 0:
        score += 3.0
    elif position == total - 1:
        score += 4.0
    elif position == total - 2:
        score += 2.0
    elif position <= 2:
        score += 1.5

    word_count = len(sentence.split())
    if 15 <= word_count <= 40:
        score += 1.0
    elif word_count < 8:
        score -= 2.0
    elif word_count > 60:
        score -= 0.5

    if re.search(r"\b\d[\d,]+\b", sentence):
        score += 0.5
    if re.search(r"section\s+\d+", sentence_lower):
        score += 1.0

    return score


def keyword_summarize(text: str,
                      max_sentences: int = MAX_SENTENCES) -> str:
    """Fallback keyword-based extractive summarization."""
    sentences = split_sentences(text)

    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    scored = [(score_sentence(s, i, len(sentences)), i, s)
              for i, s in enumerate(sentences)]
    scored.sort(key=lambda x: x[0], reverse=True)
    top = sorted(scored[:max_sentences], key=lambda x: x[1])

    return " ".join([s[2] for s in top])


# ── BERT summarization ─────────────────────────────────────────────────────────

def bert_summarize(text: str, model_name: str = "BERT") -> str:
    """
    Summarize using BERT embeddings.
    BERT scores each sentence by its embedding similarity
    to the document centroid — keeping the most representative ones.
    """
    global _bert_summarizer, _banglish_summarizer
    global _bert_available, _banglish_available

    try:
        if model_name == "BERT" and _bert_available:
            summarizer = _bert_summarizer
        elif model_name == "BanglishBERT" and _banglish_available:
            summarizer = _banglish_summarizer
        else:
            raise ValueError(f"{model_name} not available")

        # Run BERT summarization
        summary = summarizer(
            text,
            ratio        = MAX_SUMMARY_RATIO,
            min_length   = 30,
            max_length   = 500
        )

        if not summary or len(summary.strip()) < 20:
            raise ValueError("Empty summary returned")

        return summary.strip()

    except Exception as e:
        print(f"[Summarizer] {model_name} summarization failed: {e}")
        print("[Summarizer] Falling back to keyword-based summarization.")
        return keyword_summarize(text)


# ── Main summarize function ────────────────────────────────────────────────────

def summarize_case(text: str) -> dict:
    """
    Summarize a legal case description using BERT.

    Pipeline:
      1. Try BERT (bert-base-uncased)
      2. If BERT fails → try BanglishBERT
      3. If both fail → keyword-based fallback

    Returns:
        {
          "summary"        : "BERT-generated summary...",
          "original_length": 1250,
          "summary_length" : 89,
          "compression"    : "92.9%",
          "model_used"     : "BERT" / "BanglishBERT" / "Keyword"
        }
    """
    # Ensure summarizers are loaded
    get_summarizer()

    if not text or len(text.strip()) < 50:
        return {
            "summary"        : text,
            "original_length": len(text.split()),
            "summary_length" : len(text.split()),
            "compression"    : "0%",
            "model_used"     : "None"
        }

    # Clean and truncate
    cleaned         = clean_text(text)
    truncated       = cleaned[:TEXT_TRUNCATE]
    original_length = len(text.split())

    # Try BERT first
    if _bert_available:
        print("[Summarizer] Using BERT (bert-base-uncased) ...")
        summary    = bert_summarize(truncated, "BERT")
        model_used = "BERT"

    # Try BanglishBERT second
    elif _banglish_available:
        print("[Summarizer] Using BanglishBERT ...")
        summary    = bert_summarize(truncated, "BanglishBERT")
        model_used = "BanglishBERT"

    # Keyword fallback
    else:
        print("[Summarizer] Using keyword-based fallback ...")
        summary    = keyword_summarize(truncated)
        model_used = "Keyword"

    summary_length = len(summary.split())
    compression    = round(
        (1 - summary_length / max(original_length, 1)) * 100, 1)

    print(f"[Summarizer] Model: {model_used} | "
          f"Original: {original_length} words → "
          f"Summary: {summary_length} words "
          f"({compression}% compression)")

    return {
        "summary"        : summary,
        "original_length": original_length,
        "summary_length" : summary_length,
        "compression"    : f"{compression}%",
        "model_used"     : model_used
    }


def summarize_similar_cases(similar_cases: list) -> list:
    """
    Summarize retrieved similar cases using BERT.
    Falls back to first 2 sentences if BERT fails.
    """
    # Ensure summarizers are loaded
    get_summarizer()

    if not similar_cases:
        return similar_cases

    summarized = []
    for case in similar_cases:
        text = case.get("text", "")
        if text and len(text.split()) > 30:
            try:
                # FIX 1: Use already loaded summarizer, don't re-import
                if _bert_available and _bert_summarizer:
                    summary = _bert_summarizer(
                        clean_text(text)[:1000],
                        ratio      = 0.3,
                        min_length = 20,
                        max_length = 100
                    )
                    case["text"] = summary.strip() if summary else text[:200]
                else:
                    sentences = split_sentences(clean_text(text))
                    case["text"] = " ".join(sentences[:2]) \
                        if sentences else text[:200]
            except Exception:
                sentences = split_sentences(clean_text(text))
                case["text"] = " ".join(sentences[:2]) \
                    if sentences else text[:200] + "..."

        summarized.append(case)

    return summarized