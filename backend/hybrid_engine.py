"""
hybrid_engine.py
----------------
Combines the RAG retrieval signal with the ML classifier prediction.
Now includes BERT-based summarization.

Pipeline:
  1. Summarize user input using BERT / BanglishBERT
  2. Run ML classifier on summary
  3. Run RAG retrieval on summary
  4. Combine signals with weighted ensemble
  5. Generate explanation
  6. Return prediction + summary + similar cases
"""

from typing import Dict, List
from data_processor import clean_legal_text
import re

CONFIDENCE_THRESHOLD = 0.65


def extract_numeric_features(text: str) -> dict:
    """Extract keyword-based numeric features from raw case text."""
    t = text.lower()
    return {
        "text_length"     : len(t),
        "word_count"      : len(t.split()),
        "has_tax_evasion" : int(bool(re.search(
            r"\btax evasion\b", t))),
        "has_nbr"         : int(bool(re.search(
            r"\bnbr\b|\bnational board of revenue\b", t))),
        "has_fraud"       : int(bool(re.search(
            r"\bfraud\b|\bfraudulent\b", t))),
        "has_penalty"     : int(bool(re.search(
            r"\bpenalty\b|\bpenalties\b", t))),
        "has_appeal"      : int(bool(re.search(
            r"\bappeal\b|\bappealed\b", t))),
        "has_concealment" : int(bool(re.search(
            r"\bconcealment\b|\bsuppression\b", t))),
    }


def rag_vote(similar_cases: List[Dict]) -> Dict:
    """
    Compute prediction from retrieved similar cases.
    Weighted by similarity score.
    """
    if not similar_cases:
        return {
            "prediction": None,
            "win_prob"  : 0.5,
            "lose_prob" : 0.5,
            "confidence": 0.0
        }

    win_weight  = sum(c["similarity"] for c in similar_cases
                      if c["outcome"].lower() in
                      ("allowed", "win", "1"))
    lose_weight = sum(c["similarity"] for c in similar_cases
                      if c["outcome"].lower() in
                      ("dismissed", "lose", "0"))
    total = win_weight + lose_weight

    if total == 0:
        return {
            "prediction": None,
            "win_prob"  : 0.5,
            "lose_prob" : 0.5,
            "confidence": 0.0
        }

    win_prob   = win_weight  / total
    lose_prob  = lose_weight / total
    prediction = "Allowed" if win_prob > lose_prob else "Dismissed"
    confidence = max(win_prob, lose_prob)

    return {
        "prediction": prediction,
        "win_prob"  : round(win_prob,  4),
        "lose_prob" : round(lose_prob, 4),
        "confidence": round(confidence, 4)
    }


def combine_predictions(
    classifier_result : Dict,
    rag_result        : Dict,
    classifier_weight : float = 0.65,
    rag_weight        : float = 0.35
) -> Dict:
    """
    Weighted ensemble of classifier + RAG predictions.
    """
    # If RAG has no signal use classifier alone
    if rag_result["confidence"] == 0.0:
        return {**classifier_result, "source": "classifier_only"}

    combined_win_prob  = round(
        classifier_result["win_prob"] * classifier_weight +
        rag_result["win_prob"]        * rag_weight, 4)
    combined_lose_prob = round(1 - combined_win_prob, 4)

    prediction = "Allowed" if combined_win_prob > 0.5 else "Dismissed"
    confidence = max(combined_win_prob, combined_lose_prob)

    source = "hybrid"
    if classifier_result["confidence"] < CONFIDENCE_THRESHOLD:
        source = "rag_dominant"

    return {
        "prediction": prediction,
        "label"     : 1 if prediction == "Allowed" else 0,
        "win_prob"  : combined_win_prob,
        "lose_prob" : combined_lose_prob,
        "confidence": round(confidence, 4),
        "source"    : source
    }


def run_prediction(case_text: str) -> Dict:
    """
    Full hybrid prediction pipeline with BERT summarization.

    Steps:
      1.  Summarize user input using BERT / BanglishBERT
      2.  Clean the summarized text
      3.  Extract numeric features
      4.  Run ML classifier
      5.  Run RAG retrieval
      6.  Summarize retrieved similar cases
      7.  Compute RAG vote
      8.  Combine classifier + RAG signals
      9.  Generate explanation
      10. Return full result with summary
    """
    from rag_pipeline import get_rag
    from classifier   import get_classifier
    from explainer    import generate_explanation
    from summarizer   import (summarize_case,
                              summarize_similar_cases,
                              get_summarizer)

    # ── 1. Load summarizer ─────────────────────────────────────────────────────
    get_summarizer()

    # ── 2. Summarize user input using BERT ────────────────────────────────────
    print("[Hybrid] Summarizing user input with BERT ...")
    summary_result  = summarize_case(case_text)
    summarized_text = summary_result["summary"]
    model_used      = summary_result.get("model_used", "BERT")
    print(f"[Hybrid] Summary ({model_used}): "
          f"{summarized_text[:100]}...")

    # ── 3. Clean summarized text ───────────────────────────────────────────────
    cleaned_text     = clean_legal_text(summarized_text)
    numeric_features = extract_numeric_features(case_text)

    # ── 4. ML Classifier ───────────────────────────────────────────────────────
    classifier = get_classifier()
    clf_result = classifier.predict(cleaned_text, numeric_features)
    print(f"[Hybrid] Classifier: {clf_result['prediction']} "
          f"({clf_result['confidence']:.1%} confidence)")

    # ── 5. RAG Retrieval ───────────────────────────────────────────────────────
    rag           = get_rag()
    similar_cases = rag.query(cleaned_text, top_k=5)

    # ── 6. Summarize similar cases using BERT ──────────────────────────────────
    print("[Hybrid] Summarizing similar cases ...")
    similar_cases = summarize_similar_cases(similar_cases)

    # ── 7. RAG vote ────────────────────────────────────────────────────────────
    rag_result = rag_vote(similar_cases)
    print(f"[Hybrid] RAG vote: {rag_result['prediction']} "
          f"({rag_result['confidence']:.1%} confidence, "
          f"{len(similar_cases)} cases retrieved)")

    # ── 8. Combine signals ─────────────────────────────────────────────────────
    final_result = combine_predictions(clf_result, rag_result)
    print(f"[Hybrid] Final: {final_result['prediction']} "
          f"({final_result['confidence']:.1%}, "
          f"source={final_result['source']})")

    # ── 9. Generate explanation ────────────────────────────────────────────────
    explanation = generate_explanation(
        case_description = case_text,
        prediction       = final_result["prediction"],
        confidence       = final_result["confidence"],
        similar_cases    = similar_cases,
        win_prob         = final_result["win_prob"],
        lose_prob        = final_result["lose_prob"]
    )

    # ── 10. Return full result ─────────────────────────────────────────────────
    return {
        "prediction"       : final_result["prediction"],
        "confidence"       : final_result["confidence"],
        "win_probability"  : final_result["win_prob"],
        "lose_probability" : final_result["lose_prob"],
        "source"           : final_result["source"],
        "explanation"      : explanation,
        "similar_cases"    : similar_cases[:3],
        "summary"          : summarized_text,
        "summary_stats"    : {
            "original_words": summary_result["original_length"],
            "summary_words" : summary_result["summary_length"],
            "compression"   : summary_result["compression"],
            "model_used"    : model_used
        },
        "classifier_result": clf_result,
        "rag_vote"         : rag_result,
    }