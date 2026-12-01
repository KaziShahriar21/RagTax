"""
classifier.py
-------------
Production classifier using Legal-BERT + Logistic Regression.

Model: nlpaueb/legal-bert-base-uncased
Trained specifically on legal text — court cases, contracts, legislation.

Run training first:
    python scripts/train_roberta.py
"""

import os
import gc
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR    = os.path.join(BASE_DIR, "models")
ROBERTA_CLF  = os.path.join(MODEL_DIR, "roberta_classifier.pkl")
ROBERTA_INFO = os.path.join(MODEL_DIR, "roberta_info.pkl")
SCALER_PATH  = os.path.join(MODEL_DIR, "roberta_scaler.pkl")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ───────────────────────────────────────────────────────────────────────────────


class LegalClassifier:
    """
    Production classifier using Legal-BERT embeddings
    + Logistic Regression.
    """

    def __init__(self):
        if not os.path.exists(ROBERTA_CLF):
            raise FileNotFoundError(
                "Legal-BERT classifier not found. "
                "Run: python scripts/train_roberta.py"
            )

        print("[Classifier] Loading Legal-BERT production classifier ...")

        # Load model info
        info = joblib.load(ROBERTA_INFO)
        self.model_name    = info["model_name"]
        self.model_type    = info.get("model_type", "Legal-BERT")
        self.max_length    = info["max_length"]
        self.text_truncate = info["text_truncate"]

        print(f"[Classifier] Model      : {self.model_type}")
        print(f"[Classifier] Accuracy   : "
              f"{info['accuracy']*100:.1f}%")
        print(f"[Classifier] F1 Score   : "
              f"{info['f1_score']*100:.1f}%")
        print(f"[Classifier] Confidence : "
              f"{info.get('avg_confidence', 0)*100:.1f}%")

        # Load classifier and scaler
        self.clf    = joblib.load(ROBERTA_CLF)
        self.scaler = joblib.load(SCALER_PATH)

        # Load Legal-BERT tokenizer and model
        print(f"[Classifier] Loading {self.model_name} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, use_fast=True)
        self.bert      = AutoModel.from_pretrained(self.model_name)
        self.bert      = self.bert.to(DEVICE)
        self.bert.eval()

        print("[Classifier] Legal-BERT production classifier ready.")

    def get_embedding(self, text: str) -> np.ndarray:
        """Extract Legal-BERT embedding for a single text."""
        text = text[:self.text_truncate]

        encoded = self.tokenizer(
            [text],
            padding        = True,
            truncation     = True,
            max_length     = self.max_length,
            return_tensors = "pt"
        )
        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

        with torch.no_grad():
            output = self.bert(**encoded)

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
        mean_embeddings = sum_embeddings / sum_mask

        return mean_embeddings.cpu().numpy()

    def predict(self, case_text: str,
                numeric_features: dict = None) -> dict:
        """
        Predict outcome for a single case description.

        Args:
            case_text        : Case description from user
            numeric_features : Not used for Legal-BERT
                               (kept for API compatibility)

        Returns:
            {
              "prediction" : "Allowed" or "Dismissed",
              "label"      : 1 or 0,
              "confidence" : 0.82,
              "win_prob"   : 0.82,
              "lose_prob"  : 0.18
            }
        """
        # Get Legal-BERT embedding
        embedding = self.get_embedding(case_text)

        # Scale
        embedding_scaled = self.scaler.transform(embedding)

        # Predict
        label = int(self.clf.predict(embedding_scaled)[0])
        proba = self.clf.predict_proba(embedding_scaled)[0]

        win_prob  = float(proba[1])
        lose_prob = float(proba[0])

        return {
            "prediction" : "Allowed"  if label == 1 else "Dismissed",
            "label"      : label,
            "confidence" : round(max(win_prob, lose_prob), 4),
            "win_prob"   : round(win_prob,  4),
            "lose_prob"  : round(lose_prob, 4)
        }


# ── Singleton ──────────────────────────────────────────────────────────────────
_classifier_instance = None


def get_classifier() -> LegalClassifier:
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = LegalClassifier()
    return _classifier_instance


def train():
    """Redirect to train_roberta.py"""
    print("Run: python scripts/train_roberta.py")