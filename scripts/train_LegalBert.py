"""
scripts/train_roberta.py
------------------------
Trains Legal-BERT + Logistic Regression as the production classifier.
Legal-BERT is trained on legal text — much better for court cases.

Model: nlpaueb/legal-bert-base-uncased
Expected accuracy: 72-78%

Usage:
    python scripts/train_roberta.py

Output:
    models/roberta_classifier.pkl
    models/roberta_info.pkl
    models/roberta_scaler.pkl
"""

import os
import sys
import gc
import warnings
import joblib
import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from sklearn.linear_model    import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics         import (accuracy_score, f1_score,
                                     classification_report,
                                     confusion_matrix)
from sklearn.preprocessing   import StandardScaler
from transformers             import AutoTokenizer, AutoModel
from tqdm                     import tqdm

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV      = os.path.join(BASE_DIR, "data", "processed", "train.csv")
MODEL_DIR      = os.path.join(BASE_DIR, "models")
ROBERTA_CLF    = os.path.join(MODEL_DIR, "roberta_classifier.pkl")
ROBERTA_INFO   = os.path.join(MODEL_DIR, "roberta_info.pkl")
SCALER_PATH    = os.path.join(MODEL_DIR, "roberta_scaler.pkl")

# Legal-BERT — trained on legal text
LEGAL_BERT_MODEL = "nlpaueb/legal-bert-base-uncased"
MAX_LENGTH       = 128
BATCH_SIZE       = 8
TEXT_TRUNCATE    = 500
DEVICE           = "cuda" if torch.cuda.is_available() else "cpu"
# ───────────────────────────────────────────────────────────────────────────────


def load_data():
    """Load and prepare training data."""
    print(f"Loading data from {TRAIN_CSV} ...")

    if not os.path.exists(TRAIN_CSV):
        print("ERROR: train.csv not found. Run pdf_to_csv.py first.")
        sys.exit(1)

    df = pd.read_csv(TRAIN_CSV)
    print(f"   Total rows: {len(df)}")

    def encode(label):
        label = str(label).strip().lower()
        if label in ("allowed", "win", "1"):
            return 1
        if label in ("dismissed", "lose", "0"):
            return 0
        return -1

    df["label"] = df["outcome"].apply(encode)
    df = df[df["label"] != -1].copy()
    df = df.dropna(subset=["case_description"])
    df["text"] = df["case_description"].fillna("").str.lower()

    print(f"   Labeled rows : {len(df)}")
    print(f"   Allowed      : {(df['label']==1).sum()}")
    print(f"   Dismissed    : {(df['label']==0).sum()}")

    return df


def get_embeddings(texts, tokenizer, model,
                   batch_size=BATCH_SIZE):
    """Extract mean pooled Legal-BERT embeddings."""
    texts          = [t[:TEXT_TRUNCATE] for t in texts]
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size),
                  desc="   Extracting embeddings"):
        batch   = texts[i:i + batch_size]
        encoded = tokenizer(
            batch,
            padding        = True,
            truncation     = True,
            max_length     = MAX_LENGTH,
            return_tensors = "pt"
        )
        encoded = {k: v.to(DEVICE) for k, v in encoded.items()}

        with torch.no_grad():
            output = model(**encoded)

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

        all_embeddings.append(mean_embeddings.cpu().numpy())

        del encoded, output, attention_mask
        del token_embeddings, input_mask_expanded
        del sum_embeddings, sum_mask, mean_embeddings

    gc.collect()
    return np.vstack(all_embeddings)


def train():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 60)
    print("  RagTax — Training Legal-BERT + LR Production Classifier")
    print(f"  Model  : {LEGAL_BERT_MODEL}")
    print(f"  Device : {DEVICE}")
    print("=" * 60)

    # ── Load data ──────────────────────────────────────────────────────────────
    df = load_data()
    X  = df["text"].tolist()
    y  = df["label"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = 0.2,
        random_state = 42,
        stratify     = y
    )
    print(f"\n   Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Load Legal-BERT ────────────────────────────────────────────────────────
    print(f"\nLoading Legal-BERT: {LEGAL_BERT_MODEL} ...")
    print("First run will download ~440MB ...")
    tokenizer = AutoTokenizer.from_pretrained(
        LEGAL_BERT_MODEL, use_fast=True)
    model     = AutoModel.from_pretrained(LEGAL_BERT_MODEL)
    model     = model.to(DEVICE)
    model.eval()
    print("Legal-BERT loaded successfully.")

    # ── Extract embeddings ─────────────────────────────────────────────────────
    print("\nExtracting training embeddings ...")
    X_train_emb = get_embeddings(X_train, tokenizer, model)
    gc.collect()

    print("Extracting test embeddings ...")
    X_test_emb  = get_embeddings(X_test, tokenizer, model)
    gc.collect()

    # Free Legal-BERT from memory
    del model
    del tokenizer
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    print("Legal-BERT freed from memory.")

    # ── Scale features ─────────────────────────────────────────────────────────
    print("\nScaling features ...")
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_emb)
    X_test_sc  = scaler.transform(X_test_emb)

    # ── Train Logistic Regression ──────────────────────────────────────────────
    print("Training Logistic Regression on Legal-BERT embeddings ...")
    clf = LogisticRegression(
        C            = 1.0,
        max_iter     = 5000,
        solver       = "lbfgs",
        class_weight = "balanced",
        random_state = 42
    )
    clf.fit(X_train_sc, y_train)

    # ── Evaluate ───────────────────────────────────────────────────────────────
    y_pred   = clf.predict(X_test_sc)
    y_proba  = clf.predict_proba(X_test_sc)
    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred, average="weighted")
    report   = classification_report(
        y_test, y_pred,
        target_names  = ["Dismissed", "Allowed"],
        zero_division = 0
    )
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Confidence scores
    avg_conf = float(np.mean(np.max(y_proba, axis=1)))

    print(f"\n{'=' * 60}")
    print(f"  LEGAL-BERT + LR RESULTS")
    print(f"{'=' * 60}")
    print(f"  Accuracy        : {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"  F1 Score        : {f1:.4f}")
    print(f"  Avg Confidence  : {avg_conf:.4f} ({avg_conf*100:.1f}%)")
    print(f"\n{report}")
    print(f"  Confusion Matrix: {cm}")

    # ── Save model ─────────────────────────────────────────────────────────────
    joblib.dump(clf,    ROBERTA_CLF)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump({
        "model_name"   : LEGAL_BERT_MODEL,
        "model_type"   : "Legal-BERT",
        "max_length"   : MAX_LENGTH,
        "batch_size"   : BATCH_SIZE,
        "text_truncate": TEXT_TRUNCATE,
        "accuracy"     : accuracy,
        "f1_score"     : f1,
        "avg_confidence": avg_conf,
    }, ROBERTA_INFO)

    print(f"\n  Classifier saved : {ROBERTA_CLF}")
    print(f"  Scaler saved     : {SCALER_PATH}")
    print(f"  Info saved       : {ROBERTA_INFO}")
    print(f"\n  Legal-BERT + LR is now your production classifier!")
    print(f"  Run: python backend/main.py")


if __name__ == "__main__":
    train()