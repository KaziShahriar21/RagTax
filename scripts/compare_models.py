"""
scripts/compare_models.py
--------------------------
Compares 5 models for Bangladesh tax law case outcome prediction:

  Sequential:
    1. TF-IDF + Logistic Regression (baseline)
    2. BERT + Logistic Regression
    3. BanglishBERT + Logistic Regression

  Parallel (run simultaneously):
    4. RoBERTa + Logistic Regression
    5. DistilBERT + Logistic Regression
    6. DeBERTa + Logistic Regression
    7. Logistic Regression only (no embeddings, just TF-IDF)

Usage:
    python scripts/compare_models.py
"""

import os
import sys
import time
import gc
import warnings
import joblib
import numpy as np
import pandas as pd
import torch
import multiprocessing as mp
from multiprocessing import Pool, Manager

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from sklearn.linear_model            import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection         import train_test_split
from sklearn.metrics                 import (accuracy_score, f1_score,
                                             classification_report,
                                             confusion_matrix)
from sklearn.preprocessing           import StandardScaler
from transformers                    import AutoTokenizer, AutoModel
from tqdm                            import tqdm

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_CSV     = os.path.join(BASE_DIR, "data", "processed", "train.csv")
MODEL_DIR     = os.path.join(BASE_DIR, "models")
REPORT_CSV    = os.path.join(BASE_DIR, "data", "processed",
                              "model_comparison.csv")

MAX_LENGTH    = 128
BATCH_SIZE    = 8
TEXT_TRUNCATE = 500
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
# ───────────────────────────────────────────────────────────────────────────────

# ── Sequential models (run one at a time) ──────────────────────────────────────
SEQUENTIAL_MODELS = {
    "TF-IDF + LR (Baseline)": {
        "type"      : "tfidf",
        "model_name": None,
    },
    "BERT + LR": {
        "type"      : "bert",
        "model_name": "bert-base-uncased",
    },
    "BanglishBERT + LR": {
        "type"      : "bert",
        "model_name": "sagorsarker/bangla-bert-base",
    },
}

# ── Parallel models (run simultaneously) ───────────────────────────────────────
PARALLEL_MODELS = {
    "RoBERTa + LR": {
        "type"      : "bert",
        "model_name": "roberta-base",
    },
    "DistilBERT + LR": {
        "type"      : "bert",
        "model_name": "distilbert-base-uncased",
    },
    "DeBERTa + LR": {
        "type"      : "bert",
        "model_name": "microsoft/deberta-v3-small",
    },
    "Logistic Regression Only": {
        "type"      : "lr_only",
        "model_name": None,
    },
}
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

    print(f"   Labeled rows: {len(df)}")
    print(f"   Allowed   : {(df['label']==1).sum()}")
    print(f"   Dismissed : {(df['label']==0).sum()}")

    return df


def split_data(df):
    """Split into train/test sets."""
    X = df["text"].tolist()
    y = df["label"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = 0.2,
        random_state = 42,
        stratify     = y
    )
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")
    return X_train, X_test, y_train, y_test


# ── TF-IDF Extraction ──────────────────────────────────────────────────────────

def extract_tfidf_features(X_train, X_test):
    tfidf = TfidfVectorizer(
        max_features  = 10000,
        ngram_range   = (1, 2),
        sublinear_tf  = True,
        min_df        = 0.01,
        max_df        = 0.90,
        strip_accents = "unicode",
        analyzer      = "word"
    )
    X_train_feat = tfidf.fit_transform(X_train)
    X_test_feat  = tfidf.transform(X_test)
    return X_train_feat, X_test_feat


# ── BERT Embedding Extraction ──────────────────────────────────────────────────

def get_bert_embeddings(texts, model_name, batch_size=BATCH_SIZE):
    texts = [t[:TEXT_TRUNCATE] for t in texts]

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name)
    model = model.to(DEVICE)
    model.eval()

    all_embeddings = []

    for i in range(0, len(texts), batch_size):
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

    del model
    del tokenizer
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return np.vstack(all_embeddings)


# ── Classifier Training ────────────────────────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test):
    if not hasattr(X_train, "toarray"):
        scaler  = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test  = scaler.transform(X_test)

    clf = LogisticRegression(
        C            = 1.0,
        max_iter     = 5000,
        solver       = "lbfgs",
        class_weight = "balanced",
        random_state = 42
    )
    clf.fit(X_train, y_train)

    y_pred  = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1       = f1_score(y_test, y_pred, average="weighted")
    report   = classification_report(
        y_test, y_pred,
        target_names  = ["Dismissed", "Allowed"],
        zero_division = 0
    )
    cm = confusion_matrix(y_test, y_pred)

    correct_mask   = (y_pred == np.array(y_test))
    avg_confidence = float(np.mean(np.max(y_proba, axis=1)))
    correct_conf   = float(np.mean(
        np.max(y_proba, axis=1)[correct_mask])) \
        if correct_mask.sum() > 0 else 0.0
    incorrect_conf = float(np.mean(
        np.max(y_proba, axis=1)[~correct_mask])) \
        if (~correct_mask).sum() > 0 else 0.0

    return {
        "classifier"      : clf,
        "accuracy"        : round(accuracy, 4),
        "f1_score"        : round(f1, 4),
        "avg_confidence"  : round(avg_confidence, 4),
        "correct_conf"    : round(correct_conf, 4),
        "incorrect_conf"  : round(incorrect_conf, 4),
        "report"          : report,
        "confusion_matrix": cm.tolist(),
    }


# ── Single model runner (used for both sequential and parallel) ────────────────

def run_single_model(args):
    """
    Runs a single model and returns results.
    Designed to work both sequentially and in parallel processes.
    """
    model_label, config, X_train, X_test, y_train, y_test = args

    warnings.filterwarnings("ignore")
    start_time = time.time()

    try:
        if config["type"] == "tfidf":
            X_train_feat, X_test_feat = extract_tfidf_features(
                X_train, X_test)

        elif config["type"] == "lr_only":
            # Logistic Regression with TF-IDF but no BERT
            # Uses same features as baseline for fair comparison
            X_train_feat, X_test_feat = extract_tfidf_features(
                X_train, X_test)

        elif config["type"] == "bert":
            X_train_feat = get_bert_embeddings(
                X_train, config["model_name"])
            gc.collect()
            X_test_feat = get_bert_embeddings(
                X_test, config["model_name"])
            gc.collect()

        metrics = train_and_evaluate(
            X_train_feat, X_test_feat,
            y_train, y_test
        )

        elapsed = round(time.time() - start_time, 1)

        return {
            "model"          : model_label,
            "accuracy"       : metrics["accuracy"],
            "f1_score"       : metrics["f1_score"],
            "avg_confidence" : metrics["avg_confidence"],
            "correct_conf"   : metrics["correct_conf"],
            "incorrect_conf" : metrics["incorrect_conf"],
            "training_time_s": elapsed,
            "report"         : metrics["report"],
            "status"         : "success"
        }

    except Exception as e:
        elapsed = round(time.time() - start_time, 1)
        return {
            "model"          : model_label,
            "accuracy"       : 0.0,
            "f1_score"       : 0.0,
            "avg_confidence" : 0.0,
            "correct_conf"   : 0.0,
            "incorrect_conf" : 0.0,
            "training_time_s": elapsed,
            "report"         : "",
            "status"         : f"failed: {str(e)}"
        }
    finally:
        gc.collect()


# ── Main ───────────────────────────────────────────────────────────────────────

def run_comparison():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("=" * 70)
    print("  RagTax — Model Comparison")
    print(f"  Device       : {DEVICE}")
    print(f"  Max Length   : {MAX_LENGTH} tokens")
    print(f"  Batch Size   : {BATCH_SIZE}")
    print(f"  Text Truncate: {TEXT_TRUNCATE} characters")
    print("=" * 70)

    # Load and split data
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    all_results = []
    best_acc    = 0.0
    best_name   = ""

    # ── PHASE 1: Sequential models ─────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PHASE 1 — Sequential Models")
    print("  (BERT, BanglishBERT run one at a time to save memory)")
    print("=" * 70)

    for model_label, config in SEQUENTIAL_MODELS.items():
        print(f"\n{'─' * 70}")
        print(f"  Running: {model_label}")
        print(f"{'─' * 70}")

        args   = (model_label, config, X_train, X_test, y_train, y_test)
        result = run_single_model(args)

        print(f"\n   Results for: {model_label}")
        print(f"   Accuracy       : {result['accuracy']:.4f} "
              f"({result['accuracy']*100:.1f}%)")
        print(f"   F1 Score       : {result['f1_score']:.4f}")
        print(f"   Avg Confidence : {result['avg_confidence']*100:.1f}%")
        print(f"   Correct Conf   : {result['correct_conf']*100:.1f}%")
        print(f"   Incorrect Conf : {result['incorrect_conf']*100:.1f}%")
        print(f"   Training Time  : {result['training_time_s']}s")
        print(f"   Status         : {result['status']}")
        if result["report"]:
            print(f"\n{result['report']}")

        if result["accuracy"] > best_acc:
            best_acc  = result["accuracy"]
            best_name = model_label

        all_results.append(result)
        gc.collect()

    # ── PHASE 2: Parallel models ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  PHASE 2 — Parallel Models")
    print("  (RoBERTa, DistilBERT, DeBERTa, LR running simultaneously)")
    print("=" * 70)

    # Build args list for parallel execution
    parallel_args = [
        (label, config, X_train, X_test, y_train, y_test)
        for label, config in PARALLEL_MODELS.items()
    ]

    # Number of parallel processes
    # Use min of 4 or number of CPU cores available
    num_processes = min(4, mp.cpu_count())
    print(f"\n  Launching {len(parallel_args)} models across "
          f"{num_processes} processes ...")
    print(f"  CPU cores available: {mp.cpu_count()}")
    print(f"  This will take several minutes ...\n")

    parallel_start = time.time()

    # Run models in parallel using multiprocessing Pool
    with Pool(processes=num_processes) as pool:
        parallel_results = pool.map(run_single_model, parallel_args)

    parallel_elapsed = round(time.time() - parallel_start, 1)
    print(f"\n  All parallel models completed in {parallel_elapsed}s")

    # Print parallel results
    for result in parallel_results:
        print(f"\n{'─' * 70}")
        print(f"  Results for: {result['model']}")
        print(f"{'─' * 70}")
        print(f"   Accuracy       : {result['accuracy']:.4f} "
              f"({result['accuracy']*100:.1f}%)")
        print(f"   F1 Score       : {result['f1_score']:.4f}")
        print(f"   Avg Confidence : {result['avg_confidence']*100:.1f}%")
        print(f"   Correct Conf   : {result['correct_conf']*100:.1f}%")
        print(f"   Incorrect Conf : {result['incorrect_conf']*100:.1f}%")
        print(f"   Training Time  : {result['training_time_s']}s")
        print(f"   Status         : {result['status']}")
        if result["report"]:
            print(f"\n{result['report']}")

        if result["accuracy"] > best_acc:
            best_acc  = result["accuracy"]
            best_name = result["model"]

        all_results.append(result)

    # ── Final comparison table ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL COMPARISON TABLE")
    print("=" * 70)

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values("accuracy", ascending=False)

    print(f"\n{'Model':<30} {'Accuracy':>10} {'F1':>8} "
          f"{'Confidence':>12} {'Time':>8} {'Status':>10}")
    print("-" * 80)

    for _, row in results_df.iterrows():
        marker = " <-- BEST" if row["model"] == best_name else ""
        status = "OK" if row["status"] == "success" else "FAILED"
        print(
            f"{row['model']:<30} "
            f"{row['accuracy']*100:>9.1f}% "
            f"{row['f1_score']*100:>7.1f}% "
            f"{row['avg_confidence']*100:>11.1f}% "
            f"{row['training_time_s']:>7.1f}s "
            f"{status:>10}"
            f"{marker}"
        )

    print("\n" + "=" * 70)
    print(f"  BEST MODEL : {best_name}")
    print(f"  ACCURACY   : {best_acc*100:.1f}%")
    print("=" * 70)

    # ── Save report ────────────────────────────────────────────────────────────
    save_df = results_df.drop(columns=["report"], errors="ignore")
    save_df.to_csv(REPORT_CSV, index=False)
    print(f"\n  Report saved to : {REPORT_CSV}")
    print(f"\n  Next step: use the best model in backend/classifier.py")


if __name__ == "__main__":
    # Required for multiprocessing on Windows
    mp.freeze_support()
    run_comparison()