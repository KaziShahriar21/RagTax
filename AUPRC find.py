# pip install tqdm

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import (average_precision_score,
                             precision_recall_curve,
                             auc)
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
from sklearn.exceptions import InconsistentVersionWarning

# Suppress the version warning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# ── Load model and scaler ──────────────────────────────────────────────────────
clf = joblib.load("models/roberta_classifier.pkl")
scaler = joblib.load("models/roberta_scaler.pkl")
info = joblib.load("models/roberta_info.pkl")

print("Model loaded.")
print(f"Classes: {clf.classes_}")

# Fix for scikit-learn version difference
if not hasattr(clf, 'multi_class'):
    if hasattr(clf, '_multi_class'):
        clf.multi_class = clf._multi_class
    else:
        clf.multi_class = 'ovr'

# ── Load all data ──────────────────────────────────────────────────────────────
df = pd.read_csv("data/processed/train.csv")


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

TAX_KEYWORDS = [
    "income tax", "vat", "customs duty",
    "nbr", "national board of revenue",
    "tax ordinance", "commissioner of taxes",
    "taxes appellate tribunal", "tax demand",
    "assessment order", "tax evasion",
    "concealment", "wealth statement",
    "advance tax", "income tax ordinance",
    "deputy commissioner of taxes",
]


def is_tax(text):
    return any(kw in str(text).lower()
               for kw in TAX_KEYWORDS)


df = df[df["case_description"].apply(is_tax)]
df["text"] = df["case_description"].str.lower()

print(f"\n{'=' * 60}")
print(f"  TOTAL DATASET")
print(f"{'=' * 60}")
print(f"Total cases: {len(df)}")
print(f"Allowed  (class 1): {(df['label'] == 1).sum()} ({((df['label'] == 1).sum() / len(df)) * 100:.1f}%)")
print(f"Dismissed (class 0): {(df['label'] == 0).sum()} ({((df['label'] == 0).sum() / len(df)) * 100:.1f}%)")

X_all = df["text"].tolist()
y_all = df["label"].tolist()

# ── Load Legal-BERT ────────────────────────────────────────────────────────────
print("\nLoading Legal-BERT ...")
LEGAL_BERT = "nlpaueb/legal-bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(LEGAL_BERT, use_fast=True)
model = AutoModel.from_pretrained(LEGAL_BERT)
model.eval()


# ── Function to extract embeddings ────────────────────────────────────────────
def get_embedding(text):
    encoded = tokenizer(
        [text[:1000]],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    with torch.no_grad():
        output = model(**encoded)
    mask = encoded["attention_mask"]
    tok = output.last_hidden_state
    exp = mask.unsqueeze(-1).expand(tok.size()).float()
    sum_e = torch.sum(tok * exp, 1)
    sum_m = torch.clamp(exp.sum(1), min=1e-9)
    return (sum_e / sum_m).numpy()


# Extract embeddings for ALL cases once (to avoid recomputing)
print("\nExtracting embeddings for all cases (this will take a few minutes)...")
X_all_emb = []
for text in tqdm(X_all, desc="Processing all cases", unit="case"):
    emb = get_embedding(text)
    X_all_emb.append(emb[0])

X_all_emb = np.array(X_all_emb)
X_all_sc = scaler.transform(X_all_emb)

print(f"\nEmbeddings shape: {X_all_sc.shape}")

# ── Test on 5 different random 30% splits ─────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"  TESTING ON 5 DIFFERENT RANDOM 30% SPLITS")
print(f"{'=' * 60}")

n_splits = 5
test_size = 0.30
random_seeds = [42, 123, 456, 789, 101112]  # Different seeds for variety

results = {
    'auprc': [],
    'pr_auc': [],
    'accuracy': [],
    'test_size': []
}

print(f"\nRunning {n_splits} random splits with {test_size * 100:.0f}% test size...\n")

for i, random_state in enumerate(random_seeds, 1):
    print(f"\n--- Split {i}/{n_splits} (random_seed={random_state}) ---")

    # Split data
    _, X_test, _, y_test = train_test_split(
        X_all_sc, y_all,
        test_size=test_size,
        random_state=random_state,
        stratify=y_all  # Maintain class balance
    )

    print(f"Test set size: {len(X_test)} cases")
    print(f"  Allowed: {sum(y_test)} ({sum(y_test) / len(y_test) * 100:.1f}%)")
    print(f"  Dismissed: {len(y_test) - sum(y_test)} ({(len(y_test) - sum(y_test)) / len(y_test) * 100:.1f}%)")

    # Get predictions
    classes = clf.classes_.tolist()
    win_idx = classes.index(1)

    try:
        y_scores = clf.predict_proba(X_test)[:, win_idx]
    except AttributeError:
        if hasattr(clf, 'decision_function'):
            decisions = clf.decision_function(X_test)
            y_scores = 1 / (1 + np.exp(-decisions))
        else:
            raise

    y_true = np.array(y_test)
    y_pred = clf.predict(X_test)

    # Calculate metrics
    auprc = average_precision_score(y_true, y_scores)
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall, precision)
    accuracy = (y_pred == y_true).mean()

    # Store results
    results['auprc'].append(auprc)
    results['pr_auc'].append(pr_auc)
    results['accuracy'].append(accuracy)
    results['test_size'].append(len(X_test))

    # Display split results
    print(f"\n  Results for this split:")
    print(f"    AUPRC: {auprc:.4f} ({auprc * 100:.1f}%)")
    print(f"    PR-AUC: {pr_auc:.4f} ({pr_auc * 100:.1f}%)")
    print(f"    Accuracy: {accuracy:.4f} ({accuracy * 100:.1f}%)")

# ── Calculate and display averages ────────────────────────────────────────────
print(f"\n{'=' * 60}")
print(f"  SUMMARY ACROSS {n_splits} SPLITS (each {test_size * 100:.0f}% test)")
print(f"{'=' * 60}")

auprc_mean = np.mean(results['auprc'])
auprc_std = np.std(results['auprc'])
auprc_min = np.min(results['auprc'])
auprc_max = np.max(results['auprc'])

pr_auc_mean = np.mean(results['pr_auc'])
pr_auc_std = np.std(results['pr_auc'])

accuracy_mean = np.mean(results['accuracy'])
accuracy_std = np.std(results['accuracy'])

print(f"\nAUPRC (Average Precision):")
print(f"  Mean:  {auprc_mean:.4f} ({auprc_mean * 100:.1f}%)")
print(f"  Std:   {auprc_std:.4f} ({auprc_std * 100:.1f}%)")
print(f"  Range: {auprc_min:.4f} - {auprc_max:.4f}")
print(f"  95% CI: [{auprc_mean - 1.96 * auprc_std:.4f}, {auprc_mean + 1.96 * auprc_std:.4f}]")

print(f"\nPR-AUC:")
print(f"  Mean:  {pr_auc_mean:.4f} ({pr_auc_mean * 100:.1f}%)")
print(f"  Std:   {pr_auc_std:.4f} ({pr_auc_std * 100:.1f}%)")

print(f"\nAccuracy:")
print(f"  Mean:  {accuracy_mean:.4f} ({accuracy_mean * 100:.1f}%)")
print(f"  Std:   {accuracy_std:.4f} ({accuracy_std * 100:.1f}%)")

# Baseline (random classifier)
baseline = sum(y_all) / len(y_all)
print(f"\nBaseline (random classifier): {baseline:.4f} ({baseline * 100:.1f}%)")
print(f"Improvement over baseline: {(auprc_mean - baseline) * 100:.1f}%")

# Interpretation
print(f"\n{'=' * 60}")
print(f"  INTERPRETATION")
print(f"{'=' * 60}")

if auprc_mean >= 0.80:
    print(f"  EXCELLENT — Model is very good and consistent")
elif auprc_mean >= 0.70:
    print(f"  GOOD — Model performs well")
elif auprc_mean >= 0.60:
    print(f"  FAIR — Model is better than random")
else:
    print(f"  POOR — Model needs improvement")

if auprc_std < 0.03:
    print(f"  VERY STABLE — Results are consistent across splits")
elif auprc_std < 0.05:
    print(f"  STABLE — Moderate variation across splits")
else:
    print(f"  UNSTABLE — High variation, consider more data or different model")

print(f"\nConfidence in results: {'HIGH' if auprc_std < 0.05 else 'MEDIUM' if auprc_std < 0.08 else 'LOW'}")
print(f"{'=' * 60}")

# Optional: Save results to file
# results_df = pd.DataFrame(results)
# results_df.to_csv("auprc_5splits_results.csv", index=False)
# print(f"\n✓ Results saved to 'auprc_5splits_results.csv'")