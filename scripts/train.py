"""
scripts/train.py
----------------
Run this once to train the classifier.
REQUIRES: data/processed/train.csv and test.csv (run data_processor.py first)

Usage: python scripts/train.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from data_processor import load_and_process, split_and_save
from classifier     import train

if __name__ == "__main__":
    print("=" * 60)
    print("STEP 1: Processing dataset ...")
    print("=" * 60)
    df = load_and_process()
    split_and_save(df)

    print("\n" + "=" * 60)
    print("STEP 2: Training classifier ...")
    print("=" * 60)
    metrics = train()

    print("\n✅ Training complete!")
    print(f"   Accuracy : {metrics['accuracy']:.4f}")
    print(f"   F1 Score : {metrics['f1_score']:.4f}")