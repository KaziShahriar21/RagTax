"""
scripts/clean_pdfs.py
---------------------
Scans all PDFs in data/pdfs/ and filters out off-topic ones.
Topic: TAX LAW

- Relevant PDFs  → stay in data/pdfs/
- Off-topic PDFs → moved to data/pdfs_rejected/

Run this BEFORE pdf_to_csv.py:
    python scripts/clean_pdfs.py

How it works:
    1. Extracts text from first 2 pages of each PDF (fast, no full read)
    2. Scores the text against tax law keywords
    3. PDFs below the relevance threshold are moved to pdfs_rejected/
    4. Generates a report: data/processed/cleaning_report.csv
"""

import os
import sys
import shutil
import fitz  # PyMuPDF
import pandas as pd
from tqdm import tqdm

# ── Config ─────────────────────────────────────────────────────────────────────
# Always resolve paths relative to the project root (C:\RagTax)
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR         = os.path.join(BASE_DIR, "data", "pdfs")
REJECTED_DIR    = os.path.join(BASE_DIR, "data", "pdfs_rejected")
REPORT_DIR      = os.path.join(BASE_DIR, "data", "processed")
REPORT_PATH      = os.path.join(REPORT_DIR, "cleaning_report.csv")
SCAN_PAGES       = 3        # Number of pages to scan per PDF (faster than full read)
SCORE_THRESHOLD  = 2        # Minimum keyword hits to be considered relevant
# ───────────────────────────────────────────────────────────────────────────────

# ── Tax Law Keywords ───────────────────────────────────────────────────────────
# PDFs must contain at least SCORE_THRESHOLD of these to be kept
TAX_KEYWORDS = [
    # Core tax terms
    "tax", "taxation", "taxpayer", "taxable", "tax liability",
    "tax assessment", "tax evasion", "tax avoidance", "tax fraud",
    "tax return", "tax refund", "tax deduction", "tax exemption",
    "tax credit", "tax code", "tax authority", "tax tribunal",

    # Types of tax
    "income tax", "corporate tax", "capital gains tax", "vat",
    "value added tax", "sales tax", "property tax", "estate tax",
    "inheritance tax", "excise tax", "withholding tax", "payroll tax",
    "customs duty", "stamp duty",

    # Tax institutions & law
    "internal revenue", "irs", "hmrc", "nbr", "national board of revenue",
    "tax court", "tax commissioner", "tax office", "fiscal",
    "revenue authority", "finance act", "tax act", "tax ordinance",
    "tax regulation", "double taxation", "tax treaty",

    # Financial/accounting terms common in tax cases
    "gross income", "net income", "taxable income", "adjusted income",
    "deductible", "depreciation", "amortization", "revenue",
    "assessment order", "appeal", "penalty", "surcharge", "levy",
]

# ── Off-topic signal keywords (boosts rejection confidence) ───────────────────
OFFTOPIC_KEYWORDS = [
    "divorce", "custody", "marriage", "family court",
    "murder", "homicide", "assault", "criminal charges",
    "patent", "trademark", "copyright", "intellectual property",
    "immigration", "visa", "asylum", "deportation",
    "landlord", "tenant", "eviction", "lease agreement",
    "medical malpractice", "personal injury", "accident claim",
]


def extract_preview_text(pdf_path: str, max_pages: int = SCAN_PAGES) -> str:
    """Extract text from the first N pages of a PDF only (fast scan)."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            text += page.get_text()
        doc.close()
        return text.lower().strip()
    except Exception as e:
        return ""


def score_pdf(text: str) -> dict:
    """
    Score a PDF's relevance to tax law.
    Returns a dict with score, matched keywords, and verdict.
    """
    if not text:
        return {"score": 0, "matched": [], "offtopic_hits": [], "verdict": "rejected"}

    matched = [kw for kw in TAX_KEYWORDS if kw in text]
    offtopic_hits = [kw for kw in OFFTOPIC_KEYWORDS if kw in text]

    score = len(matched)

    # Penalize if strong off-topic signals and weak tax signals
    if len(offtopic_hits) > 2 and score < 4:
        verdict = "rejected"
    elif score >= SCORE_THRESHOLD:
        verdict = "relevant"
    else:
        verdict = "rejected"

    return {
        "score"        : score,
        "matched"      : ", ".join(matched[:10]),   # top 10 matched keywords
        "offtopic_hits": ", ".join(offtopic_hits),
        "verdict"      : verdict,
    }


def clean_pdfs():
    # ── Setup folders ──────────────────────────────────────────────────────────
    if not os.path.exists(PDF_DIR):
        print(f"ERROR: '{PDF_DIR}' not found. Add your PDFs there first.")
        sys.exit(1)

    os.makedirs(REJECTED_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR,   exist_ok=True)

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"ERROR: No PDFs found in '{PDF_DIR}'.")
        sys.exit(1)

    print("=" * 60)
    print(f"Scanning {len(pdf_files)} PDFs for tax law relevance ...")
    print(f"Threshold : {SCORE_THRESHOLD} keyword matches required")
    print(f"Scanning  : first {SCAN_PAGES} pages per PDF")
    print("=" * 60)

    # ── Scan each PDF ──────────────────────────────────────────────────────────
    report_rows = []
    kept = 0
    moved = 0
    failed = 0

    for pdf_file in tqdm(pdf_files, desc="Scanning PDFs"):
        pdf_path = os.path.join(PDF_DIR, pdf_file)

        # Extract preview text
        text = extract_preview_text(pdf_path)

        if not text:
            # Can't read PDF — move to rejected
            result = {"score": 0, "matched": "", "offtopic_hits": "", "verdict": "rejected"}
            failed += 1
        else:
            result = score_pdf(text)

        report_rows.append({
            "filename"      : pdf_file,
            "verdict"       : result["verdict"],
            "keyword_score" : result["score"],
            "matched_keywords": result["matched"],
            "offtopic_hits" : result["offtopic_hits"],
        })

        # ── Move rejected PDFs ─────────────────────────────────────────────────
        if result["verdict"] == "rejected":
            dest = os.path.join(REJECTED_DIR, pdf_file)
            shutil.move(pdf_path, dest)
            moved += 1
        else:
            kept += 1

    # ── Save report ────────────────────────────────────────────────────────────
    df = pd.DataFrame(report_rows)
    df = df.sort_values("keyword_score", ascending=False)
    df.to_csv(REPORT_PATH, index=False, encoding="utf-8")

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n✅ Cleaning complete!")
    print(f"   Relevant (kept)   : {kept} PDFs  → data/pdfs/")
    print(f"   Off-topic (moved) : {moved} PDFs  → data/pdfs_rejected/")
    print(f"   Unreadable        : {failed} PDFs")
    print(f"   Report saved to   : {REPORT_PATH}")
    print(f"\n👉 Review the report before proceeding.")
    print(f"   If any relevant PDFs were wrongly rejected, move them back to data/pdfs/")
    print(f"   Then run: python scripts/pdf_to_csv.py")


if __name__ == "__main__":
    clean_pdfs()