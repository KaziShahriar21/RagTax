"""
scripts/pdf_to_csv.py
---------------------
Converts all PDFs in data/pdfs/ into data/processed/train.csv
Auto-detects 4 attributes for outcome prediction.

Run this AFTER clean_pdfs.py and BEFORE ingest.py:
    python scripts/pdf_to_csv.py

Output CSV columns:
    - case_id                : filename without .pdf extension
    - case_description       : raw extracted text
    - case_description_clean : same as above (used by RAG pipeline)
    - outcome                : target label — what we are predicting
    - case_type              : type of tax case
    - court_level            : which court heard the case
    - legal_section          : laws and sections referenced

Workflow:
    1. Run clean_pdfs.py   →  removes off-topic PDFs
    2. Run this script     →  creates data/processed/train.csv
    3. Open the CSV        →  verify and correct auto-detected columns
    4. Run ingest.py       →  builds ChromaDB from the CSV
"""

import os
import sys
import re
import fitz  # PyMuPDF
import pandas as pd
from tqdm import tqdm
from collections import Counter

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR    = os.path.join(BASE_DIR, "data", "pdfs")
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "processed")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "train.csv")
# ───────────────────────────────────────────────────────────────────────────────


def extract_text_from_pdf(pdf_path: str) -> str:
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip()
    except Exception as e:
        print(f"  [WARNING] Skipping {os.path.basename(pdf_path)}: {e}")
        return ""


# ── ATTRIBUTE 1: OUTCOME (target label) ───────────────────────────────────────
def detect_outcome(text: str) -> str:
    tail = text.lower()[-2000:]

    if any(p in tail for p in ["remanded back", "remanded to",
                                "matter remanded", "case remanded"]):
        return "Remanded"
    if any(p in tail for p in ["partly allowed", "partially allowed",
                                "allowed in part", "partly dismissed"]):
        return "Partially Allowed"
    if any(p in tail for p in ["appeal allowed", "rule made absolute",
                                "rule is made absolute", "petition allowed",
                                "application allowed", "rule absolute",
                                "appeal is allowed", "appeal succeeds"]):
        return "Allowed"
    if any(p in tail for p in ["rule is discharged", "appeal dismissed",
                                "rule discharged", "rule fails",
                                "fails and discharged", "no merit",
                                "application dismissed", "petition dismissed"]):
        return "Dismissed"
    return "Unknown"


# ── ATTRIBUTE 2: CASE TYPE ─────────────────────────────────────────────────────
CASE_TYPE_PATTERNS = {
    "VAT"           : ["value added tax", "vat act", "mushak",
                       "supplementary duty"],
    "Customs"       : ["customs act", "customs duty",
                       "commissioner of customs", "import duty", "export duty"],
    "Income Tax"    : ["income tax ordinance", "income tax act", "income tax",
                       "commissioner of taxes", "deputy commissioner of taxes",
                       "taxes appellate tribunal", "return of income",
                       "assessment year", "income year", "tin"],
    "Corporate Tax" : ["corporate tax", "company tax",
                       "public limited", "private limited"],
    "Corruption/Tax": ["anti-corruption commission", "disproportionate to",
                       "wealth statement", "concealment of income",
                       "concealment of assets", "sources of income"],
    "Capital Gains" : ["capital gains", "capital gain tax"],
    "Stamp Duty"    : ["stamp duty", "stamp act"],
    "Excise"        : ["excise duty", "excise act"],
}

def detect_case_type(text: str) -> str:
    text_lower = text.lower()
    scores = {}
    for case_type, keywords in CASE_TYPE_PATTERNS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[case_type] = score
    return max(scores, key=scores.get) if scores else "Unknown"


# ── ATTRIBUTE 3: COURT LEVEL ───────────────────────────────────────────────────
def detect_court_level(text: str) -> str:
    text_lower = text.lower()
    if any(p in text_lower for p in ["appellate division",
                                      "chief justice", "full bench"]):
        return "Appellate Division"
    if any(p in text_lower for p in ["high court division",
                                      "high court", "hcd"]):
        return "High Court Division"
    if any(p in text_lower for p in ["taxes appellate tribunal",
                                      "tax tribunal"]):
        return "Taxes Appellate Tribunal"
    if "appellate tribunal" in text_lower:
        return "Appellate Tribunal"
    if any(p in text_lower for p in ["commissioner of taxes",
                                      "deputy commissioner"]):
        return "Tax Authority"
    return "Unknown"


# ── ATTRIBUTE 4: LEGAL SECTION ─────────────────────────────────────────────────
def detect_legal_section(text: str) -> str:
    text_lower = text.lower()

    laws = {
        "ITO 1984"          : ["income tax ordinance, 1984",
                               "income tax ordinance 1984", "ito 1984"],
        "VAT Act 1991"      : ["value added tax act, 1991",
                               "vat act, 1991", "vat act 1991"],
        "Customs Act 1969"  : ["customs act, 1969", "customs act 1969"],
        "Finance Act"       : ["finance act", "finance ordinance"],
        "ACC Act 2004"      : ["anti-corruption commission act, 2004",
                               "acc act"],
        "CrPC"              : ["code of criminal procedure", "crpc"],
        "Companies Act"     : ["companies act"],
    }

    found = [name for name, patterns in laws.items()
             if any(p in text_lower for p in patterns)]

    sections = re.findall(
        r'section[s]?\s+(\d+(?:\(\d+\))?(?:[a-z])?)', text_lower
    )
    if sections:
        top_sections = [f"s.{s}" for s, _ in Counter(sections).most_common(3)]
        found.extend(top_sections)

    return ", ".join(found[:5]) if found else "Unknown"


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def convert_pdfs_to_csv():
    if not os.path.exists(PDF_DIR):
        os.makedirs(PDF_DIR, exist_ok=True)
        print(f"ERROR: '{PDF_DIR}' was just created. Add your PDFs and re-run.")
        sys.exit(1)

    pdf_files = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    if not pdf_files:
        print(f"ERROR: No PDFs found in '{PDF_DIR}'.")
        sys.exit(1)

    print("=" * 60)
    print(f"Converting {len(pdf_files)} PDFs to train.csv ...")
    print("Auto-detecting: outcome, case_type, court_level, legal_section")
    print("=" * 60)

    records = []
    skipped = 0

    for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
        pdf_path = os.path.join(PDF_DIR, pdf_file)
        text = extract_text_from_pdf(pdf_path)

        if not text:
            skipped += 1
            continue

        records.append({
            "case_id"                : os.path.splitext(pdf_file)[0],
            "case_description"       : text,
            "case_description_clean" : text,
            "outcome"                : detect_outcome(text),
            "case_type"              : detect_case_type(text),
            "court_level"            : detect_court_level(text),
            "legal_section"          : detect_legal_section(text),
        })

    if not records:
        print("ERROR: No text could be extracted from any PDF.")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"\n✅ train.csv created successfully!")
    print(f"   PDFs converted : {len(records)}")
    print(f"   PDFs skipped   : {skipped}")
    print(f"   Saved to       : {OUTPUT_CSV}")
    print(f"\n📊 Auto-detection summary:")
    print(f"   outcome     : {df['outcome'].value_counts().to_dict()}")
    print(f"   case_type   : {df['case_type'].value_counts().to_dict()}")
    print(f"   court_level : {df['court_level'].value_counts().to_dict()}")
    print(f"\n👉 Next steps:")
    print(f"   1. Open '{OUTPUT_CSV}' and verify the auto-detected columns")
    print(f"   2. Correct any wrong values manually")
    print(f"   3. Run: python scripts/ingest.py")


if __name__ == "__main__":
    convert_pdfs_to_csv()