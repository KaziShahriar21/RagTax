"""
scripts/label_unknowns.py
--------------------------
Re-reads PDFs with Unknown outcome and tries to determine
the outcome using improved pattern matching.

No API key required — runs fully offline.

Run this AFTER pdf_to_csv.py and BEFORE train.py:
    python scripts/label_unknowns.py
"""

import os
import sys
import fitz  # PyMuPDF
import pandas as pd
from tqdm import tqdm

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR   = os.path.join(BASE_DIR, "data", "pdfs")
TRAIN_CSV = os.path.join(BASE_DIR, "data", "processed", "train.csv")
SCAN_TAIL = 3000    # Characters from the END of PDF (verdicts are here)
SCAN_HEAD = 1000    # Characters from the START (some PDFs state outcome early)
# ───────────────────────────────────────────────────────────────────────────────


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract full text from a PDF."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip()
    except Exception:
        return ""


def detect_outcome_enhanced(text: str) -> str:
    """
    Enhanced outcome detection using a much wider set of patterns.
    Scans both the end and beginning of the text.
    """
    if not text:
        return "Unknown"

    text_lower = text.lower()

    # Focus on the tail (verdict section) + head (summary section)
    tail     = text_lower[-SCAN_TAIL:]
    head     = text_lower[:SCAN_HEAD]
    combined = tail + " " + head

    # ── REMANDED ──────────────────────────────────────────────────────────────
    remanded_patterns = [
        "remanded back", "remanded to", "matter remanded",
        "case remanded", "sent back for fresh", "sent back to",
        "remand the case", "remanded for", "remanded with direction",
        "set aside and remanded", "matter is remanded",
    ]
    if any(p in combined for p in remanded_patterns):
        return "Remanded"

    # ── PARTIALLY ALLOWED ─────────────────────────────────────────────────────
    partial_patterns = [
        "partly allowed", "partially allowed", "allowed in part",
        "partly dismissed", "partially dismissed",
        "allowed to the extent", "modified and allowed",
        "allowed with modification", "appeal is partly",
        "petition is partly",
    ]
    if any(p in combined for p in partial_patterns):
        return "Partially Allowed"

    # ── ALLOWED ───────────────────────────────────────────────────────────────
    allowed_patterns = [
        "appeal is allowed", "appeal allowed",
        "rule is made absolute", "rule made absolute",
        "rule absolute", "petition is allowed", "petition allowed",
        "application is allowed", "application allowed",
        "appeal succeeds", "appeal is hereby allowed",
        "the appeal be allowed", "we allow the appeal",
        "is allowed with costs", "allowed without costs",
        "allowed with costs",
        "judgment in favour of the appellant",
        "decided in favour of the appellant",
        "in favour of the petitioner",
        "in favour of the appellant",
        "order in favour of the appellant",
        "the appellant succeeds",
        "the petitioner succeeds",
        "order of the tribunal is set aside",
        "order of the commissioner is set aside",
        "assessment order is set aside",
        "tax demand is set aside",
        "impugned order is set aside",
        "impugned assessment is set aside",
        "relief is granted",
        "writ petition is allowed",
        "tax appeal is allowed",
    ]
    if any(p in combined for p in allowed_patterns):
        return "Allowed"

    # ── DISMISSED ─────────────────────────────────────────────────────────────
    dismissed_patterns = [
        "rule is discharged", "rule discharged",
        "rule fails", "rule fails and discharged",
        "fails and discharged", "rule is dismissed",
        "appeal is dismissed", "appeal dismissed",
        "petition is dismissed", "petition dismissed",
        "application is dismissed", "application dismissed",
        "writ petition is dismissed",
        "tax appeal is dismissed",
        "appeal is hereby dismissed",
        "we dismiss the appeal",
        "the appeal be dismissed",
        "dismissed with costs", "dismissed without costs",
        "no merit in this rule", "no merit in the appeal",
        "no merit in this appeal",
        "no merit in the petition",
        "judgment against the appellant",
        "against the petitioner",
        "the appellant fails",
        "the petitioner fails",
        "upheld the assessment",
        "upheld the tax demand",
        "upheld the order of the commissioner",
        "upheld the order of the tribunal",
        "confirmed the assessment",
        "assessment is upheld",
        "tax demand is upheld",
        "impugned order is upheld",
        "impugned order is maintained",
        "impugned assessment is upheld",
        "order is affirmed",
        "order is maintained",
    ]
    if any(p in combined for p in dismissed_patterns):
        return "Dismissed"

    # ── SECONDARY SCAN — search full text if still unknown ────────────────────
    if any(p in text_lower for p in allowed_patterns):
        return "Allowed"
    if any(p in text_lower for p in dismissed_patterns):
        return "Dismissed"
    if any(p in text_lower for p in partial_patterns):
        return "Partially Allowed"
    if any(p in text_lower for p in remanded_patterns):
        return "Remanded"

    return "Unknown"


def label_unknowns():
    # ── Load train.csv ─────────────────────────────────────────────────────────
    if not os.path.exists(TRAIN_CSV):
        print(f"ERROR: {TRAIN_CSV} not found. Run pdf_to_csv.py first.")
        sys.exit(1)

    df = pd.read_csv(TRAIN_CSV)
    print(f"Loaded train.csv: {len(df)} total rows")

    # ── Find Unknown rows ──────────────────────────────────────────────────────
    unknown_mask = df["outcome"].str.strip().str.lower() == "unknown"
    unknown_df   = df[unknown_mask]
    print(f"Found {len(unknown_df)} rows with Unknown outcome\n")

    if len(unknown_df) == 0:
        print("No Unknown outcomes found. Nothing to do!")
        sys.exit(0)

    # ── Process each Unknown row ───────────────────────────────────────────────
    labeled       = 0
    still_unknown = 0
    no_pdf        = 0

    outcome_counts = {
        "Allowed": 0, "Dismissed": 0,
        "Partially Allowed": 0, "Remanded": 0
    }

    for idx, row in tqdm(unknown_df.iterrows(), total=len(unknown_df),
                         desc="Re-scanning PDFs"):
        case_id  = str(row["case_id"])
        pdf_path = os.path.join(PDF_DIR, f"{case_id}.pdf")

        # Get text from PDF or fall back to case_description column
        if os.path.exists(pdf_path):
            text = extract_text_from_pdf(pdf_path)
        else:
            text = str(row.get("case_description", ""))
            no_pdf += 1

        if not text:
            still_unknown += 1
            continue

        # Detect outcome with enhanced patterns
        outcome = detect_outcome_enhanced(text)
        df.at[idx, "outcome"] = outcome

        if outcome == "Unknown":
            still_unknown += 1
        else:
            labeled += 1
            if outcome in outcome_counts:
                outcome_counts[outcome] += 1

    # ── Save updated CSV ───────────────────────────────────────────────────────
    df.to_csv(TRAIN_CSV, index=False, encoding="utf-8")

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n✅ Re-labeling complete!")
    print(f"   Successfully labeled : {labeled}")
    print(f"   Still Unknown        : {still_unknown}")
    print(f"   Used case_description (no PDF found): {no_pdf}")
    print(f"\n   Newly labeled breakdown:")
    for outcome, count in outcome_counts.items():
        print(f"     {outcome:20s} : {count}")
    print(f"\n📊 Full outcome distribution now:")
    print(df["outcome"].value_counts().to_dict())
    print(f"\n👉 Now re-run:")
    print(f"   python scripts/train.py")


if __name__ == "__main__":
    label_unknowns()