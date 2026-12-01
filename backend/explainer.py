"""
explainer.py
------------
Generates detailed natural language explanations for predictions.
Explains WHY a case was predicted as Allowed or Dismissed.
"""

from typing import List, Dict
import re


def extract_legal_factors(text: str) -> dict:
    """
    Extract key legal factors from the case description
    that influenced the prediction.
    """
    text_lower = text.lower()
    factors    = {
        "allowed_factors"  : [],
        "dismissed_factors": []
    }

    # ── Factors that push toward ALLOWED ──────────────────────────────────────

    if re.search(r"ex.?parte|without notice|no notice|"
                 r"proper notice", text_lower):
        factors["allowed_factors"].append(
            "The assessment was conducted ex-parte without "
            "giving proper notice — a violation of natural "
            "justice principles"
        )

    if re.search(r"exempt|exemption|sixth schedule|"
                 r"tax.?free|sro", text_lower):
        factors["allowed_factors"].append(
            "The income may be exempt from tax under the "
            "Income Tax Ordinance 1984 exemption provisions"
        )

    if re.search(r"double taxation|tax treaty|"
                 r"avoidance agreement", text_lower):
        factors["allowed_factors"].append(
            "Double taxation avoidance agreement provisions "
            "may protect against this tax demand"
        )

    if re.search(r"refund|excess.*tax|overpaid|"
                 r"advance tax.*paid", text_lower):
        factors["allowed_factors"].append(
            "Advance tax was overpaid and the taxpayer is "
            "legally entitled to a refund"
        )

    if re.search(r"all.*document|proper.*record|"
                 r"complete.*evidence|bank statement", text_lower):
        factors["allowed_factors"].append(
            "Complete documentation and proper records were "
            "maintained supporting the taxpayer's position"
        )

    if re.search(r"procedural.*irregularit|"
                 r"improper.*procedure|"
                 r"violation.*procedure", text_lower):
        factors["allowed_factors"].append(
            "Procedural irregularities in the assessment "
            "process may invalidate the tax demand"
        )

    if re.search(r"best judgment.*without|"
                 r"arbitrary.*assessment", text_lower):
        factors["allowed_factors"].append(
            "The best judgment assessment was made without "
            "proper basis — grounds for appeal"
        )

    if re.search(r"export|garment|readymade", text_lower):
        factors["allowed_factors"].append(
            "Export income may qualify for tax exemption "
            "under Bangladesh tax law provisions"
        )

    if re.search(r"ngo|non.?governmental|charity|"
                 r"donor.*grant", text_lower):
        factors["allowed_factors"].append(
            "NGO income from foreign donations may be "
            "exempt from income tax under Sixth Schedule"
        )

    if re.search(r"tin|registered.*nbr|"
                 r"properly.*filed|filed.*return", text_lower):
        factors["allowed_factors"].append(
            "Taxpayer has TIN registration and has been "
            "filing returns properly with NBR"
        )

    if re.search(r"appeal.*tribunal|taxes appellate|"
                 r"appellate tribunal", text_lower):
        factors["allowed_factors"].append(
            "Case has been properly appealed to the "
            "Taxes Appellate Tribunal following due process"
        )

    # ── Factors that push toward DISMISSED ────────────────────────────────────

    if re.search(r"conceal|suppress|hidden.*income|"
                 r"undisclosed.*income", text_lower):
        factors["dismissed_factors"].append(
            "Concealment or suppression of income is a "
            "serious violation under the Income Tax "
            "Ordinance 1984 and Anti-Corruption Act"
        )

    if re.search(r"disproportionate|beyond.*known.*source|"
                 r"wealth.*statement.*discrepan", text_lower):
        factors["dismissed_factors"].append(
            "Assets disproportionate to known income sources "
            "strongly indicate tax evasion"
        )

    if re.search(r"fake.*invoice|false.*document|"
                 r"forged|double.*account|two.*set.*account",
                 text_lower):
        factors["dismissed_factors"].append(
            "Use of fake invoices or fraudulent documents "
            "constitutes tax fraud — courts rarely allow "
            "such appeals"
        )

    if re.search(r"not.*file|failed.*file|"
                 r"did not file|no.*return", text_lower):
        factors["dismissed_factors"].append(
            "Failure to file income tax returns is a "
            "serious violation with little grounds for appeal"
        )

    if re.search(r"collect.*vat.*not.*deposit|"
                 r"undeposited.*vat|vat.*evasion", text_lower):
        factors["dismissed_factors"].append(
            "Collecting VAT from customers and failing to "
            "deposit it with NBR is a serious offence"
        )

    if re.search(r"no.*explanation|cannot.*explain|"
                 r"no.*evidence|unable.*justify", text_lower):
        factors["dismissed_factors"].append(
            "Inability to provide satisfactory explanation "
            "for financial discrepancies weakens the appeal"
        )

    if re.search(r"anti.?corruption|acc|"
                 r"corruption commission", text_lower):
        factors["dismissed_factors"].append(
            "Anti-Corruption Commission involvement indicates "
            "serious financial misconduct allegations"
        )

    if re.search(r"penalty.*evad|deliberate.*evad|"
                 r"intentional.*evad", text_lower):
        factors["dismissed_factors"].append(
            "Evidence of deliberate tax evasion significantly "
            "reduces chances of a successful appeal"
        )

    if re.search(r"two.*account|double.*book|"
                 r"parallel.*record", text_lower):
        factors["dismissed_factors"].append(
            "Maintaining two sets of accounts is clear "
            "evidence of deliberate tax fraud"
        )

    return factors


def generate_why_explanation(
    prediction    : str,
    confidence    : float,
    factors       : dict,
    similar_cases : List[Dict]
) -> str:
    """
    Generate a detailed WHY explanation for the prediction.
    """
    is_allowed      = prediction == "Allowed"
    outcome_text    = "ALLOWED" if is_allowed else "DISMISSED"
    primary_factors = (factors["allowed_factors"]
                       if is_allowed
                       else factors["dismissed_factors"])
    counter_factors = (factors["dismissed_factors"]
                       if is_allowed
                       else factors["allowed_factors"])

    # Confidence description
    if confidence >= 0.80:
        conf_desc = "very strong"
    elif confidence >= 0.65:
        conf_desc = "moderate"
    else:
        conf_desc = "weak"

    lines = []

    # Opening
    lines.append(
        f"PREDICTED OUTCOME: {outcome_text} "
        f"({confidence*100:.0f}% confidence — "
        f"{conf_desc} signal)\n"
    )

    # Why this outcome
    if primary_factors:
        lines.append(
            f"WHY THIS CASE IS LIKELY {outcome_text}:"
        )
        for i, factor in enumerate(primary_factors[:4], 1):
            lines.append(f"  {i}. {factor}")
        lines.append("")
    else:
        lines.append(
            f"WHY THIS CASE IS LIKELY {outcome_text}:"
        )
        if is_allowed:
            lines.append(
                "  1. The case description contains legal "
                "arguments that align with historically "
                "successful appeals in Bangladesh tax courts"
            )
            lines.append(
                "  2. Similar past cases with comparable "
                "legal arguments were resolved in favor "
                "of the taxpayer"
            )
        else:
            lines.append(
                "  1. The case description contains elements "
                "that align with historically unsuccessful "
                "appeals in Bangladesh tax courts"
            )
            lines.append(
                "  2. Similar past cases with comparable "
                "circumstances resulted in dismissal"
            )
        lines.append("")

    # Counter factors
    if counter_factors:
        counter_label = (
            "RISKS THAT COULD LEAD TO DISMISSAL"
            if is_allowed
            else "FACTORS THAT COULD SUPPORT APPEAL"
        )
        lines.append(f"{counter_label}:")
        for i, factor in enumerate(counter_factors[:2], 1):
            lines.append(f"  {i}. {factor}")
        lines.append("")

    # Similar cases
    relevant = [
        c for c in similar_cases
        if c["outcome"].lower() in (
            ["allowed", "win"] if is_allowed
            else ["dismissed", "lose"]
        )
    ]
    if relevant:
        lines.append("SIMILAR PAST CASES:")
        for i, case in enumerate(relevant[:3], 1):
            sim     = round(case.get("similarity", 0) * 100)
            outcome = case["outcome"].upper()
            lines.append(
                f"  {i}. Case #{case['case_id']} — "
                f"{outcome} ({sim}% similar)"
            )
        lines.append("")

    # Legal recommendation
    if is_allowed:
        lines.append(
            "RECOMMENDATION: Your case has strong legal "
            "grounds based on historical precedents. Ensure "
            "all documentation is properly organized. "
            "Highlight procedural violations clearly to the "
            "Taxes Appellate Tribunal. Present evidence of "
            "proper tax compliance with NBR."
        )
    else:
        lines.append(
            "RECOMMENDATION: Your case faces significant "
            "legal challenges based on historical precedents. "
            "Consider consulting a qualified tax attorney "
            "who can review specific details and advise on "
            "the best legal strategy. Gathering stronger "
            "documentary evidence may improve your position."
        )

    lines.append("")

    # Disclaimer
    lines.append(
        "WARNING: This analysis is generated by an AI "
        "system trained on historical Bangladesh tax cases. "
        "It does NOT constitute legal advice. Consult a "
        "qualified attorney for professional legal guidance."
    )

    return "\n".join(lines)


def generate_explanation(
    case_description: str,
    prediction      : str,
    confidence      : float,
    similar_cases   : List[Dict],
    win_prob        : float,
    lose_prob       : float
) -> str:
    """
    Main explanation function called by hybrid_engine.py
    """
    factors     = extract_legal_factors(case_description)
    explanation = generate_why_explanation(
        prediction    = prediction,
        confidence    = confidence,
        factors       = factors,
        similar_cases = similar_cases
    )
    return explanation