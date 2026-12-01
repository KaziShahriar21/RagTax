"""
backend/session_analyzer.py
----------------------------
Analyzes user's prediction history to provide
agentic advice and warnings.

Features:
  - Detects repeated dismissals
  - Tracks emotion patterns
  - Provides attorney recommendation
  - Gives agentic insights
"""

from database import get_user_stats, get_user_predictions

# ── Thresholds ─────────────────────────────────────────────────────────────────
DISMISSAL_THRESHOLD    = 0.70   # 70%+ dismissed → recommend attorney
DISTRESS_THRESHOLD     = 0.50   # 50%+ distressed submissions
MIN_PREDICTIONS        = 3      # Need at least 3 predictions to analyze
ATTORNEY_THRESHOLD     = 7      # 7+ predictions with 70%+ dismissal
# ───────────────────────────────────────────────────────────────────────────────


def analyze_user_session(user_id: int) -> dict:
    """
    Analyze user's full prediction history and provide
    agentic advice.

    Returns:
        {
          "show_warning"        : True/False,
          "warning_type"        : "dismissal" / "distress" / "attorney",
          "warning_message"     : "...",
          "show_attorney_banner": True/False,
          "attorney_message"    : "...",
          "session_stats"       : {...},
          "agentic_insight"     : "..."
        }
    """
    stats = get_user_stats(user_id)
    total = stats.get("total", 0)

    result = {
        "show_warning"        : False,
        "warning_type"        : None,
        "warning_message"     : None,
        "show_attorney_banner": False,
        "attorney_message"    : None,
        "session_stats"       : stats,
        "agentic_insight"     : None
    }

    if total < MIN_PREDICTIONS:
        return result

    dismissed  = stats.get("dismissed", 0)
    allowed    = stats.get("allowed", 0)
    distress   = stats.get("distress_rate", 0)

    dismiss_rate = dismissed / total if total > 0 else 0
    allow_rate   = allowed  / total if total > 0 else 0

    # ── Check for repeated dismissals ──────────────────────────────────────────
    if dismiss_rate >= DISMISSAL_THRESHOLD:
        result["show_warning"]  = True
        result["warning_type"]  = "dismissal"
        result["warning_message"] = (
            f"Based on your {total} case submissions, "
            f"{int(dismiss_rate*100)}% have been predicted "
            f"as Dismissed. This pattern suggests your case "
            f"may face significant legal challenges."
        )

    # ── Check for emotional distress ───────────────────────────────────────────
    if distress >= DISTRESS_THRESHOLD:
        result["show_warning"]  = True
        result["warning_type"]  = "distress"
        result["warning_message"] = (
            "Our system has detected signs of stress or anxiety "
            "in your case descriptions. Please remember that "
            "legal situations can be resolved with proper "
            "professional guidance."
        )

    # ── Attorney recommendation ────────────────────────────────────────────────
    if (total >= ATTORNEY_THRESHOLD and
            dismiss_rate >= DISMISSAL_THRESHOLD):
        result["show_attorney_banner"] = True
        result["attorney_message"]     = (
            f"You have submitted {total} case variations and "
            f"{int(dismiss_rate*100)}% are predicted as "
            f"Dismissed. We strongly recommend consulting a "
            f"qualified tax attorney who can review the specific "
            f"details of your case and provide professional "
            f"legal advice."
        )

    # ── Agentic insight ────────────────────────────────────────────────────────
    result["agentic_insight"] = generate_agentic_insight(
        total, dismiss_rate, allow_rate,
        distress, stats
    )

    return result


def generate_agentic_insight(total: int,
                              dismiss_rate: float,
                              allow_rate: float,
                              distress_rate: float,
                              stats: dict) -> str:
    """Generate personalized agentic insight for the user."""

    if total < MIN_PREDICTIONS:
        return (
            "Submit more case descriptions to receive "
            "personalized insights about your legal situation."
        )

    avg_conf = stats.get("avg_confidence", 0)

    if dismiss_rate >= 0.80:
        return (
            f"After analyzing your {total} submissions, our AI "
            f"consistently predicts dismissal with "
            f"{avg_conf*100:.0f}% average confidence. "
            f"The legal arguments in your case descriptions "
            f"do not align well with successful historical cases. "
            f"Professional legal restructuring of your case "
            f"arguments may be necessary."
        )
    elif allow_rate >= 0.70:
        return (
            f"Excellent! After {total} submissions, "
            f"{int(allow_rate*100)}% are predicted as Allowed "
            f"with {avg_conf*100:.0f}% average confidence. "
            f"Your case has strong legal merit based on "
            f"historical precedents."
        )
    elif 0.40 <= dismiss_rate <= 0.60:
        return (
            f"After {total} submissions, your case shows "
            f"mixed predictions ({int(allow_rate*100)}% Allowed, "
            f"{int(dismiss_rate*100)}% Dismissed). "
            f"The outcome depends heavily on how you present "
            f"your legal arguments. Consider focusing on "
            f"tax ordinance sections and procedural irregularities."
        )
    else:
        return (
            f"Based on {total} submissions, our AI predicts "
            f"{int(allow_rate*100)}% chance of success. "
            f"Continue refining your case description for "
            f"more accurate predictions."
        )