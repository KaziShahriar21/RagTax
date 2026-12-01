"""
backend/emotion_detector.py
----------------------------
Detects user emotion from case description text.
Uses j-hartmann/emotion-english-distilroberta-base
— a pre-trained emotion classification model.

Emotions detected:
  anger, disgust, fear, joy, neutral, sadness, surprise

No API key required — runs fully locally.
"""

import os
from transformers import pipeline

# ── Config ─────────────────────────────────────────────────────────────────────
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
TEXT_TRUNCATE = 512
# ───────────────────────────────────────────────────────────────────────────────

# Singleton
_emotion_pipeline = None


def get_emotion_detector():
    """Load emotion detection model once and cache it."""
    global _emotion_pipeline
    if _emotion_pipeline is None:
        print("[Emotion] Loading emotion detection model ...")
        print(f"[Emotion] Model: {EMOTION_MODEL}")
        _emotion_pipeline = pipeline(
            "text-classification",
            model     = EMOTION_MODEL,
            top_k     = None,
            truncation= True,
            max_length= TEXT_TRUNCATE
        )
        print("[Emotion] Emotion model loaded successfully.")
    return _emotion_pipeline


# Emotion categories for legal stress detection
DISTRESS_EMOTIONS   = {"fear", "sadness", "anger", "disgust"}
POSITIVE_EMOTIONS   = {"joy", "surprise"}
NEUTRAL_EMOTIONS    = {"neutral"}

# Legal stress keywords that indicate distress
STRESS_KEYWORDS = [
    "desperate", "worried", "anxious", "scared", "afraid",
    "stressed", "hopeless", "helpless", "panic", "fear",
    "urgent", "emergency", "critical", "serious", "major",
    "losing", "bankrupt", "ruined", "destroyed", "failed",
    "cannot afford", "no money", "financial crisis",
    "family suffering", "business closing", "job loss"
]


def detect_emotion(text: str) -> dict:
    """
    Detect emotion from case description text.

    Returns:
        {
          "emotion"       : "fear",
          "emotion_score" : 0.85,
          "is_distressed" : True,
          "all_emotions"  : {"fear": 0.85, "neutral": 0.10, ...},
          "stress_keywords": ["desperate", "worried"]
        }
    """
    if not text or len(text.strip()) < 10:
        return {
            "emotion"        : "neutral",
            "emotion_score"  : 1.0,
            "is_distressed"  : False,
            "all_emotions"   : {"neutral": 1.0},
            "stress_keywords": []
        }

    try:
        detector = get_emotion_detector()

        # Truncate text
        truncated = text[:TEXT_TRUNCATE]

        # Detect emotion
        results = detector(truncated)[0]

        # Convert to dict
        all_emotions = {r["label"].lower(): round(r["score"], 4)
                        for r in results}

        # Get dominant emotion
        dominant = max(all_emotions, key=all_emotions.get)
        dominant_score = all_emotions[dominant]

        # Check for stress keywords
        text_lower = text.lower()
        found_keywords = [kw for kw in STRESS_KEYWORDS
                          if kw in text_lower]

        # Determine if user is distressed
        is_distressed = (
            dominant in DISTRESS_EMOTIONS or
            len(found_keywords) >= 2
        )

        print(f"[Emotion] Detected: {dominant} "
              f"({dominant_score:.1%}) | "
              f"Distressed: {is_distressed}")

        return {
            "emotion"        : dominant,
            "emotion_score"  : dominant_score,
            "is_distressed"  : is_distressed,
            "all_emotions"   : all_emotions,
            "stress_keywords": found_keywords
        }

    except Exception as e:
        print(f"[Emotion] Warning: {e}. Using neutral.")
        return {
            "emotion"        : "neutral",
            "emotion_score"  : 1.0,
            "is_distressed"  : False,
            "all_emotions"   : {"neutral": 1.0},
            "stress_keywords": []
        }


def get_emotional_response(emotion: str,
                           is_distressed: bool) -> str:
    """
    Generate an empathetic response based on detected emotion.
    """
    responses = {
        "fear": (
            "We understand this legal situation may feel "
            "overwhelming. Take a deep breath — our analysis "
            "is here to help you understand your options."
        ),
        "sadness": (
            "We recognize this may be a difficult time for you. "
            "Our system is here to provide guidance and help "
            "you understand your legal position."
        ),
        "anger": (
            "We understand your frustration with this legal "
            "situation. Let our analysis help you find the "
            "best path forward."
        ),
        "disgust": (
            "We understand your concerns about this situation. "
            "Our system will provide an objective analysis "
            "to help you navigate this case."
        ),
        "joy": (
            "It seems you are feeling positive about your case. "
            "Let us provide a thorough analysis to support "
            "your confidence."
        ),
        "surprise": (
            "Legal situations can sometimes be unexpected. "
            "Our system will help you understand what to "
            "expect from this case."
        ),
        "neutral": (
            "Our system has analyzed your case description "
            "and provided a prediction based on similar "
            "historical cases."
        )
    }

    return responses.get(emotion, responses["neutral"])