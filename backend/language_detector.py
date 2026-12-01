"""
backend/language_detector.py
-----------------------------
Detects whether a text chunk is Bengali, English or mixed.
Used to decide which embedding model to use.

Bengali unicode range: 0x0980 to 0x09FF
"""

import re


def detect_language(text: str) -> str:
    """
    Detect the primary language of a text chunk.

    Returns:
        "bengali"  — if more than 20% Bengali characters
        "english"  — if less than 20% Bengali characters
        "mixed"    — if between 10-20% Bengali characters
    """
    if not text or len(text.strip()) == 0:
        return "english"

    # Count Bengali unicode characters
    bengali_chars = len(re.findall(
        r'[\u0980-\u09FF]', text))
    total_chars   = len(text.replace(" ", ""))

    if total_chars == 0:
        return "english"

    bengali_ratio = bengali_chars / total_chars

    if bengali_ratio >= 0.20:
        return "bengali"
    elif bengali_ratio >= 0.10:
        return "mixed"
    else:
        return "english"


def split_by_language(chunks: list) -> dict:
    """
    Split a list of text chunks by detected language.

    Returns:
        {
          "english" : [(index, chunk), ...],
          "bengali" : [(index, chunk), ...],
          "mixed"   : [(index, chunk), ...]
        }
    """
    result = {
        "english": [],
        "bengali": [],
        "mixed"  : []
    }

    for i, chunk in enumerate(chunks):
        lang = detect_language(chunk)
        result[lang].append((i, chunk))

    total   = len(chunks)
    english = len(result["english"])
    bengali = len(result["bengali"])
    mixed   = len(result["mixed"])

    print(f"[LangDetect] {total} chunks analyzed: "
          f"English={english} "
          f"Bengali={bengali} "
          f"Mixed={mixed}")

    return result