"""
sentiment.py
NLP sentiment and clinical affect analysis for optional free-text patient journal entries.
Extracts polarity, subjectivity, and clinically relevant emotional cues (mania/elevated vs depression/fatigue markers).
"""

import re
from typing import Dict, Any

try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except ImportError:
    HAS_TEXTBLOB = False

# Lexicons of psychiatric / affective indicators
ELEVATED_MANIC_CUES = {
    "invincible", "unstoppable", "limitless", "euphoric", "ecstatic",
    "racing", "speeding", "wired", "genius", "destined", "flight",
    "electric", "hyper", "all-nighter", "restless", "grandiose", "bursting"
}

DEPRESSIVE_FATIGUE_CUES = {
    "hopeless", "worthless", "exhausted", "empty", "drained", "dark",
    "pointless", "suicidal", "sad", "numb", "heavy", "fatigued",
    "unmotivated", "crying", "miserable", "alone", "isolated", "tired"
}

ANXIETY_STRESS_CUES = {
    "panic", "anxious", "terrified", "shaking", "nervous", "dread",
    "overwhelmed", "suffocating", "paralyzed", "worry", "tense"
}

def analyze_journal_sentiment(text: str) -> Dict[str, Any]:
    if not text or not text.strip():
        return {
            "has_journal": False,
            "sentiment_label": "Not Provided",
            "polarity": 0.0,
            "subjectivity": 0.0,
            "matched_keywords": [],
            "summary": "No journal entry provided."
        }
    
    clean_text = text.lower()
    words = set(re.findall(r"\b[a-z\-]+\b", clean_text))
    
    # Calculate TextBlob sentiment if available
    polarity = 0.0
    subjectivity = 0.0
    if HAS_TEXTBLOB:
        blob = TextBlob(text)
        polarity = round(blob.sentiment.polarity, 3)
        subjectivity = round(blob.sentiment.subjectivity, 3)
    else:
        # Simple rule-based sentiment fallback
        pos_words = {"good", "great", "wonderful", "happy", "excited", "fine", "energetic", "strong"}
        neg_words = {"bad", "terrible", "awful", "horrible", "sad", "depressed", "angry", "tired"}
        p_count = len(words.intersection(pos_words))
        n_count = len(words.intersection(neg_words))
        total = p_count + n_count
        polarity = round((p_count - n_count) / max(total, 1), 3)
        subjectivity = round(min(total / 10.0, 1.0), 3)

    # Determine sentiment label
    if polarity > 0.15:
        sentiment_label = "Positive wording"
    elif polarity < -0.15:
        sentiment_label = "Negative wording"
    else:
        sentiment_label = "Neutral or mixed wording"

    # Matching words cannot resolve negation, context, or a person's mental state.
    matches = sorted(words & (ELEVATED_MANIC_CUES | DEPRESSIVE_FATIGUE_CUES | ANXIETY_STRESS_CUES))
    summary = "Matched words: " + ", ".join(matches) + "." if matches else "No keywords matched."
    return {
        "has_journal": True,
        "sentiment_label": sentiment_label,
        "polarity": polarity,
        "subjectivity": subjectivity,
        "matched_keywords": matches,
        "summary": summary + " Word matches do not describe symptoms or affect the screening score."
    }
