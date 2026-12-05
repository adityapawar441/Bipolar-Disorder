"""
mdq_data.py
Mood Disorder Questionnaire (MDQ) domain schema, question catalog, and clinical scoring logic.
Reference: Hirschfeld et al. (2000), American Journal of Psychiatry.
"""

from typing import Dict, List, Any

# Clinical 16 feature columns used by the ML models
MDQ_FEATURE_KEYS = [
    "q1_hyper",
    "q2_irritable",
    "q3_self_confident",
    "q4_less_sleep",
    "q5_talkative",
    "q6_racing_thoughts",
    "q7_distracted",
    "q8_more_energy",
    "q9_more_active",
    "q10_more_social",
    "q11_hypersexual",
    "q12_reckless",
    "q13_spending",
    "co_occurrence",
    "impairment_level",
    "family_history"
]

MDQ_QUESTIONS = [
    {
        "id": "q1_hyper",
        "number": 1,
        "section": "symptoms",
        "title": "Hyperactivity / Elation",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you felt so unusually high or energized that others noticed a change or you got into trouble?",
        "category": "Mood & Energy"
    },
    {
        "id": "q2_irritable",
        "number": 2,
        "section": "symptoms",
        "title": "Irritability",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when unusual irritability led you to shout, argue, or start fights?",
        "category": "Affect & Interpersonal"
    },
    {
        "id": "q3_self_confident",
        "number": 3,
        "section": "symptoms",
        "title": "Inflated Self-Esteem",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you felt much more confident than usual?",
        "category": "Cognition"
    },
    {
        "id": "q4_less_sleep",
        "number": 4,
        "section": "symptoms",
        "title": "Decreased Need for Sleep",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you slept much less than usual without missing the sleep?",
        "category": "Vegetative / Somatic"
    },
    {
        "id": "q5_talkative",
        "number": 5,
        "section": "symptoms",
        "title": "Pressured Speech",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you talked much more or spoke much faster than usual?",
        "category": "Speech & Thought"
    },
    {
        "id": "q6_racing_thoughts",
        "number": 6,
        "section": "symptoms",
        "title": "Flight of Ideas / Racing Thoughts",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when your thoughts raced or you struggled to slow your mind?",
        "category": "Speech & Thought"
    },
    {
        "id": "q7_distracted",
        "number": 7,
        "section": "symptoms",
        "title": "Distractibility",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when distractions made it unusually difficult to concentrate or finish what you were doing?",
        "category": "Cognition"
    },
    {
        "id": "q8_more_energy",
        "number": 8,
        "section": "symptoms",
        "title": "Elevated Energy",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you had much more energy than usual?",
        "category": "Mood & Energy"
    },
    {
        "id": "q9_more_active",
        "number": 9,
        "section": "symptoms",
        "title": "Goal-Directed Activity",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you were much more active or did many more things than usual?",
        "category": "Mood & Energy"
    },
    {
        "id": "q10_more_social",
        "number": 10,
        "section": "symptoms",
        "title": "Increased Sociability",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you were much more outgoing than usual, such as contacting friends at unusual hours?",
        "category": "Affect & Interpersonal"
    },
    {
        "id": "q11_hypersexual",
        "number": 11,
        "section": "symptoms",
        "title": "Increased Libido / Hypersexuality",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you were much more interested in sex than usual?",
        "category": "Behavioral"
    },
    {
        "id": "q12_reckless",
        "number": 12,
        "section": "symptoms",
        "title": "Impulsive / High-Risk Activities",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when you did things out of character that others might have seen as excessive or risky?",
        "category": "Behavioral"
    },
    {
        "id": "q13_spending",
        "number": 13,
        "section": "symptoms",
        "title": "Excessive Spending",
        "time_frame": "Lifetime",
        "question": "Have you ever had a period when your spending caused problems for you or your family?",
        "category": "Behavioral"
    },
    {
        "id": "co_occurrence",
        "number": 14,
        "section": "timing",
        "title": "Symptom Co-occurrence",
        "time_frame": "Lifetime",
        "question": "Looking across your life, did several of the changes you marked Yes happen during the same period?",
        "category": "Clinical Course"
    },
    {
        "id": "impairment_level",
        "number": 15,
        "section": "impairment",
        "title": "Functional Impairment",
        "time_frame": "Lifetime",
        "question": "Across those periods, how much difficulty did the changes cause with work, relationships, money, or legal matters?",
        "options": [
            {"value": 0, "label": "No Problem"},
            {"value": 1, "label": "Minor Problem"},
            {"value": 2, "label": "Moderate Problem"},
            {"value": 3, "label": "Serious Problem"}
        ],
        "category": "Functional Impact"
    },
    {
        "id": "family_history",
        "number": 16,
        "section": "history",
        "title": "Family Psychiatric History",
        "time_frame": "Lifetime",
        "question": "Has a blood relative ever had bipolar disorder (sometimes called manic-depressive illness)?",
        "category": "Genetic / Family History"
    }
]

FEATURE_DISPLAY_NAMES = {
    "q1_hyper": "Hyperactivity / High Mood",
    "q2_irritable": "Irritability / Arguments",
    "q3_self_confident": "Inflated Confidence",
    "q4_less_sleep": "Reduced Sleep Need",
    "q5_talkative": "Rapid / Talkative Speech",
    "q6_racing_thoughts": "Racing Thoughts",
    "q7_distracted": "Distractibility",
    "q8_more_energy": "Unusual Energy Level",
    "q9_more_active": "High Activity Volume",
    "q10_more_social": "Unusual Sociability",
    "q11_hypersexual": "Increased Sex Drive",
    "q12_reckless": "Risky / Reckless Behavior",
    "q13_spending": "Compulsive Spending",
    "co_occurrence": "Simultaneous Co-occurrence",
    "impairment_level": "Level of Impairment",
    "family_history": "Family Bipolar History"
}

def evaluate_clinical_mdq(responses: Dict[str, Any]) -> Dict[str, Any]:
    """
    Standard Hirschfeld MDQ clinical scoring rule:
    Positive screen requires:
    1. >= 7 of the 13 symptoms checked YES
    2. Co-occurrence == 1 (Yes)
    3. Impairment level >= 2 (Moderate or Serious problem)
    """
    symptom_count = sum(responses[key] for key in MDQ_FEATURE_KEYS[:13])
    co_occur = int(responses.get("co_occurrence", 0)) == 1
    impairment = int(responses.get("impairment_level", 0))
    
    is_positive_screen = (symptom_count >= 7) and co_occur and (impairment >= 2)
    
    return {
        "symptom_count": symptom_count,
        "co_occurrence": co_occur,
        "impairment_level": impairment,
        "is_positive_screen": is_positive_screen
    }
