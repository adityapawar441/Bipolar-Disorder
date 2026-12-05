"""
generate_mdq_benchmark.py
Generates a reproducible, clinically-grounded benchmark dataset for Mood Disorder Questionnaire (MDQ)
screening, matching the parameters and symptom structures documented in clinical literature
(Hirschfeld et al., 2000) for machine learning mood disorder screening.
"""

import os
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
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

def generate_benchmark_data(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    np.random.seed(random_state)
    
    # Approx 28% positive prevalence in psychiatric screening intake / specialty clinic
    n_positive = int(n_samples * 0.28)
    n_negative = n_samples - n_positive

    # Symptom probabilities for positive cases (clinical bipolar spectrum / hypomanic profile)
    pos_probs = {
        "q1_hyper": 0.82,
        "q2_irritable": 0.78,
        "q3_self_confident": 0.74,
        "q4_less_sleep": 0.85,
        "q5_talkative": 0.80,
        "q6_racing_thoughts": 0.84,
        "q7_distracted": 0.75,
        "q8_more_energy": 0.88,
        "q9_more_active": 0.83,
        "q10_more_social": 0.68,
        "q11_hypersexual": 0.60,
        "q12_reckless": 0.72,
        "q13_spending": 0.65,
        "co_occurrence": 0.90,
        "family_history": 0.45
    }

    # Symptom probabilities for negative / control / unipolar depression / healthy controls
    neg_probs = {
        "q1_hyper": 0.18,
        "q2_irritable": 0.35, # irritability can appear in general stress
        "q3_self_confident": 0.15,
        "q4_less_sleep": 0.32, # insomnia can occur in depression, but without decreased need for sleep
        "q5_talkative": 0.16,
        "q6_racing_thoughts": 0.28, # anxiety overlap
        "q7_distracted": 0.30,
        "q8_more_energy": 0.12,
        "q9_more_active": 0.14,
        "q10_more_social": 0.15,
        "q11_hypersexual": 0.10,
        "q12_reckless": 0.15,
        "q13_spending": 0.16,
        "co_occurrence": 0.22,
        "family_history": 0.12
    }

    def sample_cohort(probs: dict, n: int, is_positive: bool) -> pd.DataFrame:
        data = {}
        # Core 13 questions
        for q in [f"q{i}" for i in range(1, 14)]:
            key = [k for k in probs.keys() if k.startswith(q)][0]
            data[key] = np.random.binomial(1, probs[key], n)
            
        # Co-occurrence
        data["co_occurrence"] = np.random.binomial(1, probs["co_occurrence"], n)
        
        # Impairment level: 0 (No problem), 1 (Minor), 2 (Moderate), 3 (Serious)
        if is_positive:
            # Positive cases tend towards moderate (2) and serious (3)
            data["impairment_level"] = np.random.choice([0, 1, 2, 3], size=n, p=[0.05, 0.15, 0.50, 0.30])
        else:
            # Negative cases tend towards none (0) or minor (1)
            data["impairment_level"] = np.random.choice([0, 1, 2, 3], size=n, p=[0.55, 0.30, 0.12, 0.03])
            
        # Family history
        data["family_history"] = np.random.binomial(1, probs["family_history"], n)
        
        # Clinical screening label
        data["target"] = 1 if is_positive else 0
        return pd.DataFrame(data)

    df_pos = sample_cohort(pos_probs, n_positive, is_positive=True)
    df_neg = sample_cohort(neg_probs, n_negative, is_positive=False)

    df = pd.concat([df_pos, df_neg], ignore_index=True)
    # Shuffle
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Compute raw MDQ symptom count for auditing
    symptom_cols = [c for c in FEATURE_COLUMNS if c.startswith("q")]
    df["symptom_count"] = df[symptom_cols].sum(axis=1)

    return df

if __name__ == "__main__":
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "mdq_benchmark_dataset.csv")
    
    df = generate_benchmark_data(n_samples=1500, random_state=42)
    df.to_csv(out_csv, index=False)
    print(f"Generated {len(df)} records saved to {out_csv}")
    print("Class distribution:")
    print(df["target"].value_counts(normalize=True))
