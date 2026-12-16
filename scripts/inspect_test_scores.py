import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import pandas as pd
import numpy as np

from src.metrics import compute_eer

df = pd.read_csv("outputs/lcnn/test_scores.csv")

print("\n========== SCORE PERCENTILES ==========")

for label, name in [(0, "FAKE"), (1, "REAL")]:

    scores = df.loc[
        df["y_true"] == label,
        "y_score"
    ].to_numpy()

    print(f"\n{name}:")

    for percentile in [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100]:

        value = np.percentile(scores, percentile)

        print(f"{percentile:3d}th percentile: {value:.8f}")


print("\n========== TEST EER DIAGNOSTIC ==========")

eer, threshold = compute_eer(
    df["y_true"].to_numpy(),
    df["y_score"].to_numpy()
)

print(f"Test EER: {eer:.2f}%")
print(f"Diagnostic test EER threshold: {threshold:.8f}")

print("\nThis threshold is for diagnosis only.")
