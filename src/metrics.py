
"""
Shared Evaluation and Metrics Module
Audio Deepfake Detection Project

Label convention:
    1 = Real / Bonafide
    0 = Fake / Spoof

Higher scores indicate a greater probability of real speech.

Metric convention:
    EER, ROC-AUC, Accuracy, Precision, Recall and F1
    are returned as percentages (0 to 100).
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==================================================
# 1. EQUAL ERROR RATE
# ==================================================

def compute_eer(y_true, y_scores):
    """
    Calculate Equal Error Rate using ROC interpolation.

    Returns:
        eer_pct: EER expressed as a percentage.
        eer_threshold: Closest finite ROC threshold.
    """

    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    if len(y_true) != len(y_scores):
        raise ValueError("Labels and scores must have equal length.")

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not np.isfinite(y_scores).all():
        raise ValueError("Scores contain NaN or infinity.")

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Both classes (0 and 1) must be present.")

    fpr, tpr, thresholds = roc_curve(
        y_true,
        y_scores,
        pos_label=1,
        drop_intermediate=False
    )

    fnr = 1.0 - tpr
    difference = fpr - fnr

    # Locate a crossing of FPR and FNR.
    crossings = np.where(
        difference[:-1] * difference[1:] <= 0
    )[0]

    if len(crossings) > 0:

        i = crossings[0]

        denominator = difference[i] - difference[i + 1]

        if abs(denominator) < 1e-12:
            fraction = 0.0
        else:
            fraction = difference[i] / denominator

        fraction = np.clip(fraction, 0.0, 1.0)

        eer_fpr = (
            fpr[i] +
            fraction * (fpr[i + 1] - fpr[i])
        )

        eer_fnr = (
            fnr[i] +
            fraction * (fnr[i + 1] - fnr[i])
        )

        eer = (eer_fpr + eer_fnr) / 2.0

        # Select the closest finite ROC threshold.
        finite_indices = np.where(
            np.isfinite(thresholds)
        )[0]

        best_index = finite_indices[
            np.argmin(np.abs(difference[finite_indices]))
        ]

        eer_threshold = float(thresholds[best_index])

    else:

        best_index = np.argmin(np.abs(difference))

        eer = (
            fpr[best_index] + fnr[best_index]
        ) / 2.0

        eer_threshold = float(thresholds[best_index])

    return float(eer * 100.0), eer_threshold


# ==================================================
# 2. COMPUTE ALL CLASSIFICATION METRICS
# ==================================================

def compute_metrics(y_true, y_scores):
    """
    Calculate all evaluation metrics.

    y_true:
        Ground truth labels (1 = real, 0 = fake)

    y_scores:
        Model scores for the real class.

    Returns:
        All classification metrics as percentages (0 to 100),
        except eer_threshold, which remains a score threshold.
    """

    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    eer_pct, eer_threshold = compute_eer(
        y_true,
        y_scores
    )

    roc_auc = roc_auc_score(
        y_true,
        y_scores
    )

    # Classification at the selected EER threshold.
    y_pred = (
        y_scores >= eer_threshold
    ).astype(int)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    return {
        "eer_pct": float(eer_pct),
        "eer_threshold": float(eer_threshold),
        "roc_auc": float(roc_auc * 100.0),
        "accuracy": float(accuracy * 100.0),
        "precision": float(precision * 100.0),
        "recall": float(recall * 100.0),
        "f1": float(f1 * 100.0)
    }


# ==================================================
# 3. SAVE PREDICTION SCORES
# ==================================================

def save_scores(
    filepath,
    y_true,
    y_scores,
    filepaths=None
):
    """
    Save model predictions to a CSV file.
    """

    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    if len(y_true) != len(y_scores):
        raise ValueError("Labels and scores must have equal length.")

    data = {
        "y_true": y_true,
        "y_score": y_scores
    }

    if filepaths is not None:
        if len(filepaths) != len(y_true):
            raise ValueError("Filepaths and labels must have equal length.")

        data["filepath"] = filepaths

    df = pd.DataFrame(data)

    df.to_csv(filepath, index=False)

    print(f"Scores saved to: {filepath}")


# ==================================================
# 4. PRINT EVALUATION RESULTS
# ==================================================

def print_metrics(
    metrics_dict,
    title="Model Evaluation Results"
):
    """
    Display evaluation metrics in the terminal.
    """

    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

    print(
        f"EER:           {metrics_dict['eer_pct']:.2f}%"
    )

    print(
        f"EER Threshold: {metrics_dict['eer_threshold']:.6f}"
    )

    print(
        f"ROC-AUC:       {metrics_dict['roc_auc']:.2f}%"
    )

    print(
        f"Accuracy:      {metrics_dict['accuracy']:.2f}%"
    )

    print(
        f"Precision:     {metrics_dict['precision']:.2f}%"
    )

    print(
        f"Recall:        {metrics_dict['recall']:.2f}%"
    )

    print(
        f"F1-Score:      {metrics_dict['f1']:.2f}%"
    )

    print("=" * 50)


# ==================================================
# 5. QUICK SELF-TEST
# ==================================================

if __name__ == "__main__":

    print("Testing evaluation metrics...")

    # Perfectly separable synthetic predictions.
    y_true = np.array([
        0, 0, 0, 0,
        1, 1, 1, 1
    ])

    y_scores = np.array([
        0.05, 0.10, 0.15, 0.20,
        0.80, 0.85, 0.90, 0.95
    ])

    results = compute_metrics(
        y_true,
        y_scores
    )

    print_metrics(results)

    assert abs(results["eer_pct"]) < 1e-6
    assert abs(results["roc_auc"] - 100.0) < 1e-6
    assert abs(results["accuracy"] - 100.0) < 1e-6
    assert abs(results["precision"] - 100.0) < 1e-6
    assert abs(results["recall"] - 100.0) < 1e-6
    assert abs(results["f1"] - 100.0) < 1e-6

    print("\nMETRICS SELF-TEST PASSED!")
