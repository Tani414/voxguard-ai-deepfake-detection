"""
Error Analysis — LCNN Baseline
===============================
Reads  outputs/lcnn/test_scores.csv  +  test_metrics.json
Writes outputs/lcnn/error_analysis.md
"""

import json, os, sys
import numpy as np
import pandas as pd
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR   = os.path.join(PROJECT_ROOT, "outputs", "lcnn")


def get_duration(filepath):
    try:
        return sf.info(filepath).duration
    except Exception:
        return None


def dur_stats(series):
    s = series.dropna()
    if len(s) == 0:
        return "-", "-", "-"
    return f"{s.mean():.2f}", f"{s.median():.2f}", f"{s.std():.2f}"


def main():
    # ── load data ────────────────────────────────────────────────────
    df = pd.read_csv(os.path.join(OUTPUT_DIR, "test_scores.csv"))
    with open(os.path.join(OUTPUT_DIR, "test_metrics.json")) as f:
        metrics = json.load(f)
    thr = metrics["eer_threshold"]

    df["y_pred"]  = (df["y_score"] >= thr).astype(int)
    df["correct"] = df["y_true"] == df["y_pred"]

    print("Computing audio durations …")
    df["duration"] = df["filepath"].apply(get_duration)

    # ── partition ────────────────────────────────────────────────────
    tp = df[(df.y_true == 1) & (df.y_pred == 1)]
    tn = df[(df.y_true == 0) & (df.y_pred == 0)]
    fp = df[(df.y_true == 0) & (df.y_pred == 1)]   # Fake → Real
    fn = df[(df.y_true == 1) & (df.y_pred == 0)]   # Real → Fake

    total      = len(df)
    total_real = int((df.y_true == 1).sum())
    total_fake = int((df.y_true == 0).sum())

    fp_top = fp.sort_values("y_score", ascending=False).head(10)
    fn_top = fn.sort_values("y_score", ascending=True).head(10)

    correct_durs = df[df.correct]["duration"]
    wrong_durs   = df[~df.correct]["duration"]

    # ── write report ─────────────────────────────────────────────────
    out = os.path.join(OUTPUT_DIR, "error_analysis.md")
    with open(out, "w", encoding="utf-8") as f:
        w = f.write

        w("# LCNN Error Analysis Report\n\n")

        # summary table
        w("## Summary\n\n")
        w("| Metric | Value |\n|---|---|\n")
        w(f"| EER Threshold | {thr:.4f} |\n")
        w(f"| Total Test Samples | {total} |\n")
        w(f"| Total Real | {total_real} |\n")
        w(f"| Total Fake | {total_fake} |\n")
        w(f"| True Positives (Real→Real) | {len(tp)} |\n")
        w(f"| True Negatives (Fake→Fake) | {len(tn)} |\n")
        fp_rate = len(fp) / total_fake * 100 if total_fake else 0
        fn_rate = len(fn) / total_real * 100 if total_real else 0
        w(f"| **False Positives (Fake→Real)** | **{len(fp)}** ({fp_rate:.2f}%) |\n")
        w(f"| **False Negatives (Real→Fake)** | **{len(fn)}** ({fn_rate:.2f}%) |\n")
        w(f"| Overall Accuracy | {(len(tp)+len(tn))/total*100:.2f}% |\n\n")

        # duration table
        w("## Duration Analysis\n\n")
        w("| Group | Count | Mean (s) | Median (s) | Std (s) |\n")
        w("|---|---|---|---|---|\n")
        for name, durs in [
            ("Correctly Classified", correct_durs),
            ("Misclassified",        wrong_durs),
            ("False Positives",      fp["duration"]),
            ("False Negatives",      fn["duration"]),
        ]:
            mn, md, sd = dur_stats(durs)
            w(f"| {name} | {len(durs)} | {mn} | {md} | {sd} |\n")
        w("\n")

        # top-10 FP
        w("## Top 10 Most Confidently Wrong — False Positives (Fake→Real)\n\n")
        if len(fp_top):
            w("| # | Filename | Score (P_real) | Duration (s) |\n|---|---|---|---|\n")
            for i, (_, r) in enumerate(fp_top.iterrows(), 1):
                d = f"{r.duration:.2f}" if pd.notna(r.duration) else "?"
                w(f"| {i} | `{os.path.basename(r.filepath)}` "
                  f"| {r.y_score:.4f} | {d} |\n")
        else:
            w("_No false positives._\n")
        w("\n")

        # top-10 FN
        w("## Top 10 Most Confidently Wrong — False Negatives (Real→Fake)\n\n")
        if len(fn_top):
            w("| # | Filename | Score (P_real) | Duration (s) |\n|---|---|---|---|\n")
            for i, (_, r) in enumerate(fn_top.iterrows(), 1):
                d = f"{r.duration:.2f}" if pd.notna(r.duration) else "?"
                w(f"| {i} | `{os.path.basename(r.filepath)}` "
                  f"| {r.y_score:.4f} | {d} |\n")
        else:
            w("_No false negatives._\n")
        w("\n")

        # observations
        w("## Key Observations\n\n")
        if len(wrong_durs.dropna()) and len(correct_durs.dropna()):
            w(f"- Misclassified clips have a mean duration of "
              f"**{wrong_durs.dropna().mean():.2f}s** vs. "
              f"**{correct_durs.dropna().mean():.2f}s** for correctly "
              f"classified clips.\n")
        if len(fp):
            w(f"- **{len(fp)} fake clips** were incorrectly classified as "
              f"real (FP rate: {fp_rate:.2f}%).\n")
        if len(fn):
            w(f"- **{len(fn)} real clips** were incorrectly classified as "
              f"fake (FN rate: {fn_rate:.2f}%).\n")
        w("- Further investigation should examine whether specific TTS "
          "engines or speakers are disproportionately misclassified.\n")

    print(f"✓  Error analysis saved to: {out}")


if __name__ == "__main__":
    main()
