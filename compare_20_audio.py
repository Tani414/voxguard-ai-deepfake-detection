
import os
import csv
import numpy as np
import soundfile as sf
from scipy.signal import correlate

PROJECT_DIR = r"C:\Users\PRO-LAB-3\Desktop\deepfake\audio-deepfake-detection"
DATASET_DIR = r"C:\Users\PRO-LAB-3\Desktop\deepfake\for-norm"

TRAIN_CSV = os.path.join(PROJECT_DIR, "manifests", "train.csv")
TEST_CSV = os.path.join(PROJECT_DIR, "manifests", "test.csv")


def load_real_files(csv_path):
    files = {}

    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["label"] == "1":
                filename = os.path.basename(row["filepath"])
                files[filename] = row["filepath"]

    return files


train_files = load_real_files(TRAIN_CSV)
test_files = load_real_files(TEST_CSV)

common_names = sorted(set(train_files) & set(test_files))

print("Matching real filenames:", len(common_names))
print("\nComparing up to 20 files...\n")

for filename in common_names[:20]:
    try:
        train, sr1 = sf.read(train_files[filename])
        test, sr2 = sf.read(test_files[filename])

        if sr1 != sr2:
            print(filename, "- Different sample rates")
            continue

        n = min(len(train), len(test))
        a = np.asarray(train[:n], dtype=np.float64)
        b = np.asarray(test[:n], dtype=np.float64)

        a -= np.mean(a)
        b -= np.mean(b)

        denominator = np.linalg.norm(a) * np.linalg.norm(b)

        if denominator < 1e-12:
            print(filename, "- Silent or near-silent audio")
            continue

        direct = np.dot(a, b) / denominator

        # Search for similarity when one recording is shifted in time.
        corr = correlate(a, b, mode="full", method="fft")
        shifted = np.max(np.abs(corr)) / denominator

        print(
            filename,
            "| duration:",
            round(len(train) / sr1, 2),
            round(len(test) / sr2, 2),
            "| direct:",
            round(float(direct), 4),
            "| shifted:",
            round(float(shifted), 4)
        )

    except Exception as e:
        print(filename, "- ERROR:", str(e))
