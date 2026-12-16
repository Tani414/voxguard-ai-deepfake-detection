
from pathlib import Path
import pandas as pd
import sys

# Dataset and project paths
DATASET_DIR = Path(
    r"C:\Users\PRO-LAB-3\Desktop\deepfake\for-norm"
)

PROJECT_DIR = Path(
    r"C:\Users\PRO-LAB-3\Desktop\deepfake\audio-deepfake-detection"
)

MANIFEST_DIR = PROJECT_DIR / "manifests"

# Expected audio file counts
EXPECTED = {
    "train": {"real": 26941, "fake": 26927},
    "val": {"real": 5400, "fake": 5398},
    "test": {"real": 2264, "fake": 2370},
}

SPLITS = {
    "training": "train",
    "validation": "val",
    "testing": "test",
}


def build_manifest(folder_name, split_name):

    rows = []

    for class_name, label in [("real", 1), ("fake", 0)]:

        class_dir = DATASET_DIR / folder_name / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing folder: {class_dir}"
            )

        audio_files = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() == ".wav"
        )

        for audio_path in audio_files:
            rows.append({
                "filepath": str(audio_path.resolve()),
                "label": label,
                "dataset": "for-norm",
                "split": split_name
            })

    df = pd.DataFrame(
        rows,
        columns=["filepath", "label", "dataset", "split"]
    )

    return df


def main():

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    all_passed = True

    for folder_name, split_name in SPLITS.items():

        print(f"\nProcessing {split_name}...")

        df = build_manifest(folder_name, split_name)

        output_path = MANIFEST_DIR / f"{split_name}.csv"
        df.to_csv(output_path, index=False)

        real_count = int((df["label"] == 1).sum())
        fake_count = int((df["label"] == 0).sum())

        print(f"Real clips: {real_count:,}")
        print(f"Fake clips: {fake_count:,}")
        print(f"Total clips: {len(df):,}")
        print(f"Saved: {output_path}")

        expected = EXPECTED[split_name]

        real_ok = real_count == expected["real"]
        fake_ok = fake_count == expected["fake"]

        if real_ok and fake_ok:
            print("PASS: Class counts match!")
        else:
            print("FAIL: Class counts do not match!")
            print(
                f"Expected real={expected['real']}, "
                f"fake={expected['fake']}"
            )
            all_passed = False

    print("\n" + "=" * 45)

    if all_passed:
        print("ALL MANIFESTS CREATED SUCCESSFULLY!")
        print("ALL DATASET COUNTS VERIFIED!")
    else:
        print("MANIFESTS CREATED, BUT COUNT CHECK FAILED.")
        print("Please investigate before training.")

    print("=" * 45)

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
