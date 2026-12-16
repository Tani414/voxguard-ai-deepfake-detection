
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_DIR = PROJECT_DIR / "manifests"

for split in ["train", "val", "test"]:

    print("\n" + "=" * 60)
    print(f"{split.upper()} MANIFEST")
    print("=" * 60)

    df = pd.read_csv(MANIFEST_DIR / f"{split}.csv")

    print("\nLabel counts:")
    print(df["label"].value_counts().sort_index())

    print("\nFolder counts by label:")

    for label in [0, 1]:

        subset = df[df["label"] == label]

        print(f"\nLabel {label}:")

        for filepath in subset["filepath"].head(5):

            path = Path(filepath)

            print(path.parent)
            print("  Example:", path.name)

    print("\nTotal rows:", len(df))
