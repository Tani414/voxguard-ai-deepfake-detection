
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST = PROJECT_DIR / "manifests" / "train.csv"

df = pd.read_csv(MANIFEST)

print("Checking training audio files...")
print("Total files:", len(df))

bad_files = []

for index, row in df.iterrows():

    audio_path = Path(row["filepath"])

    if not audio_path.is_absolute():
        audio_path = PROJECT_DIR / audio_path

    try:
        info = sf.info(str(audio_path))

        if info.frames == 0:
            bad_files.append((str(audio_path), "Empty audio"))

    except Exception as error:
        bad_files.append((str(audio_path), str(error)))

    if (index + 1) % 5000 == 0:
        print(f"Checked {index + 1}/{len(df)} files")

print("\n========== CHECK RESULTS ==========")

if bad_files:

    print("Problematic files found:", len(bad_files))

    for filepath, reason in bad_files:
        print("\nFile:", filepath)
        print("Reason:", reason)

else:

    print("No empty or unreadable audio files found!")

print("\nAudio checking completed.")
