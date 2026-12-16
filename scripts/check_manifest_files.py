
import pandas as pd
from pathlib import Path

names = [
    "file11064.wav_16k.wav_norm.wav_mono.wav_silence.wav",
    "file15440.wav_16k.wav_norm.wav_mono.wav_silence.wav"
]

for split in ["train", "val", "test"]:

    manifest = Path("manifests") / f"{split}.csv"
    df = pd.read_csv(manifest)

    matches = df[
        df["filepath"].astype(str).apply(
            lambda path: any(name in path for name in names)
        )
    ]

    print(f"\n{split.upper()} matches: {len(matches)}")

    if len(matches) > 0:
        print(matches["filepath"].to_string(index=False))
    else:
        print("None")
