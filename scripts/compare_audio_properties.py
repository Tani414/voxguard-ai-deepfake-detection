
import pandas as pd
import soundfile as sf
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
MANIFEST_DIR = PROJECT_DIR / "manifests"

for split in ["train", "val", "test"]:

    df = pd.read_csv(MANIFEST_DIR / f"{split}.csv")

    print("\n" + "=" * 60)
    print(f"{split.upper()} AUDIO PROPERTIES")
    print("=" * 60)

    for label, class_name in [(0, "FAKE"), (1, "REAL")]:

        subset = df[df["label"] == label]

        durations = []
        sample_rates = set()
        channels = set()
        errors = 0

        for filepath in subset["filepath"]:

            try:
                info = sf.info(str(filepath))

                durations.append(
                    info.frames / info.samplerate
                )

                sample_rates.add(info.samplerate)
                channels.add(info.channels)

            except Exception as error:
                errors += 1

        durations = pd.Series(durations)

        print(f"\n{class_name}")
        print("Files checked:", len(durations))
        print("Read errors:", errors)
        print("Sample rates:", sorted(sample_rates))
        print("Channels:", sorted(channels))

        if len(durations) > 0:
            print(f"Mean duration:   {durations.mean():.3f} seconds")
            print(f"Median duration: {durations.median():.3f} seconds")
            print(f"Minimum:         {durations.min():.3f} seconds")
            print(f"Maximum:         {durations.max():.3f} seconds")
            print(f"25th percentile: {durations.quantile(0.25):.3f}")
            print(f"75th percentile: {durations.quantile(0.75):.3f}")

print("\nAudio property comparison completed.")
