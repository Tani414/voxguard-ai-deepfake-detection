
from pathlib import Path
import sys

import torch
from torch.utils.data import DataLoader

# Locate project root
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Add project root to Python import path
sys.path.insert(0, str(PROJECT_DIR))

from src.dataset import AudioDeepfakeDataset

MANIFEST_DIR = PROJECT_DIR / "manifests"

SPLITS = {
    "train": True,
    "val": False,
    "test": False,
}

for split, is_train in SPLITS.items():

    print(f"\nChecking {split} dataset...")

    dataset = AudioDeepfakeDataset(
        MANIFEST_DIR / f"{split}.csv",
        is_train=is_train
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    waveforms, labels = next(iter(loader))

    assert waveforms.shape == (16, 64600)
    assert waveforms.min() >= -1.0
    assert waveforms.max() <= 1.0
    assert not torch.isnan(waveforms).any()
    assert set(labels.tolist()).issubset({0, 1})

    print("Batch shape:", tuple(waveforms.shape))
    print("Label shape:", tuple(labels.shape))
    print("Minimum:", waveforms.min().item())
    print("Maximum:", waveforms.max().item())
    print("PASS!")

print("\nALL DATASET SANITY CHECKS PASSED!")
