
import sys
from pathlib import Path

import numpy as np
import torch
import torchaudio

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from scripts.train_lcnn import (
    prepare_data,
    prepare_model,
    DEVICE
)

print("Loading datasets...")

train_loader, val_loader, test_loader = prepare_data()

model, criterion, optimizer, scheduler = prepare_model()

checkpoint = torch.load(
    PROJECT_DIR / "outputs" / "lcnn" / "best_model.pt",
    map_location=DEVICE,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nLoaded best checkpoint from epoch:", checkpoint["epoch"])


def collect_scores(loader):

    labels_all = []
    scores_all = []

    with torch.no_grad():

        for spectrograms, labels in loader:

            spectrograms = spectrograms.to(DEVICE)

            outputs = model(spectrograms)

            probabilities = torch.softmax(
                outputs.float(), dim=1
            )

            labels_all.extend(labels.cpu().numpy())
            scores_all.extend(
                probabilities[:, 1].cpu().numpy()
            )

    return np.asarray(labels_all), np.asarray(scores_all)


def show_statistics(name, labels, scores):

    print(f"\n========== {name} ==========")

    for label, class_name in [(0, "FAKE"), (1, "REAL")]:

        values = scores[labels == label]

        print(f"\n{class_name} recordings: {len(values)}")
        print(f"Mean:   {np.mean(values):.8f}")
        print(f"Median: {np.median(values):.8f}")
        print(f"Min:    {np.min(values):.8f}")
        print(f"Max:    {np.max(values):.8f}")

    print("\nOverall score range:")
    print("Minimum:", scores.min())
    print("Maximum:", scores.max())


print("\nCollecting validation predictions...")
val_labels, val_scores = collect_scores(val_loader)

print("Collecting test predictions...")
test_labels, test_scores = collect_scores(test_loader)

show_statistics("VALIDATION SCORES", val_labels, val_scores)
show_statistics("TEST SCORES", test_labels, test_scores)

print("\n========== COMPARISON COMPLETED ==========")
