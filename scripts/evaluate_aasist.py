import sys
from pathlib import Path
import torch
import torch.nn as nn

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from scripts.train_aasist import (
    DEVICE,
    OUTPUT_DIR,
    SAMPLE_RATE,
    prepare_data,
    evaluate_test
)
from src.models.aasist import AASIST


def main():
    checkpoint_path = OUTPUT_DIR / "best_model.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    _, _, test_loader = prepare_data()

    model = AASIST(
        num_classes=2,
        sample_rate=SAMPLE_RATE
    ).to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    validation_threshold = float(checkpoint["eer_threshold"])

    print(f"\nLoaded AASIST checkpoint from Epoch {checkpoint['epoch']}")
    print(f"Best Validation EER: {checkpoint['best_val_eer']:.4f}%")
    print(f"Validation Threshold: {validation_threshold:.6f}")

    criterion = nn.CrossEntropyLoss()

    evaluate_test(
        model,
        test_loader,
        criterion,
        validation_threshold
    )


if __name__ == "__main__":
    main()