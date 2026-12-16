
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================================
# PROJECT PATHS AND IMPORTS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.dataset import AudioDeepfakeDataset
from src.models.lcnn import LCNN
from src.metrics import compute_metrics, save_scores


# ==========================================
# 1. CONFIGURATION
# ==========================================

BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 20

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 64

MANIFEST_DIR = PROJECT_DIR / "manifests"

# Separate folder for Experiment 3
OUTPUT_DIR = PROJECT_DIR / "outputs" / "lcnn_experiment_3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. DEVICE CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# 3. LOAD DATASETS
# ==========================================

def prepare_data():

    print("\nLoading datasets...")

    train_dataset = AudioDeepfakeDataset(
        MANIFEST_DIR / "train.csv",
        is_train=True
    )

    val_dataset = AudioDeepfakeDataset(
        MANIFEST_DIR / "val.csv",
        is_train=False
    )

    test_dataset = AudioDeepfakeDataset(
        MANIFEST_DIR / "test.csv",
        is_train=False
    )

    print("\nDataset sizes:")
    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Testing samples:", len(test_dataset))

    # Print class distribution for each split.
    print("\nClass distribution:")

    for split in ["train", "val", "test"]:

        manifest_path = MANIFEST_DIR / f"{split}.csv"

        manifest = pd.read_csv(manifest_path)

        manifest["label"] = pd.to_numeric(
            manifest["label"],
            errors="raise"
        ).astype(int)

        counts = manifest["label"].value_counts()

        fake_count = int(counts.get(0, 0))
        real_count = int(counts.get(1, 0))

        print(
            f"{split.upper()}: "
            f"Fake (0) = {fake_count}, "
            f"Real (1) = {real_count}"
        )

        if fake_count == 0 or real_count == 0:
            raise ValueError(
                f"{split} split is missing one of the classes."
            )

    # Log-Mel spectrogram transformation.
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    ).to(DEVICE)

    def collate_fn(batch):

        waveforms, labels = zip(*batch)

        waveforms = torch.stack(waveforms)
        labels = torch.tensor(labels, dtype=torch.long)

        waveforms = waveforms.to(DEVICE)

        with torch.no_grad():

            spectrograms = mel_transform(waveforms)

            spectrograms = torch.log(
                spectrograms.clamp(min=1e-6)
            )

        spectrograms = spectrograms.unsqueeze(1)

        return spectrograms, labels.to(DEVICE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_fn
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        collate_fn=collate_fn
    )

    return train_loader, val_loader, test_loader


# ==========================================
# 4. MODEL AND OPTIMIZER
# ==========================================

def prepare_model():

    model = LCNN(num_classes=2).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    return model, criterion, optimizer, scheduler


# ==========================================
# 5. TRAINING FUNCTION
# ==========================================

def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler
):

    model.train()

    total_loss = 0.0

    for spectrograms, labels in loader:

        spectrograms = spectrograms.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            device_type=DEVICE.type,
            enabled=(DEVICE.type == "cuda")
        ):

            outputs = model(spectrograms)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0)

    return total_loss / len(loader.dataset)


# ==========================================
# 6. VALIDATION FUNCTION
# ==========================================

def validate(model, loader, criterion):

    model.eval()

    total_loss = 0.0

    all_labels = []
    all_scores = []

    with torch.no_grad():

        for spectrograms, labels in loader:

            spectrograms = spectrograms.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(spectrograms)
                loss = criterion(outputs, labels)

            probabilities = torch.softmax(
                outputs.float(),
                dim=1
            )

            # Class 1 = Real
            real_scores = probabilities[:, 1]

            total_loss += loss.item() * labels.size(0)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_scores.extend(
                real_scores.cpu().numpy()
            )

    val_loss = total_loss / len(loader.dataset)

    all_labels = np.asarray(
        all_labels,
        dtype=int
    )

    all_scores = np.asarray(
        all_scores,
        dtype=float
    )

    metrics = compute_metrics(
        all_labels,
        all_scores
    )

    # --------------------------------------
    # Validation score distribution
    # --------------------------------------

    fake_scores = all_scores[all_labels == 0]
    real_scores = all_scores[all_labels == 1]

    if len(fake_scores) == 0 or len(real_scores) == 0:
        raise ValueError(
            "Validation data must contain both fake and real samples."
        )

    print("\nValidation score diagnostics (P(real)):") 

    print(
        f"Fake  - Mean: {fake_scores.mean():.4f}, "
        f"Median: {np.median(fake_scores):.4f}, "
        f"Range: {fake_scores.min():.4f}-{fake_scores.max():.4f}"
    )

    print(
        f"Real  - Mean: {real_scores.mean():.4f}, "
        f"Median: {np.median(real_scores):.4f}, "
        f"Range: {real_scores.min():.4f}-{real_scores.max():.4f}"
    )

    return val_loss, metrics


# ==========================================
# 7. FINAL TEST EVALUATION
# ==========================================

def evaluate_test(
    model,
    loader,
    criterion,
    validation_threshold
):

    print("\nEvaluating the held-out test set...")

    model.eval()

    total_loss = 0.0

    all_labels = []
    all_scores = []

    with torch.no_grad():

        for spectrograms, labels in loader:

            spectrograms = spectrograms.to(DEVICE)
            labels = labels.to(DEVICE)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):

                outputs = model(spectrograms)
                loss = criterion(outputs, labels)

            probabilities = torch.softmax(
                outputs.float(),
                dim=1
            )

            # Class 1 = Real
            real_scores = probabilities[:, 1]

            total_loss += loss.item() * labels.size(0)

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_scores.extend(
                real_scores.cpu().numpy()
            )

    test_loss = total_loss / len(loader.dataset)

    all_labels = np.asarray(
        all_labels,
        dtype=int
    )

    all_scores = np.asarray(
        all_scores,
        dtype=float
    )

    # Calculate EER and ROC-AUC from test scores.
    test_metrics = compute_metrics(
        all_labels,
        all_scores
    )

    # Use validation-selected threshold for predictions.
    test_predictions = (
        all_scores >= validation_threshold
    ).astype(int)

    test_metrics["accuracy"] = float(
        accuracy_score(
            all_labels,
            test_predictions
        ) * 100.0
    )

    test_metrics["precision"] = float(
        precision_score(
            all_labels,
            test_predictions,
            zero_division=0
        ) * 100.0
    )

    test_metrics["recall"] = float(
        recall_score(
            all_labels,
            test_predictions,
            zero_division=0
        ) * 100.0
    )

    test_metrics["f1"] = float(
        f1_score(
            all_labels,
            test_predictions,
            zero_division=0
        ) * 100.0
    )

    test_metrics["test_loss"] = float(test_loss)

    test_metrics["validation_threshold"] = float(
        validation_threshold
    )

    print("\n========== FINAL TEST RESULTS ==========")

    print(f"Test Loss:       {test_loss:.4f}")
    print(f"Test EER:        {test_metrics['eer_pct']:.2f}%")
    print(f"Test ROC-AUC:    {test_metrics['roc_auc']:.2f}%")
    print(f"Test Accuracy:   {test_metrics['accuracy']:.2f}%")
    print(f"Test Precision:  {test_metrics['precision']:.2f}%")
    print(f"Test Recall:     {test_metrics['recall']:.2f}%")
    print(f"Test F1-Score:   {test_metrics['f1']:.2f}%")

    print(
        f"Validation threshold used: "
        f"{validation_threshold:.6f}"
    )

    # Save raw prediction scores.
    save_scores(
        OUTPUT_DIR / "test_scores.csv",
        all_labels,
        all_scores
    )

    # Save final metrics.
    with open(
        OUTPUT_DIR / "test_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            test_metrics,
            file,
            indent=4
        )

    # Save confusion matrix.
    cm = confusion_matrix(
        all_labels,
        test_predictions,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Fake", "Actual Real"],
        columns=["Predicted Fake", "Predicted Real"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / "confusion_matrix.csv"
    )

    print("\nTest results saved successfully.")


# ==========================================
# 8. MAIN TRAINING LOOP
# ==========================================

def main():

    print("\nPreparing training...")

    train_loader, val_loader, test_loader = prepare_data()

    model, criterion, optimizer, scheduler = prepare_model()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    best_eer = float("inf")
    best_validation_threshold = None

    history = []

    print("\nStarting LCNN Experiment 3...")
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Device:", DEVICE)
    print("Output folder:", OUTPUT_DIR)

    for epoch in range(EPOCHS):

        print(
            f"\n========== EPOCH {epoch + 1}/{EPOCHS} =========="
        )

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler
        )

        val_loss, val_metrics = validate(
            model,
            val_loader,
            criterion
        )

        val_eer = val_metrics["eer_pct"]

        scheduler.step(val_eer)

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nTraining Loss:   {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation EER:  {val_eer:.2f}%")
        print(f"Validation AUC:  {val_metrics['roc_auc']:.2f}%")
        print(f"Learning Rate:   {current_lr:.6f}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_eer": val_eer,
            "val_roc_auc": val_metrics["roc_auc"],
            "val_threshold": val_metrics["eer_threshold"]
        })

        # Save best model using validation EER.
        if val_eer < best_eer:

            best_eer = val_eer

            best_validation_threshold = val_metrics[
                "eer_threshold"
            ]

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_eer": best_eer,
                    "eer_threshold": best_validation_threshold
                },
                OUTPUT_DIR / "best_model.pt"
            )

            print("\nBest model checkpoint saved!")

        # Save training history after every epoch.
        pd.DataFrame(history).to_csv(
            OUTPUT_DIR / "training_history.csv",
            index=False
        )

    print("\nLCNN TRAINING COMPLETED!")

    print(
        "Best Validation EER:",
        round(best_eer, 2),
        "%"
    )

    # Load best validation checkpoint.
    checkpoint = torch.load(
        OUTPUT_DIR / "best_model.pt",
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    best_validation_threshold = checkpoint["eer_threshold"]

    print("\nBest checkpoint loaded.")
    print("Best epoch:", checkpoint["epoch"])

    # Evaluate held-out test set after training.
    evaluate_test(
        model,
        test_loader,
        criterion,
        best_validation_threshold
    )

    print(
        "\nModel saved at:",
        OUTPUT_DIR / "best_model.pt"
    )

    print(
        "All LCNN training and evaluation steps completed!"
    )


if __name__ == "__main__":
    main()
