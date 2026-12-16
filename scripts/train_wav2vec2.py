import os
import sys
import json
import time
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.models.wav2vec2_xlsr import Wav2Vec2XLSRDetector

TARGET_SR = 16000
MAX_SAMPLES = 64600
BATCH_SIZE = 32
EPOCHS = 8
FREEZE_EPOCHS = 3
OUTPUT_DIR = os.path.join(ROOT_DIR, "outputs", "wav2vec2_xlsr")


class ForNormWaveformDataset(Dataset):
    def __init__(self, csv_path: str, is_train: bool = False):
        self.df = pd.read_csv(csv_path)
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = row["filepath"]
        label = int(row["label"])

        try:
            audio, sr = sf.read(filepath, dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
        except Exception:
            audio = np.zeros(MAX_SAMPLES, dtype=np.float32)

        if len(audio) == 0:
            audio = np.zeros(MAX_SAMPLES, dtype=np.float32)
        elif len(audio) < MAX_SAMPLES:
            pad_len = MAX_SAMPLES - len(audio)
            audio = np.pad(audio, (0, pad_len), mode="wrap")
        elif len(audio) > MAX_SAMPLES:
            if self.is_train:
                start = np.random.randint(0, len(audio) - MAX_SAMPLES + 1)
            else:
                start = 0
            audio = audio[start : start + MAX_SAMPLES]

        return torch.from_numpy(audio), torch.tensor(label, dtype=torch.long)


def compute_metrics(y_true, real_probs):
    y_true = np.asarray(y_true)
    real_probs = np.asarray(real_probs)

    fpr, tpr, _ = roc_curve(y_true, real_probs, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0) * 100.0
    auc = float(roc_auc_score(y_true, real_probs)) * 100.0
    preds = (real_probs >= 0.5).astype(int)
    acc = float(accuracy_score(y_true, preds)) * 100.0
    return {"eer": round(eer, 2), "auc": round(auc, 2), "acc": round(acc, 2)}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels = []
    all_real_probs = []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    for waveforms, labels in loader:
        waveforms = waveforms.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(waveforms)
            loss = criterion(logits, labels)

        probs = torch.softmax(logits, dim=-1)[:, 1]
        total_loss += loss.item() * labels.size(0)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_real_probs.extend(probs.cpu().numpy().tolist())

    metrics = compute_metrics(all_labels, all_real_probs)
    metrics["loss"] = round(total_loss / len(loader.dataset), 4)
    return metrics


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Wav2Vec2-XLS-R on device: {device}")

    train_ds = ForNormWaveformDataset(os.path.join(ROOT_DIR, "manifests", "train_for_norm.csv"), is_train=True)
    val_ds = ForNormWaveformDataset(os.path.join(ROOT_DIR, "manifests", "val_for_norm.csv"), is_train=False)
    test_ds = ForNormWaveformDataset(os.path.join(ROOT_DIR, "manifests", "test_for_norm.csv"), is_train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = Wav2Vec2XLSRDetector(freeze_encoder=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_val_eer = float("inf")
    best_ckpt_path = os.path.join(OUTPUT_DIR, "best_model.pt")

    for epoch in range(1, EPOCHS + 1):
        if epoch == FREEZE_EPOCHS + 1:
            print(f"\n[Stage 2] Unfreezing top 4 XLS-R transformer layers at Epoch {epoch} (lr=2e-5)...")
            model.unfreeze_top_layers(num_layers=4)
            optimizer = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=2e-5,
                weight_decay=1e-4,
            )

        model.train()
        start_t = time.time()

        for step, (waveforms, labels) in enumerate(train_loader, start=1):
            waveforms = waveforms.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(waveforms)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if step % 200 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/{EPOCHS} | Step {step}/{len(train_loader)} | Train Loss: {loss.item():.4f}")

        val_metrics = evaluate(model, val_loader, device)
        elapsed = round(time.time() - start_t, 1)
        print(
            f"--> Epoch {epoch} ({elapsed}s) | Val Loss: {val_metrics['loss']} | "
            f"Val EER: {val_metrics['eer']}% | Val AUC: {val_metrics['auc']}% | Val Acc: {val_metrics['acc']}%"
        )

        if val_metrics["eer"] < best_val_eer:
            best_val_eer = val_metrics["eer"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_metrics": val_metrics,
                },
                best_ckpt_path,
            )
            print(f"    [Saved Best Checkpoint] Val EER improved to {best_val_eer}%")

    print("\nEvaluating best Wav2Vec2-XLS-R checkpoint on test_for_norm.csv...")
    ckpt = torch.load(best_ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate(model, test_loader, device)
    print(f"=== TEST RESULTS (for-norm) === EER: {test_metrics['eer']}% | AUC: {test_metrics['auc']}% | Acc: {test_metrics['acc']}%")

    with open(os.path.join(OUTPUT_DIR, "test_metrics.json"), "w") as f:
        json.dump({"val": ckpt["val_metrics"], "test": test_metrics}, f, indent=2)


if __name__ == "__main__":
    main()