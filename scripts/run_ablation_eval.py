import os
import sys
import json
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_curve, roc_auc_score, accuracy_score

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.models.wav2vec2_xlsr import Wav2Vec2XLSRDetector
from src.models.rawnet2 import RawNet2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TEST_CSV = os.path.join(ROOT_DIR, "manifests", "test_for_norm.csv")
OUT_JSON = os.path.join(ROOT_DIR, "outputs", "ablation_results.json")


class AblationTestDataset(Dataset):
    def __init__(self, csv_path: str, max_samples: int = 64600, gain: float = 1.0, snr_db: float | None = None):
        self.df = pd.read_csv(csv_path)
        self.max_samples = max_samples
        self.gain = gain
        self.snr_db = snr_db

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = row["filepath"]
        label = int(row["label"])

        try:
            audio, _ = sf.read(filepath, dtype="float32")
            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)
        except Exception:
            audio = np.zeros(self.max_samples, dtype=np.float32)

        if len(audio) == 0:
            audio = np.zeros(self.max_samples, dtype=np.float32)
        elif len(audio) < self.max_samples:
            audio = np.pad(audio, (0, self.max_samples - len(audio)), mode="wrap")
        else:
            audio = audio[: self.max_samples]

        # Apply amplitude gain ablation
        audio = audio * self.gain

        # Apply additive Gaussian noise at target SNR (dB)
        if self.snr_db is not None:
            sig_power = np.mean(audio ** 2) + 1e-12
            noise_power = sig_power / (10 ** (self.snr_db / 10.0))
            rng = np.random.default_rng(seed=idx)
            noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
            audio = audio + noise

        return torch.from_numpy(audio), torch.tensor(label, dtype=torch.long)


def compute_metrics(y_true, real_probs):
    y_true = np.asarray(y_true)
    real_probs = np.asarray(real_probs)
    fpr, tpr, _ = roc_curve(y_true, real_probs, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0) * 100.0
    auc = float(roc_auc_score(y_true, real_probs)) * 100.0
    acc = float(accuracy_score(y_true, (real_probs >= 0.5).astype(int))) * 100.0
    return {"eer": round(eer, 2), "auc": round(auc, 2), "acc": round(acc, 2)}


@torch.no_grad()
def get_predictions(model, loader):
    model.eval()
    labels_all, probs_all = [], []
    for wavs, labels in loader:
        wavs = wavs.to(DEVICE)
        with torch.amp.autocast("cuda", enabled=(DEVICE.type == "cuda")):
            logits = model(wavs)
            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        labels_all.extend(labels.numpy().tolist())
        probs_all.extend(probs.cpu().numpy().tolist())
    return np.array(labels_all), np.array(probs_all)


def main():
    print(f"Running Ablation Studies on {DEVICE}...")

    w2v = Wav2Vec2XLSRDetector(freeze_encoder=True).to(DEVICE)
    w2v_ckpt = torch.load(os.path.join(ROOT_DIR, "outputs", "wav2vec2_xlsr", "best_model.pt"), map_location=DEVICE, weights_only=False)
    w2v.load_state_dict(w2v_ckpt["model_state_dict"])

    rn2 = RawNet2(num_classes=2, sample_rate=16000).to(DEVICE)
    rn2_ckpt = torch.load(os.path.join(ROOT_DIR, "outputs", "rawnet2_experiment_1", "best_model.pt"), map_location=DEVICE, weights_only=False)
    rn2.load_state_dict(rn2_ckpt["model_state_dict"])

    conditions = [
        ("P1_Clean_4.04s", {"max_samples": 64600, "gain": 1.0, "snr_db": None}),
        ("P2_LowGain_0.1x", {"max_samples": 64600, "gain": 0.1, "snr_db": None}),
        ("P3_Noisy_15dB_SNR", {"max_samples": 64600, "gain": 1.0, "snr_db": 15.0}),
        ("P4_ShortWindow_2.0s", {"max_samples": 32000, "gain": 1.0, "snr_db": None}),
    ]

    results = {"preprocessing_ablation": {}, "ensemble_ablation": {}}
    clean_y, clean_w2v_p, clean_rn2_p = None, None, None

    for name, kwargs in conditions:
        ds = AblationTestDataset(TEST_CSV, **kwargs)
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        y_true, w2v_probs = get_predictions(w2v, loader)
        _, rn2_probs = get_predictions(rn2, loader)

        w2v_m = compute_metrics(y_true, w2v_probs)
        rn2_m = compute_metrics(y_true, rn2_probs)
        results["preprocessing_ablation"][name] = {"Wav2Vec2_XLSR": w2v_m, "RawNet2": rn2_m}
        print(f"[{name}] Wav2Vec2: {w2v_m} | RawNet2: {rn2_m}")

        if name == "P1_Clean_4.04s":
            clean_y, clean_w2v_p, clean_rn2_p = y_true, w2v_probs, rn2_probs

    print("\n--- Ensemble Weight Sweep (w * Wav2Vec2 + (1-w) * RawNet2) ---")
    for w in [0.0, 0.25, 0.50, 0.55, 0.75, 1.0]:
        ens_probs = w * clean_w2v_p + (1.0 - w) * clean_rn2_p
        m = compute_metrics(clean_y, ens_probs)
        key = f"w_w2v_{w:.2f}_rn2_{1-w:.2f}"
        results["ensemble_ablation"][key] = m
        print(f"[{key}] EER: {m['eer']}% | AUC: {m['auc']}% | Acc: {m['acc']}%")

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved complete ablation results to: {OUT_JSON}")


if __name__ == "__main__":
    main()