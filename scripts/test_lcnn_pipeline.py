
import sys
from pathlib import Path

import torch
import torchaudio

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.dataset import AudioDeepfakeDataset
from src.models.lcnn import LCNN

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load one training batch
dataset = AudioDeepfakeDataset(
    PROJECT_DIR / "manifests" / "train.csv",
    is_train=False
)

waveforms = []
labels = []

for i in range(4):
    waveform, label = dataset[i]
    waveforms.append(waveform)
    labels.append(label)

waveforms = torch.stack(waveforms).to(DEVICE)
labels = torch.tensor(labels).to(DEVICE)

print("Waveform shape:", waveforms.shape)
print("Labels:", labels.tolist())

# Convert waveforms into Log-Mel spectrograms
mel_transform = torchaudio.transforms.MelSpectrogram(
    sample_rate=16000,
    n_fft=512,
    hop_length=160,
    n_mels=64
).to(DEVICE)

with torch.no_grad():
    spectrograms = mel_transform(waveforms)
    spectrograms = torch.log(spectrograms.clamp(min=1e-6))
    spectrograms = spectrograms.unsqueeze(1)

print("Spectrogram shape:", spectrograms.shape)

# Pass through LCNN
model = LCNN(num_classes=2).to(DEVICE)
model.eval()

with torch.no_grad():
    outputs = model(spectrograms)

print("Model output shape:", outputs.shape)
print("GPU used:", DEVICE)

assert waveforms.shape == (4, 64600)
assert spectrograms.shape == (4, 1, 64, 404)
assert outputs.shape == (4, 2)

print("\nACTUAL AUDIO PIPELINE TEST PASSED!")
