
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

from torch.utils.data import Dataset

SAMPLE_RATE = 16000
TARGET_LENGTH = 64600


def preprocess_audio(path, is_train=False):
    """Load and standardize one audio file."""

    waveform, sr = sf.read(
        str(path),
        dtype="float32",
        always_2d=False
    )

    # Convert multi-channel audio to mono
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1)

    waveform = np.asarray(waveform, dtype=np.float32)

    if len(waveform) == 0:
        raise ValueError(f"Empty audio file: {path}")

    # Resample if necessary
    if sr != SAMPLE_RATE:
        audio_tensor = torch.from_numpy(waveform)
        audio_tensor = torchaudio.functional.resample(
            audio_tensor,
            orig_freq=sr,
            new_freq=SAMPLE_RATE
        )
        waveform = audio_tensor.numpy()

    # Peak normalization
    peak = np.max(np.abs(waveform))

    if peak > 1e-8:
        waveform = waveform / peak

    # Pad short audio with zeros (silence)
    if len(waveform) < TARGET_LENGTH:
        padding_length = TARGET_LENGTH - len(waveform)

        waveform = np.pad(
            waveform,
            (0, padding_length),
            mode="constant",
            constant_values=0
        )

    # Crop long audio
    elif len(waveform) > TARGET_LENGTH:
        max_start = len(waveform) - TARGET_LENGTH

        if is_train:
            start = np.random.randint(0, max_start + 1)
        else:
            start = max_start // 2

        waveform = waveform[start:start + TARGET_LENGTH]

    return torch.from_numpy(
        waveform.astype(np.float32)
    )


class AudioDeepfakeDataset(Dataset):

    def __init__(self, manifest_path, is_train=False):

        self.df = pd.read_csv(manifest_path)
        self.is_train = is_train

        required_columns = {
            "filepath", "label", "dataset", "split"
        }

        if not required_columns.issubset(self.df.columns):
            raise ValueError("Manifest columns are incorrect.")

        if self.df.empty:
            raise ValueError("Manifest is empty.")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        waveform = preprocess_audio(
            row["filepath"],
            is_train=self.is_train
        )

        label = int(row["label"])

        return waveform, label
