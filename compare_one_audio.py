
import soundfile as sf
import numpy as np

train_path = r"C:\Users\PRO-LAB-3\Desktop\deepfake\for-norm\training\real\file1.wav_16k.wav_norm.wav_mono.wav_silence.wav"
test_path = r"C:\Users\PRO-LAB-3\Desktop\deepfake\for-norm\testing\real\file1.wav_16k.wav_norm.wav_mono.wav_silence.wav"

train, sr1 = sf.read(train_path)
test, sr2 = sf.read(test_path)

print("Sample rates:", sr1, sr2)
print("Durations:", len(train) / sr1, len(test) / sr2)

n = min(len(train), len(test))
a = train[:n].astype(np.float64)
b = test[:n].astype(np.float64)

a -= np.mean(a)
b -= np.mean(b)

similarity = np.dot(a, b) / (
    np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
)

print("Direct waveform similarity:", round(float(similarity), 4))
