# VoxGuard AI — Multi-Paradigm Speech Forensics & Explainable Audio Deepfake Detection

**VoxGuard AI** is a full-stack forensic audio deepfake detection console built with **PyTorch**, **FastAPI**, and **React (Vite)**. It combines three complementary deep learning paradigms—self-supervised speech transformers (**Wav2Vec2-XLS-R**), raw time-domain waveform networks (**RawNet2**), and spectro-temporal graph attention (**AASIST**)—alongside **time-slice and frequency sub-band occlusion Explainable AI (XAI)** to detect synthetic and voice-cloned speech in real time.

---

## Key Features

- **Multi-Paradigm Ensemble Consensus:** Combines `Wav2Vec2-XLS-R (300M)`, `RawNet2`, and `AASIST` using a weighted consensus (`0.50 Wav2Vec2-XLS-R + 0.35 RawNet2 + 0.15 AASIST`) to balance high-level phonetic generalization with fine-grained raw waveform phase analysis.
- **Explainable AI (XAI) Occlusion Saliency:**
  - **16-Slice Temporal Saliency Heatmap:** Masks `0.25s` segments across the `4.04s` speech window to highlight exact timestamps containing vocoder artifacts.
  - **5-Band Spectral Attribution (`rFFT` Occlusion):** Measures model sensitivity across `0–1 kHz` (Pitch/F0), `1–2 kHz` (Lower Formants), `2–4 kHz` (Upper Formants), `4–6 kHz` (Fricatives/Sibilants), and `6–8 kHz` (Vocoder High-Frequency Artifacts).
- **16 kHz Mono Signal Pipeline:** Automatic resampling, silence trimming (`top_db=25`), peak amplitude normalization, and multi-backend decoding (`librosa`/`soundfile` with `PyAV` FFmpeg fallback for `.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`).
- **Live Browser Waveform & Mic Capture:** Interactive `WaveSurfer.js` waveform visualizer with built-in 16-bit PCM browser microphone recording.
- **Interactive Benchmarks & Ablation Dashboard:** Built-in evaluation tables documenting 4-model benchmarks, signal perturbation ablations, and ensemble fusion weight sweeps.

---

## Model Benchmarks (`for-norm` Test Split — 4,634 Utterances)

| Model Architecture | Modeling Paradigm | Test EER ↓ | ROC-AUC ↑ | Accuracy ↑ | Parameters |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Wav2Vec2-XLS-R (300M)** | Self-Supervised Speech Transformer | 4.14% | 99.22% | **94.30%** | 315.4M |
| **RawNet2** | SincNet + ResNet-GRU (1D Raw Waveform) | **2.83%** | **99.51%** | 91.26% | 2.44M |
| **AASIST** | Spectro-Temporal Graph Attention | 29.07% | 79.11% | 66.90% | 0.16M |
| **LCNN** | 2D Spectrogram Max-Feature-Map CNN | 48.10% | 52.40% | 49.10% | — |

### Ablation Highlights
- **Amplitude Normalization:** RawNet2 EER degrades from `6.24%` to `72.74%` on `0.1x` unnormalized audio, whereas `Wav2Vec2-XLS-R` remains invariant (`4.08%` EER).
- **Ensemble Fusion:** Blending `Wav2Vec2-XLS-R` and `RawNet2` lowers EER from `4.16%` (single SSL baseline) to `2.70%–3.34%` while preserving high classification accuracy.

---

## Project Structure

```text
audio-deepfake-detection/
├── backend/
│   └── api.py                  # FastAPI inference server, PyAV audio loader & XAI engine
├── frontend/
│   ├── src/
│   │   ├── App.jsx             # React forensic console, WaveSurfer UI, XAI & ablation views
│   │   └── App.css             # Dark glassmorphism forensic theme
│   └── package.json
├── src/
│   ├── dataset.py              # 16 kHz audio preprocessing & window standardization
│   └── models/
│       ├── wav2vec2_xlsr.py    # Wav2Vec2-XLS-R classifier architecture
│       ├── rawnet2.py          # RawNet2 SincNet-GRU architecture
│       └── aasist.py           # AASIST graph attention architecture
├── scripts/                    # Training, evaluation & ablation experiment scripts
├── outputs/
│   └── ablation_results.json   # Saved benchmark & ablation metrics
└── .gitignore
```

---

## Setup & Local Execution

### 1. Prerequisites
- Python 3.10+ with PyTorch (CUDA recommended), `fastapi`, `uvicorn`, `librosa`, `soundfile`, `av`, and `transformers`
- Node.js 18+ and `npm`
- Trained model checkpoints placed in:
  - `outputs/wav2vec2_xlsr/best_model.pt`
  - `outputs/rawnet2_experiment_1/best_model.pt`
  - `outputs/aasist_experiment_1/best_model.pt`

### 2. Start the FastAPI Backend (`127.0.0.1:8080`)
```powershell
cd audio-deepfake-detection
python -m uvicorn backend.api:app --reload --host 127.0.0.1 --port 8080
```

### 3. Start the React Frontend (`localhost:5173`)
```powershell
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173/` in Chrome to run live audio detection and inspect XAI attributions.

---

## Team & Contributors

Department of Computer Science and Engineering (Data Science), B.M.S. College of Engineering (BMSCE)

| Name | USN |
| :--- | :--- |
| **Tanisha Pradeep** | `1BM24CD066` |
| **Saanvi Shivakumar Balekai** | `1BM24CD055` |
| **Priyanka Srinivas** | `1BM24CD042` |
| **Shraddha Hebbar** | `1BM24CD021` |