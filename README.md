# VoxGuard AI — Multi-Paradigm Speech Forensics & Explainable Audio Deepfake Detection

**VoxGuard AI** is a full-stack forensic audio deepfake detection and explainability platform built with **PyTorch**, **FastAPI**, and **React (Vite)**. Designed to detect synthetic, text-to-speech (TTS), and voice-cloned audio in real time, the system fuses three distinct deep learning paradigms—self-supervised speech transformers (**Wav2Vec2-XLS-R**), raw time-domain waveform networks (**RawNet2**), and spectro-temporal graph attention (**AASIST**)—paired with **time-slice and frequency sub-band occlusion Explainable AI (XAI)**.

---

## Problem Statement & Motivation

Modern neural vocoders and zero-shot voice cloning systems generate speech that is increasingly indistinguishable from genuine human speech to the human ear. Single-paradigm detectors suffer from complementary blind spots:
- **Frequency/Spectrogram CNNs (e.g., LCNN)** discard phase information and overfit to dataset-specific silence or recording conditions.
- **Raw Waveform Models (e.g., RawNet2)** capture fine-grained vocoder phase glitches at the sample level, but are sensitive to amplitude scaling and background noise.
- **Self-Supervised Speech Transformers (e.g., Wav2Vec2-XLS-R)** generalize strongly across speakers and acoustic conditions via high-level phonetic representations, but can be sensitive to heavy lossy codec compression.

**VoxGuard AI** resolves these trade-offs through **multi-paradigm ensemble fusion** and provides **human-interpretable forensic attribution** showing *when* (which `0.25s` segments) and *where* (which acoustic frequency sub-bands) synthetic artifacts occur.

---

## System Architecture & End-to-End Pipeline

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│                         1. SIGNAL ACQUISITION (Frontend)                     │
│  • Drag-and-Drop Upload (.WAV, .FLAC, .MP3, .M4A, .OGG)                      │
│  • Live Browser Microphone Capture (16-bit PCM WAV Encoder + WaveSurfer.js)  │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │ POST /api/analyze (multipart/form-data)
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                   2. STANDARDIZED 16 kHz AUDIO PIPELINE (FastAPI)            │
│  • Multi-Backend Decoder: librosa/soundfile with PyAV (FFmpeg) FLAC fallback │
│  • Mono Downmix & 16,000 Hz Resampling                                       │
│  • Leading/Trailing Silence Trimming (top_db=25) & Peak Gain Normalization   │
│  • Fixed 4.04s Input Window Standardization (64,600 samples)                 │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │
                 ┌─────────────────────┼─────────────────────┐
                 ▼                     ▼                     ▼
┌─────────────────────────┐ ┌─────────────────────┐ ┌──────────────────────────┐
│   Wav2Vec2-XLS-R (300M) │ │       RawNet2       │ │          AASIST          │
│  Self-Supervised Speech │ │  SincNet + ResNet-  │ │  Spectro-Temporal Graph  │
│       Transformer       │ │  GRU (1D Waveform)  │ │    Attention Network     │
│      Weight: 0.50       │ │    Weight: 0.35     │ │       Weight: 0.15       │
└────────────┬────────────┘ └──────────┬──────────┘ └────────────┬─────────────┘
             └─────────────────────────┼─────────────────────────┘
                                       ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│               3. ENSEMBLE CONSENSUS & XAI OCCLUSION ATTRIBUTION              │
│  • Weighted Verdict: P(Real) = 0.50·P_W2V + 0.35·P_RawNet2 + 0.15·P_AASIST   │
│  • Temporal Saliency: 16-slice (0.25s) waveform occlusion sensitivity        │
│  • Spectral Attribution: 5-band rFFT frequency masking (0–8 kHz)             │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Dataset, Training & Evaluation Methodology

- **Primary Benchmark Dataset:** **Fake-or-Real (`for-norm`)** — a standardized, class-balanced speech deepfake dataset comprising **53,868** training/validation utterances and **4,634** test utterances (`16 kHz` mono) covering diverse speakers and modern neural TTS generators.
- **Hardware & Optimization:** Trained and evaluated in PyTorch with CUDA acceleration (NVIDIA RTX A5000), saving best checkpoints based on validation Equal Error Rate (EER) and calibrated EER decision thresholds.
- **Evaluation Metrics:**
  - **Equal Error Rate (EER ↓):** Operating point where False Acceptance Rate (FAR) equals False Rejection Rate (FRR).
  - **ROC-AUC ↑:** Threshold-independent class separability across bonafide and spoofed speech.
  - **Classification Accuracy ↑:** Evaluated at calibrated thresholds and `0.50` ensemble consensus.

---

## Model Benchmarks (`for-norm` Test Split — 4,634 Utterances)

| Model Architecture | Modeling Paradigm | Test EER ↓ | ROC-AUC ↑ | Accuracy ↑ | Parameters | Key Architectural Observation |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Wav2Vec2-XLS-R (300M)** | Self-Supervised Speech Transformer | 4.14% | 99.22% | **94.30%** | 315.4M | Highest classification accuracy; strong cross-speaker phonetic representations |
| **RawNet2** | SincNet + ResNet-GRU (1D Raw Waveform) | **2.83%** | **99.51%** | 91.26% | 2.44M | Lowest EER; captures fine-grained time-domain phase & vocoder periodicity |
| **AASIST** | Spectro-Temporal Graph Attention | 29.07% | 79.11% | 66.90% | 0.16M | Ultra-lightweight graph architecture; acts as spectral-temporal tie-breaker |
| **LCNN** | 2D Spectrogram Max-Feature-Map CNN | 48.10% | 52.40% | 49.10% | — | Frequency-only baseline; exhibits severe domain shift on trimmed audio |

---

## Ablation Studies

### 1. Signal Normalization, Noise & Context Window Perturbations

| Ablation Condition | XLS-R EER ↓ | XLS-R AUC ↑ | XLS-R Acc ↑ | RawNet2 EER ↓ | RawNet2 AUC ↑ | Engineering Finding |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **P1. Clean Baseline (`4.04s`, `1.0x` Gain)** | 4.16% | 99.22% | 94.30% | 6.24% | 98.41% | Standardized `16 kHz` in-domain baseline |
| **P2. Low Gain (`0.1x` Unnormalized)** | 4.08% | 99.22% | 94.28% | 72.74% | 19.44% | RawNet2 fails without peak normalization; XLS-R is gain-invariant |
| **P3. Additive Background Noise (`15 dB` SNR)** | 23.85% | 87.40% | 59.95% | 33.77% | 76.49% | XLS-R retains `+10.9%` higher ROC-AUC under noisy mic conditions |
| **P4. Truncated Context (`2.0s` vs `4.04s`)** | **3.73%** | **99.36%** | **96.14%** | 6.45% | 98.36% | Dense active speech reduces zero-padding artifacts and improves XLS-R |

### 2. Multi-Paradigm Ensemble Fusion Sweep (`P_ens = w·P_W2V + (1-w)·P_RawNet2`)

| Fusion Configuration | Test EER ↓ | ROC-AUC ↑ | Accuracy (`@0.50`) ↑ | Design Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| `w = 0.00` (RawNet2 Only) | 6.24% | 98.41% | 62.30% | Raw waveform baseline at uncalibrated `0.50` threshold |
| `w = 0.25 W2V + 0.75 RawNet2` | **2.70%** | **99.63%** | 64.07% | Lowest overall EER (`2.70%`) and highest ROC-AUC (`99.63%`) |
| `w = 0.50 W2V + 0.50 RawNet2` | 3.04% | 99.59% | 76.87% | Balanced fusion; deployed with AASIST (`0.50 / 0.35 / 0.15`) for consensus stability |
| `w = 0.75 W2V + 0.25 RawNet2` | 3.34% | 99.46% | 93.07% | Strong in-domain accuracy; higher false-positive sensitivity on lossy codecs |
| `w = 1.00` (Wav2Vec2-XLS-R Only) | 4.16% | 99.22% | **94.30%** | Single self-supervised speech transformer baseline |

---

## Explainable AI (XAI) Forensics Engine

Rather than acting as a black-box classifier, VoxGuard AI computes **model-agnostic occlusion saliency** on every analyzed clip:
1. **Temporal Occlusion Heatmap (`16 × 0.25s` slices):** Systematically masks each `0.25s` segment of the `4.04s` waveform and measures the resulting drop in target-class probability, isolating the exact syllables or pauses where vocoder artifacts appear.
2. **Spectral Sub-Band Attribution (`rFFT` Occlusion):** Zeroes out five physical frequency ranges in the Fast Fourier Transform domain and reconstructs the waveform via `irFFT`:
   - `0–1 kHz`: Fundamental pitch (`F0`) & glottal pulse regularity
   - `1–2 kHz`: Lower vocal tract formants (`F1`–`F2`)
   - `2–4 kHz`: Upper formants (`F3`–`F4`) & speaker timbre
   - `4–6 kHz`: Fricatives & sibilant consonants (`/s/`, `/f/`, `/sh/`)
   - `6–8 kHz`: High-frequency neural vocoder phase/checkerboard artifacts

---

## Cross-Dataset Generalization & Future Work

- **Zero-Shot Cross-Codec Behavior (`ASVspoof 2021 DF`):** When evaluated zero-shot on `ASVspoof2021_DF_eval` (which passes both bonafide and spoofed speech through lossy MP3, AAC, M4A, and OGG codecs), `Wav2Vec2-XLS-R` exhibits increased sensitivity to codec quantization noise on bonafide audio, while `RawNet2` and `AASIST` stabilize ensemble consensus.
- **Planned Extensions:**
  - Fine-tuning `Wav2Vec2-XLS-R` and `RawNet2` with **RawBoost** noise augmentation and random **MP3/AAC/OGG codec compression** to improve cross-codec generalization.
  - Adding Grad-CAM++ layer-wise attention rollouts across transformer encoder blocks.

---

## API Specification

### `POST /api/analyze`
Accepts any standard audio file (`multipart/form-data` field `file`) and returns ensemble predictions, per-model probabilities, inference latency, and XAI saliency arrays.

```json
{
  "filename": "sample.wav",
  "sample_rate": 16000,
  "window_sec": 4.04,
  "ensemble": {
    "verdict": "FAKE",
    "prob_real": 18.42,
    "prob_fake": 81.58
  },
  "models": [
    {
      "name": "Wav2Vec2-XLS-R (300M)",
      "paradigm": "Self-Supervised Speech Transformer",
      "verdict": "FAKE",
      "prob_real": 4.98,
      "prob_fake": 95.02,
      "threshold": 0.5,
      "latency_ms": 23.4
    }
  ],
  "xai": {
    "summary": "Primary forensic evidence concentrated in 0–1 kHz (Pitch / F0) during window 0.0s–0.25s.",
    "temporal": [{ "segment": "0.0s–0.25s", "importance": 100.0 }],
    "spectral": [{ "band": "0–1 kHz (Pitch / F0)", "importance": 100.0 }]
  }
}
```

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
