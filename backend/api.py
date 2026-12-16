import os
import sys
import time
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from src.dataset import preprocess_audio
from src.models.wav2vec2_xlsr import Wav2Vec2XLSRDetector
from src.models.rawnet2 import RawNet2
from src.models.aasist import AASIST

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CKPT_PATHS = {
    "wav2vec2": PROJECT_DIR / "outputs" / "wav2vec2_xlsr" / "best_model.pt",
    "rawnet2": PROJECT_DIR / "outputs" / "rawnet2_experiment_1" / "best_model.pt",
    "aasist": PROJECT_DIR / "outputs" / "aasist_experiment_1" / "best_model.pt",
}

app = FastAPI(title="VoxGuard AI — Audio Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS = {}
THRESHOLDS = {}


def load_all_models():
    print(f"[API] Loading models on device: {DEVICE}")

    if CKPT_PATHS["wav2vec2"].exists():
        w2v = Wav2Vec2XLSRDetector(freeze_encoder=True).to(DEVICE)
        ckpt = torch.load(CKPT_PATHS["wav2vec2"], map_location=DEVICE, weights_only=False)
        w2v.load_state_dict(ckpt["model_state_dict"])
        w2v.eval()
        MODELS["wav2vec2"] = w2v
        THRESHOLDS["wav2vec2"] = float(ckpt.get("eer_threshold", 0.5))
        print("[API] Loaded Wav2Vec2-XLS-R")

    if CKPT_PATHS["rawnet2"].exists():
        rn2 = RawNet2(num_classes=2, sample_rate=16000).to(DEVICE)
        ckpt = torch.load(CKPT_PATHS["rawnet2"], map_location=DEVICE, weights_only=False)
        rn2.load_state_dict(ckpt["model_state_dict"])
        rn2.eval()
        MODELS["rawnet2"] = rn2
        THRESHOLDS["rawnet2"] = float(ckpt.get("eer_threshold", 0.5))
        print("[API] Loaded RawNet2")

    if CKPT_PATHS["aasist"].exists():
        aasist = AASIST(num_classes=2, sample_rate=16000).to(DEVICE)
        ckpt = torch.load(CKPT_PATHS["aasist"], map_location=DEVICE, weights_only=False)
        aasist.load_state_dict(ckpt["model_state_dict"])
        aasist.eval()
        MODELS["aasist"] = aasist
        THRESHOLDS["aasist"] = float(ckpt.get("eer_threshold", 0.5))
        print("[API] Loaded AASIST")


@app.on_event("startup")
def startup_event():
    load_all_models()


def decode_audio_16k_mono(file_path: str) -> np.ndarray:
    """
    Loads audio at 16 kHz mono using librosa/soundfile first, falling back to
    PyAV (bundled FFmpeg) when libsndfile hits non-standard FLAC frames.
    """
    try:
        y, _ = librosa.load(file_path, sr=16000, mono=True)
        return y.astype(np.float32)
    except Exception:
        import av

        chunks = []
        with av.open(file_path) as container:
            resampler = av.audio.resampler.AudioResampler(
                format="fltp", layout="mono", rate=16000
            )
            for frame in container.decode(audio=0):
                for out_frame in resampler.resample(frame):
                    chunks.append(out_frame.to_ndarray().reshape(-1))
            for out_frame in resampler.resample(None):
                chunks.append(out_frame.to_ndarray().reshape(-1))

        if not chunks:
            return np.zeros(16000, dtype=np.float32)
        return np.concatenate(chunks, axis=0).astype(np.float32)


def run_single_model(key: str, waveform: torch.Tensor):
    model = MODELS[key]
    thresh = THRESHOLDS.get(key, 0.5)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(waveform)
        probs = torch.softmax(logits.float(), dim=1)[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    prob_fake = float(probs[0].item())
    prob_real = float(probs[1].item())
    verdict = "REAL" if prob_real >= thresh else "FAKE"

    return {
        "verdict": verdict,
        "prob_real": round(prob_real * 100.0, 2),
        "prob_fake": round(prob_fake * 100.0, 2),
        "threshold": round(thresh, 4),
        "latency_ms": latency_ms,
    }


@torch.no_grad()
def compute_xai_attribution(waveform_1d: torch.Tensor, base_prob_fake: float, base_prob_real: float, verdict: str):
    """
    Model-agnostic Time-Slice & Frequency Sub-Band Occlusion XAI.
    Measures how much the predicted class probability drops when each segment or frequency band is masked.
    """
    explainer_model = MODELS.get("rawnet2") or MODELS.get("wav2vec2")
    if explainer_model is None:
        return {"temporal": [], "spectral": [], "summary": ""}

    total_samples = waveform_1d.shape[0]
    target_class = 0 if verdict == "FAKE" else 1
    base_score = (base_prob_fake if verdict == "FAKE" else base_prob_real) / 100.0

    # 1. Temporal Occlusion: 16 equal time slices (~0.25s each)
    num_slices = 16
    slice_len = total_samples // num_slices
    masked_batches = []
    for i in range(num_slices):
        w_masked = waveform_1d.clone()
        start = i * slice_len
        end = total_samples if i == num_slices - 1 else (i + 1) * slice_len
        w_masked[start:end] = 0.0
        masked_batches.append(w_masked)

    # 2. Spectral Sub-Band Occlusion via rFFT masking (5 acoustic bands)
    bands = [
        ("0–1 kHz (Pitch / F0)", 0, 1000),
        ("1–2 kHz (Lower Formants)", 1000, 2000),
        ("2–4 kHz (Upper Formants)", 2000, 4000),
        ("4–6 kHz (Fricatives / Sibilants)", 4000, 6000),
        ("6–8 kHz (Vocoder High-Freq)", 6000, 8000),
    ]
    fft_vals = torch.fft.rfft(waveform_1d)
    freqs = torch.fft.rfftfreq(total_samples, d=1.0 / 16000.0)

    for _, f_low, f_high in bands:
        fft_masked = fft_vals.clone()
        band_mask = (freqs >= f_low) & (freqs < f_high)
        fft_masked[band_mask] = 0.0 + 0.0j
        w_band_removed = torch.fft.irfft(fft_masked, n=total_samples)
        masked_batches.append(w_band_removed)

    batch_tensor = torch.stack(masked_batches, dim=0).to(DEVICE)
    logits = explainer_model(batch_tensor)
    probs = torch.softmax(logits.float(), dim=1)[:, target_class].cpu().numpy()

    # Attribution = drop in target confidence when region is removed (clipped >= 0, normalized to 0-100%)
    raw_drops = np.maximum(0.0, base_score - probs)
    temp_drops = raw_drops[:num_slices]
    spec_drops = raw_drops[num_slices:]

    temp_max = float(temp_drops.max()) if temp_drops.max() > 1e-6 else 1.0
    spec_max = float(spec_drops.max()) if spec_drops.max() > 1e-6 else 1.0

    temporal_items = []
    for i, drop in enumerate(temp_drops):
        t_start = round((i * slice_len) / 16000.0, 2)
        t_end = round(((i + 1) * slice_len) / 16000.0, 2)
        temporal_items.append({
            "segment": f"{t_start}s–{t_end}s",
            "importance": round((float(drop) / temp_max) * 100.0, 1),
        })

    spectral_items = []
    for (label, _, _), drop in zip(bands, spec_drops):
        spectral_items.append({
            "band": label,
            "importance": round((float(drop) / spec_max) * 100.0, 1),
        })

    top_band = max(spectral_items, key=lambda x: x["importance"])["band"]
    top_time = max(temporal_items, key=lambda x: x["importance"])["segment"]
    summary = (
        f"Primary forensic evidence concentrated in {top_band} during window {top_time}."
    )

    return {
        "temporal": temporal_items,
        "spectral": spectral_items,
        "summary": summary,
    }


@app.post("/api/analyze")
async def analyze_audio(file: UploadFile = File(...)):
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    raw_tmp = None
    clean_wav_tmp = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            raw_tmp = tmp.name

        # Decode at 16 kHz mono (with PyAV fallback for stubborn FLAC frames)
        y = decode_audio_16k_mono(raw_tmp)

        # Trim leading/trailing silence and peak-normalize to match for-norm preprocessing
        y_trimmed, _ = librosa.effects.trim(y, top_db=25)
        if len(y_trimmed) > 1600:
            y = y_trimmed
        max_amp = float(abs(y).max()) if len(y) > 0 else 0.0
        if max_amp > 1e-6:
            y = y / max_amp

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wtmp:
            clean_wav_tmp = wtmp.name
        sf.write(clean_wav_tmp, y, 16000, subtype="PCM_16")

        waveform = preprocess_audio(clean_wav_tmp, is_train=False)
        waveform_batch = waveform.unsqueeze(0).to(DEVICE)

        model_results = []
        probs_real_map = {}

        if "wav2vec2" in MODELS:
            res = run_single_model("wav2vec2", waveform_batch)
            probs_real_map["wav2vec2"] = res["prob_real"]
            model_results.append({
                "name": "Wav2Vec2-XLS-R (300M)",
                "paradigm": "Self-Supervised Speech Transformer",
                **res,
            })

        if "rawnet2" in MODELS:
            res = run_single_model("rawnet2", waveform_batch)
            probs_real_map["rawnet2"] = res["prob_real"]
            model_results.append({
                "name": "RawNet2",
                "paradigm": "SincNet + ResNet-GRU (1D Raw Waveform)",
                **res,
            })

        if "aasist" in MODELS:
            res = run_single_model("aasist", waveform_batch)
            probs_real_map["aasist"] = res["prob_real"]
            model_results.append({
                "name": "AASIST",
                "paradigm": "Spectro-Temporal Graph Attention Network",
                **res,
            })

        # Multi-paradigm weighted consensus: 0.50 Wav2Vec2-XLS-R + 0.35 RawNet2 + 0.15 AASIST
        w2v_p = probs_real_map.get("wav2vec2", 50.0)
        rn2_p = probs_real_map.get("rawnet2", 50.0)
        aas_p = probs_real_map.get("aasist", 50.0)
        ens_real = round(0.50 * w2v_p + 0.35 * rn2_p + 0.15 * aas_p, 2)
        ens_fake = round(100.0 - ens_real, 2)
        ens_verdict = "REAL" if ens_real >= 50.0 else "FAKE"

        xai_data = compute_xai_attribution(waveform, ens_fake, ens_real, ens_verdict)

        return {
            "filename": file.filename,
            "sample_rate": 16000,
            "window_sec": round(waveform.shape[-1] / 16000.0, 2),
            "ensemble": {
                "verdict": ens_verdict,
                "prob_real": ens_real,
                "prob_fake": ens_fake,
            },
            "models": model_results,
            "xai": xai_data,
        }

    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        for p in (raw_tmp, clean_wav_tmp):
            if p and os.path.exists(p):
                os.remove(p)