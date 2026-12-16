import sys
from pathlib import Path

import gradio as gr
import torch

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from src.dataset import preprocess_audio
from src.models.rawnet2 import RawNet2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = (
    PROJECT_DIR / "outputs" / "rawnet2_experiment_1" / "best_model.pt"
)


def load_rawnet2():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"RawNet2 checkpoint not found at: {CHECKPOINT_PATH}"
        )

    model = RawNet2(num_classes=2, sample_rate=16000).to(DEVICE)
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    threshold = float(checkpoint["eer_threshold"])
    print(f"[app] RawNet2 loaded from epoch {checkpoint['epoch']} | device = {DEVICE}")
    return model, threshold


MODEL, THRESHOLD = load_rawnet2()


def predict_audio(audio_path):
    if audio_path is None:
        return "Please upload or record an audio file.", {}

    # Standardize audio to 16 kHz mono, 4.04s using the exact project pipeline
    waveform = preprocess_audio(audio_path, is_train=False)
    waveform = waveform.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = MODEL(waveform)
        probs = torch.softmax(logits.float(), dim=1)[0]

    prob_fake = float(probs[0].item())
    prob_real = float(probs[1].item())

    # Classify using RawNet2's validation-selected EER threshold
    if prob_real >= THRESHOLD:
        verdict = (
            f"GENUINE HUMAN SPEECH (REAL)\n"
            f"P(Real): {prob_real * 100:.2f}% | "
            f"Decision Threshold: {THRESHOLD:.4f}"
        )
    else:
        verdict = (
            f"SPOOFED / AI-GENERATED SPEECH (FAKE)\n"
            f"P(Fake): {prob_fake * 100:.2f}% | "
            f"P(Real): {prob_real * 100:.2f}% | "
            f"Decision Threshold: {THRESHOLD:.4f}"
        )

    scores = {
        "Real (Genuine Speech)": prob_real,
        "Fake (Spoofed Speech)": prob_fake
    }
    return verdict, scores


demo = gr.Interface(
    fn=predict_audio,
    inputs=gr.Audio(type="filepath", label="Upload Audio File (.wav / .mp3)"),
    outputs=[
        gr.Textbox(label="Detection Verdict", lines=3),
        gr.Label(label="Model Confidence Scores")
    ],
    title="Spoofed Speech (Audio Deepfake) Detection — RawNet2",
    description=(
        "Upload a speech recording to classify it as Genuine (Real) or "
        "Spoofed (Fake) using our best-performing RawNet2 model "
        "(Test Accuracy: 91.26%, Test EER: 2.83%, Test ROC-AUC: 99.51%)."
    ),
    flagging_mode="never"
)


if __name__ == "__main__":
    demo.launch()