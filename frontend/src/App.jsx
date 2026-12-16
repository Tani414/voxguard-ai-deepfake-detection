import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import axios from "axios";
import {
  ShieldAlert,
  ShieldCheck,
  Upload,
  Mic,
  Square,
  Play,
  Pause,
  Activity,
  BarChart3,
  Cpu,
  Radio,
  Eye,
} from "lucide-react";
import "./App.css";

const API_BASE = "http://127.0.0.1:8080";

const BENCHMARK_ROWS = [
  {
    model: "Wav2Vec2-XLS-R (300M)",
    paradigm: "Self-Supervised Transformer",
    eer: "4.14%",
    auc: "99.22%",
    acc: "94.30%",
    params: "315.4M",
    note: "Best overall classification accuracy; strong cross-domain speech representations",
  },
  {
    model: "RawNet2",
    paradigm: "SincNet + ResNet-GRU (1D)",
    eer: "2.83%",
    auc: "99.51%",
    acc: "91.26%",
    params: "2.44M",
    note: "Lowest EER; captures fine-grained raw time-domain phase & vocoder artifacts",
  },
  {
    model: "AASIST",
    paradigm: "Spectro-Temporal Graph Attention",
    eer: "29.07%",
    auc: "79.11%",
    acc: "66.90%",
    params: "0.16M",
    note: "Ultra-lightweight graph network; sensitive to amplitude normalization",
  },
  {
    model: "LCNN",
    paradigm: "2D Spectrogram Max-Feature-Map CNN",
    eer: "48.10%",
    auc: "52.40%",
    acc: "49.10%",
    note: "Baseline frequency-domain CNN; exhibits domain shift on silence-trimmed audio",
  },
];

const PREPROCESSING_ABLATION_ROWS = [
  {
    condition: "P1. Clean Baseline (4.04s, 1.0x Gain)",
    w2vEer: "4.16%",
    w2vAuc: "99.22%",
    w2vAcc: "94.30%",
    rn2Eer: "6.24%",
    rn2Auc: "98.41%",
    finding: "Baseline in-domain performance on standardized 16 kHz speech",
  },
  {
    condition: "P2. Unnormalized Low Gain (0.1x Amplitude)",
    w2vEer: "4.08%",
    w2vAuc: "99.22%",
    w2vAcc: "94.28%",
    rn2Eer: "72.74%",
    rn2Auc: "19.44%",
    finding: "RawNet2 fails without peak normalization; XLS-R stays completely invariant",
  },
  {
    condition: "P3. Additive Background Noise (15 dB SNR)",
    w2vEer: "23.85%",
    w2vAuc: "87.40%",
    w2vAcc: "59.95%",
    rn2Eer: "33.77%",
    rn2Auc: "76.49%",
    finding: "XLS-R retains +10.9% higher ROC-AUC than RawNet2 under noisy mic conditions",
  },
  {
    condition: "P4. Truncated Context Window (2.0s vs 4.04s)",
    w2vEer: "3.73%",
    w2vAuc: "99.36%",
    w2vAcc: "96.14%",
    rn2Eer: "6.45%",
    rn2Auc: "98.36%",
    finding: "2.0s active speech window avoids padding artifacts and improves XLS-R to 3.73% EER",
  },
];

const ENSEMBLE_ABLATION_ROWS = [
  {
    weights: "w = 0.00 (RawNet2 Only)",
    eer: "6.24%",
    auc: "98.41%",
    acc: "62.30%",
    role: "Single-model baseline (uncalibrated 0.5 threshold)",
  },
  {
    weights: "w = 0.25 W2V + 0.75 RawNet2",
    eer: "2.70%",
    auc: "99.63%",
    acc: "64.07%",
    role: "Lowest overall EER (2.70%) & highest ROC-AUC (99.63%)",
  },
  {
    weights: "w = 0.50 W2V + 0.50 RawNet2",
    eer: "3.04%",
    auc: "99.59%",
    acc: "76.87%",
    role: "Equal-weight fusion; stabilized with AASIST (0.50 / 0.35 / 0.15) for cross-codec consensus",
  },
  {
    weights: "w = 0.75 W2V + 0.25 RawNet2",
    eer: "3.34%",
    auc: "99.46%",
    acc: "93.07%",
    role: "High in-domain accuracy (93.07%); higher false-positive sensitivity on compressed codecs",
  },
  {
    weights: "w = 1.00 (Wav2Vec2-XLS-R Only)",
    eer: "4.16%",
    auc: "99.22%",
    acc: "94.30%",
    role: "Single-model SSL baseline",
  },
];

function encodeWav(float32Samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + float32Samples.length * 2);
  const view = new DataView(buffer);

  const writeString = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeString(0, "RIFF");
  view.setUint32(4, 36 + float32Samples.length * 2, true);
  writeString(8, "WAVE");
  writeString(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(36, "data");
  view.setUint32(40, float32Samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < float32Samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, float32Samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }

  return new Blob([view], { type: "audio/wav" });
}

export default function App() {
  const [activeTab, setActiveTab] = useState("forensic");
  const [audioFile, setAudioFile] = useState(null);
  const [audioUrl, setAudioUrl] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  const waveformRef = useRef(null);
  const wavesurferRef = useRef(null);
  const fileInputRef = useRef(null);

  const audioCtxRef = useRef(null);
  const streamRef = useRef(null);
  const processorRef = useRef(null);
  const pcmChunksRef = useRef([]);
  const timerRef = useRef(null);

  useEffect(() => {
    if (!waveformRef.current || !audioUrl) return;

    if (wavesurferRef.current) {
      wavesurferRef.current.destroy();
    }

    const ws = WaveSurfer.create({
      container: waveformRef.current,
      waveColor: "#38bdf8",
      progressColor: "#10b981",
      cursorColor: "#f8fafc",
      barWidth: 2,
      barGap: 2,
      barRadius: 2,
      height: 84,
      url: audioUrl,
    });

    ws.on("play", () => setIsPlaying(true));
    ws.on("pause", () => setIsPlaying(false));
    ws.on("finish", () => setIsPlaying(false));
    wavesurferRef.current = ws;

    return () => ws.destroy();
  }, [audioUrl]);

  const handleFileSelected = (file) => {
    if (!file) return;
    setError("");
    setResult(null);
    setAudioFile(file);
    setAudioUrl(URL.createObjectURL(file));
  };

  const stopRecording = () => {
    clearInterval(timerRef.current);
    setIsRecording(false);

    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }

    const sampleRate = audioCtxRef.current?.sampleRate || 16000;
    const chunks = pcmChunksRef.current;
    const totalLength = chunks.reduce((acc, chunk) => acc + chunk.length, 0);
    const merged = new Float32Array(totalLength);

    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }

    if (audioCtxRef.current) {
      audioCtxRef.current.close();
      audioCtxRef.current = null;
    }

    if (merged.length > 0) {
      const wavBlob = encodeWav(merged, sampleRate);
      const wavFile = new File([wavBlob], "mic_recording.wav", {
        type: "audio/wav",
      });
      handleFileSelected(wavFile);
    }
  };

  const toggleRecording = async () => {
    if (isRecording) {
      stopRecording();
      return;
    }

    setError("");
    setResult(null);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;

      const AudioContextClass = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioContextClass();
      audioCtxRef.current = audioCtx;

      const source = audioCtx.createMediaStreamSource(stream);
      const processor = audioCtx.createScriptProcessor(4096, 1, 1);
      processorRef.current = processor;
      pcmChunksRef.current = [];

      processor.onaudioprocess = (e) => {
        const channelData = e.inputBuffer.getChannelData(0);
        pcmChunksRef.current.push(new Float32Array(channelData));
      };

      source.connect(processor);
      processor.connect(audioCtx.destination);

      setRecordSeconds(0);
      setIsRecording(true);
      timerRef.current = setInterval(() => {
        setRecordSeconds((prev) => prev + 1);
      }, 1000);
    } catch (err) {
      setError(
        `Mic Error (${err.name}): ${err.message || "No input device found or permission denied."}`
      );
    }
  };

  const runForensicScan = async () => {
    if (!audioFile) return;
    setLoading(true);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", audioFile);
      const res = await axios.post(`${API_BASE}/api/analyze`, formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setResult(res.data);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          "Could not reach FastAPI server on port 8080. Make sure uvicorn is running."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-icon">
            <Radio size={24} />
          </div>
          <div>
            <h1
              style={{
                color: "#ffffff",
                fontSize: "1.75rem",
                fontWeight: 800,
                letterSpacing: "-0.02em",
                margin: 0,
                lineHeight: 1.2,
              }}
            >
              VoxGuard AI — Speech Forensics Console
            </h1>
            <p
              style={{
                color: "#94a3b8",
                fontSize: "0.92rem",
                marginTop: "4px",
                marginBottom: 0,
              }}
            >
              Multi-Paradigm Spoofed Speech Detection & Explainable AI (XAI)
            </p>
          </div>
        </div>

        <nav className="nav-tabs">
          <button
            className={`tab-btn ${activeTab === "forensic" ? "active" : ""}`}
            onClick={() => setActiveTab("forensic")}
          >
            <Activity size={16} /> Live Forensic Scanner
          </button>
          <button
            className={`tab-btn ${activeTab === "benchmarks" ? "active" : ""}`}
            onClick={() => setActiveTab("benchmarks")}
          >
            <BarChart3 size={16} /> Benchmarks & Ablation Study
          </button>
        </nav>
      </header>

      {activeTab === "forensic" ? (
        <div className="grid-main">
          {/* Left Panel: Audio Input & Waveform */}
          <section className="glass-card">
            <div className="card-title">
              <span>1. Audio Signal Acquisition (16 kHz Mono Pipeline)</span>
              <Cpu size={16} color="#38bdf8" />
            </div>

            <div
              className="dropzone"
              onClick={() => fileInputRef.current?.click()}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                handleFileSelected(e.dataTransfer.files[0]);
              }}
            >
              <Upload size={32} color="#38bdf8" />
              <p>
                {audioFile
                  ? `Loaded: ${audioFile.name}`
                  : "Click to upload an audio file or record using your mic below"}
              </p>
              <span>Supports .WAV, .FLAC, .MP3, .OGG or live browser mic capture</span>
              <input
                ref={fileInputRef}
                type="file"
                accept="audio/*"
                hidden
                onChange={(e) => handleFileSelected(e.target.files[0])}
              />
            </div>

            <div className="controls-row">
              <button
                type="button"
                className={`btn ${isRecording ? "btn-recording" : "btn-secondary"}`}
                onClick={toggleRecording}
              >
                {isRecording ? <Square size={16} /> : <Mic size={16} />}
                {isRecording ? `Stop Recording (${recordSeconds}s)` : "Record Voice (Mic)"}
              </button>

              <button
                type="button"
                className="btn btn-primary"
                style={{ color: "#06281e", fontWeight: 700 }}
                disabled={!audioFile || loading || isRecording}
                onClick={runForensicScan}
              >
                {loading ? "Running Inference & XAI..." : "Run Multi-Model Detection"}
              </button>
            </div>

            {audioUrl && (
              <div className="waveform-box">
                <div ref={waveformRef} />
                <div className="waveform-meta">
                  <button
                    type="button"
                    className="btn btn-secondary"
                    style={{ padding: "6px 12px", fontSize: "0.8rem" }}
                    onClick={() => wavesurferRef.current?.playPause()}
                  >
                    {isPlaying ? <Pause size={14} /> : <Play size={14} />}
                    {isPlaying ? "Pause" : "Play Waveform"}
                  </button>
                  <span>
                    {result
                      ? `Processed Window: ${result.window_sec}s @ ${result.sample_rate} Hz`
                      : "Ready for spectral & waveform analysis"}
                  </span>
                </div>
              </div>
            )}

            {/* Explainable AI (XAI) Attribution Box */}
            {result?.xai && (
              <div
                style={{
                  marginTop: "20px",
                  padding: "16px",
                  borderRadius: "12px",
                  background: "rgba(15, 23, 42, 0.85)",
                  border: "1px solid rgba(56, 189, 248, 0.25)",
                }}
              >
                <div
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: "8px",
                    fontSize: "0.88rem",
                    fontWeight: 700,
                    color: "#38bdf8",
                    marginBottom: "6px",
                  }}
                >
                  <Eye size={16} /> Explainable AI (XAI) — Time & Frequency Occlusion Saliency
                </div>
                <p style={{ fontSize: "0.8rem", color: "#cbd5e1", marginBottom: "14px" }}>
                  {result.xai.summary}
                </p>

                <div style={{ fontSize: "0.75rem", color: "#94a3b8", marginBottom: "6px" }}>
                  Temporal Saliency Across 4.04s Speech Window (0.25s slices)
                </div>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(16, 1fr)",
                    gap: "4px",
                    marginBottom: "14px",
                  }}
                >
                  {result.xai.temporal.map((seg, i) => {
                    const isFake = result.ensemble.verdict === "FAKE";
                    const alpha = Math.max(0.12, seg.importance / 100);
                    const bg = isFake
                      ? `rgba(239, 68, 68, ${alpha})`
                      : `rgba(16, 185, 129, ${alpha})`;
                    return (
                      <div
                        key={i}
                        title={`${seg.segment}: ${seg.importance}% contribution`}
                        style={{
                          height: "28px",
                          borderRadius: "4px",
                          backgroundColor: bg,
                          border: "1px solid rgba(255,255,255,0.08)",
                          display: "flex",
                          alignItems: "center",
                          justifyContent: "center",
                          fontSize: "0.62rem",
                          color: "#f8fafc",
                        }}
                      >
                        {Math.round(seg.importance)}
                      </div>
                    );
                  })}
                </div>

                <div style={{ fontSize: "0.75rem", color: "#94a3b8", marginBottom: "8px" }}>
                  Frequency Sub-Band Attribution (rFFT Occlusion)
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                  {result.xai.spectral.map((item) => (
                    <div key={item.band}>
                      <div
                        style={{
                          display: "flex",
                          justifyContent: "space-between",
                          fontSize: "0.76rem",
                          marginBottom: "3px",
                        }}
                      >
                        <span>{item.band}</span>
                        <span style={{ color: "#38bdf8", fontWeight: 600 }}>
                          {item.importance}%
                        </span>
                      </div>
                      <div
                        style={{
                          height: "6px",
                          background: "rgba(30,41,59,0.95)",
                          borderRadius: "999px",
                          overflow: "hidden",
                        }}
                      >
                        <div
                          style={{
                            width: `${item.importance}%`,
                            height: "100%",
                            background:
                              result.ensemble.verdict === "FAKE" ? "#ef4444" : "#10b981",
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {error && (
              <p style={{ color: "#f87171", marginTop: "14px", fontSize: "0.85rem" }}>
                {error}
              </p>
            )}
          </section>

          {/* Right Panel: Ensemble Consensus & Per-Model Breakdown */}
          <section className="glass-card">
            <div className="card-title">
              <span>2. Multi-Model Consensus & Architecture Breakdown</span>
            </div>

            {!result ? (
              <div
                style={{
                  padding: "56px 20px",
                  textAlign: "center",
                  color: "#94a3b8",
                  border: "1px dashed rgba(148,163,184,0.2)",
                  borderRadius: "12px",
                }}
              >
                Upload an audio file or click{" "}
                <strong style={{ color: "#e2e8f0" }}>Record Voice (Mic)</strong> to capture
                live speech, then click{" "}
                <strong style={{ color: "#e2e8f0" }}>Run Multi-Model Detection</strong>.
              </div>
            ) : (
              <>
                <div
                  className={`verdict-banner ${
                    result.ensemble.verdict === "REAL" ? "verdict-real" : "verdict-fake"
                  }`}
                >
                  <div>
                    <div className="verdict-label">
                      Multi-Paradigm Ensemble Consensus (0.50 Wav2Vec2 + 0.35 RawNet2 + 0.15 AASIST)
                    </div>
                    <div className="verdict-title">
                      {result.ensemble.verdict === "REAL"
                        ? "GENUINE HUMAN SPEECH (REAL)"
                        : "SPOOFED / AI-GENERATED SPEECH (FAKE)"}
                    </div>
                    <div style={{ fontSize: "0.84rem", marginTop: "4px", opacity: 0.9 }}>
                      Ensemble P(Real): {result.ensemble.prob_real}% • P(Fake):{" "}
                      {result.ensemble.prob_fake}%
                    </div>
                  </div>
                  {result.ensemble.verdict === "REAL" ? (
                    <ShieldCheck size={44} color="#10b981" />
                  ) : (
                    <ShieldAlert size={44} color="#ef4444" />
                  )}
                </div>

                <div className="model-grid">
                  {result.models.map((m) => {
                    const isReal = m.verdict === "REAL";
                    const confidence = isReal ? m.prob_real : m.prob_fake;
                    return (
                      <div className="model-card" key={m.name}>
                        <div className="model-header">
                          <span className="model-name">{m.name}</span>
                          <span
                            className={`badge ${isReal ? "badge-real" : "badge-fake"}`}
                          >
                            {m.verdict} ({confidence}%)
                          </span>
                        </div>
                        <div style={{ fontSize: "0.76rem", color: "#94a3b8" }}>
                          {m.paradigm}
                        </div>
                        <div className="progress-track">
                          <div
                            className={
                              isReal ? "progress-fill-real" : "progress-fill-fake"
                            }
                            style={{ width: `${confidence}%` }}
                          />
                        </div>
                        <div className="model-sub">
                          <span>P(Real): {m.prob_real}%</span>
                          <span>Latency: {m.latency_ms} ms</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </>
            )}
          </section>
        </div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: "24px" }}>
          {/* Table 1: 4-Model Benchmark */}
          <section className="glass-card">
            <div className="card-title">
              <span>1. Model Architecture Benchmark on FoR (for-norm) Test Split</span>
              <span style={{ fontSize: "0.8rem", color: "#38bdf8" }}>
                4,634 Test Utterances • 16 kHz Mono
              </span>
            </div>
            <div style={{ overflowX: "auto" }}>
              <table className="bench-table">
                <thead>
                  <tr>
                    <th>Model Architecture</th>
                    <th>Modeling Paradigm</th>
                    <th>Test EER ↓</th>
                    <th>ROC-AUC ↑</th>
                    <th>Accuracy ↑</th>
                    <th>Parameters</th>
                    <th>Architectural Observation</th>
                  </tr>
                </thead>
                <tbody>
                  {BENCHMARK_ROWS.map((row) => (
                    <tr key={row.model}>
                      <td style={{ fontWeight: 700 }}>{row.model}</td>
                      <td style={{ color: "#94a3b8" }}>{row.paradigm}</td>
                      <td style={{ color: "#38bdf8", fontWeight: 700 }}>{row.eer}</td>
                      <td style={{ color: "#34d399", fontWeight: 700 }}>{row.auc}</td>
                      <td style={{ fontWeight: 700 }}>{row.acc}</td>
                      <td style={{ color: "#94a3b8" }}>{row.params}</td>
                      <td style={{ color: "#cbd5e1", fontSize: "0.83rem" }}>{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Table 2: Signal & Preprocessing Perturbation Ablation */}
          <section className="glass-card">
            <div className="card-title">
              <span>2. Ablation Study I — Signal Normalization, Noise & Context Duration</span>
              <span style={{ fontSize: "0.8rem", color: "#38bdf8" }}>
                Controlled Test-Time Perturbations
              </span>
            </div>
            <div style={{ overflowX: "auto" }}>
              <table className="bench-table">
                <thead>
                  <tr>
                    <th>Ablation Condition</th>
                    <th>XLS-R EER ↓</th>
                    <th>XLS-R AUC ↑</th>
                    <th>XLS-R Acc ↑</th>
                    <th>RawNet2 EER ↓</th>
                    <th>RawNet2 AUC ↑</th>
                    <th>Key Engineering Finding</th>
                  </tr>
                </thead>
                <tbody>
                  {PREPROCESSING_ABLATION_ROWS.map((row) => (
                    <tr key={row.condition}>
                      <td style={{ fontWeight: 700 }}>{row.condition}</td>
                      <td style={{ color: "#38bdf8", fontWeight: 700 }}>{row.w2vEer}</td>
                      <td style={{ color: "#34d399", fontWeight: 700 }}>{row.w2vAuc}</td>
                      <td style={{ fontWeight: 700 }}>{row.w2vAcc}</td>
                      <td style={{ color: "#f87171", fontWeight: 700 }}>{row.rn2Eer}</td>
                      <td style={{ color: "#cbd5e1" }}>{row.rn2Auc}</td>
                      <td style={{ color: "#cbd5e1", fontSize: "0.83rem" }}>{row.finding}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Table 3: Ensemble Fusion Weight Ablation */}
          <section className="glass-card">
            <div className="card-title">
              <span>3. Ablation Study II — Multi-Paradigm Ensemble Fusion Weight Sweep</span>
              <span style={{ fontSize: "0.8rem", color: "#38bdf8" }}>
                P_ens = w · P(Wav2Vec2-XLS-R) + (1 - w) · P(RawNet2)
              </span>
            </div>
            <div style={{ overflowX: "auto" }}>
              <table className="bench-table">
                <thead>
                  <tr>
                    <th>Fusion Weight Configuration</th>
                    <th>Test EER ↓</th>
                    <th>ROC-AUC ↑</th>
                    <th>Accuracy (@ 0.50) ↑</th>
                    <th>Design Takeaway</th>
                  </tr>
                </thead>
                <tbody>
                  {ENSEMBLE_ABLATION_ROWS.map((row) => (
                    <tr key={row.weights}>
                      <td style={{ fontWeight: 700 }}>{row.weights}</td>
                      <td style={{ color: "#38bdf8", fontWeight: 700 }}>{row.eer}</td>
                      <td style={{ color: "#34d399", fontWeight: 700 }}>{row.auc}</td>
                      <td style={{ fontWeight: 700 }}>{row.acc}</td>
                      <td style={{ color: "#cbd5e1", fontSize: "0.83rem" }}>{row.role}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}