# KiranaONNX Use Cases & Advantages

**KiranaONNX** brings private, hardware-accelerated neural inference directly to **KiranaLang** VM scripts and standalone Native AOT executables—eliminating Python virtual environments, multi-gigabyte PyTorch runtimes, and per-token cloud inference bills.

---

## Key Advantages for KiranaLang Developers

| Advantage | Why It Matters in Production |
| :--- | :--- |
| **~26 KB Native Bridge** | Dynamically loads official ONNX Runtime (`v17`/`v14`) instead of bloating your installer with static C++ runtimes. |
| **100% Local Privacy & Zero Cloud Costs** | Photos, medical/legal documents, and customer records stay strictly on-device with predictable zero marginal cost. |
| **Vendor-Agnostic Windows GPU Acceleration** | Automatic **DirectML** support accelerates NVIDIA, AMD Radeon, and Intel Arc/Iris GPUs on Windows without requiring a 2 GB CUDA toolkit—plus clean CPU fallback everywhere. |
| **Zero GIL Contention in Native AOT** | Run `OnnxSession` inference inside background `kirana.tasks` OS threads while `KiranaUI` stays locked at 60 fps. |
| **Seamless KiranaLang Ecosystem Synergy** | Connects natively via `kirana.buffers` to **KiranaIMG** (vision tensors & 33³ LUTs), **KiranaVec** (Top-K vector search), and **KiranaDB** (SQLite WAL persistence). |
| **Air-Gapped & On-Demand Model Packaging** | `ModelHub` manages 5 lightweight `core` models (`74 MB`) and 3 optional `pro` models (`43 MB`) with constant-memory streaming downloads or pre-bundled offline folders. |

---

## Ideal Use Cases

### 1. Offline Semantic Photo & Document Search
Run `mobileclip_s2_image` and `mobileclip_s2_text` (or custom quantized DINOv2 / BGE models) locally on GPU/CPU, index unit embeddings in **[KiranaVec](https://rvanveshana.github.io/kiranavec/)**, and persist metadata in **[KiranaDB](https://rvanveshana.github.io/kiranadb/)** for instant natural-language search without internet connectivity. See [End-to-End AI Pipelines](end-to-end-ai-pipelines.md).

### 2. High-Throughput Face Detection, Blink Scoring & People Albums
Combine `scrfd_2_5g` (50+ face group detection), `face_landmarker` (eye-blink/smile prominence), and `mobilefacenet_arc` (identity embeddings) with **[KiranaIMG](https://rvanveshana.github.io/kiranaimg/)** Eye-ROI sharpness scoring to rank wedding and event shoots automatically.

### 3. Neural Color Grading, High-ISO Denoising & Portrait Polish
Execute `adaint_3dlut` (`3 MB`) to predict image-adaptive `33×33×33` 3D-LUTs straight into `KiranaIMG.apply_lut3d()`, or trigger optional Pro Pack `nafnet_sidd32` denoising and `bisenet_face_parse` skin/eye/hair segmentation inside native creative desktop tools. See [ModelHub & Offline Caching](model-hub-and-offline-caching.md) and [Runtime & Execution Providers](runtime-and-execution-providers.md).
