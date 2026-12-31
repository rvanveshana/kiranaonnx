# KiranaONNX Use Cases & Engineering Advantages

**KiranaONNX** brings private, hardware-accelerated ONNX neural inference directly to **KiranaLang** scripts, services, and standalone Native AOT executables—eliminating Python virtual environments, multi-gigabyte PyTorch runtimes, and recurring cloud API bills.

---

## Engineering Advantages in Production

| Advantage | Why It Matters |
| :--- | :--- |
| **Compact Native Zig Bridge** | Dynamically loads official ONNX Runtime (`v17`/`v14`) instead of bloating your installer with static C++ inference SDKs. |
| **100% On-Device Privacy & Zero API Bills** | Personal photos, medical/legal records, and enterprise documents stay strictly local with zero per-token or per-image cloud fees. |
| **Cross-Platform Hardware Acceleration** | Probes **DirectML** (NVIDIA, AMD, Intel GPUs on Windows without CUDA), **CUDA** (NVIDIA on Linux/Windows), and **CoreML** (Apple Silicon on macOS) with verified **CPU fallback**. |
| **Production Memory & Concurrency Safety** | Enforces output dtype bounds via `GetTensorElementType`, overflow-checked shape validation, in-place input buffer reuse, OS mutexes, NULL-safe C-ABI, and atomic runtime refcounting. |
| **Poison-Proof `ModelHub` Caching** | Streams downloads into `.part` staging files, verifies non-empty size and native constant-memory **SHA-256** checksums, and promotes atomically—or cleans up automatically on failure. |
| **Native KiranaLang Ecosystem Integration** | Shares contiguous `kirana.buffers` memory directly with **[KiranaIMG](https://rvanveshana.github.io/kiranaimg/)**, **[KiranaVec](https://rvanveshana.github.io/kiranavec/)**, and **[KiranaDB](https://rvanveshana.github.io/kiranadb/)**. |

---

## Real-World Use Cases

### 1. Offline Semantic Photo & Document Search
Pair `mobileclip_s2_image` and `mobileclip_s2_text` (or custom quantized DINOv2 / BGE / E5 models) with **[KiranaVec](https://rvanveshana.github.io/kiranavec/)** for millisecond Top-K cosine retrieval and **[KiranaDB](https://rvanveshana.github.io/kiranadb/)** for SQLite WAL metadata storage—delivering instant natural-language search completely offline. See [End-to-End AI Pipelines](end-to-end-ai-pipelines.md).

### 2. High-Throughput Face Detection, Blink Scoring & People Albums
Run `scrfd_2_5g` in a single forward pass with `run_multi_f32()` to detect 50+ faces in wide group shots, evaluate blink/smile/gaze landmarks with `face_landmarker`, and cluster identities using `mobilefacenet_arc` alongside **[KiranaIMG](https://rvanveshana.github.io/kiranaimg/)** sharpness metrics.

### 3. Neural Color Grading, High-ISO Denoising & Portrait Polish
Use `adaint_3dlut` (`3 MB`) to predict image-adaptive `33×33×33` 3D-LUTs straight into `KiranaIMG.apply_lut3d()`, and ship optional Pro Pack models (`nafnet_sidd32` denoising and `bisenet_face_parse` portrait segmentation) via SHA-256-verified `ModelHub` downloads. See [ModelHub & Offline Caching](model-hub-and-offline-caching.md) and [Runtime & Execution Providers](runtime-and-execution-providers.md).

### 4. Polyglot C / C++ / Zig / Rust Embedding
Include [`include/kiranaonnx.h`](../include/kiranaonnx.h) and link against `kiranaonnx` (shared or static) to embed dynamic ONNX Runtime loading, DirectML/CUDA/CoreML probing, multi-output inference, and constant-memory file SHA-256 hashing into any C-ABI host.
