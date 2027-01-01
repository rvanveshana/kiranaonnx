# KiranaONNX — Zero-Copy Local GPU & CPU ONNX Runtime Bridge and ModelHub for KiranaLang

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-14b8a6.svg)](https://rvanveshana.github.io/kiranaonnx/) [![Sponsor: RV Anveshana](https://img.shields.io/badge/sponsor-RV%20Anveshana-8b5cf6.svg)](https://rvanveshana.com)

**Author:** Ravikirana Byadarahalli · **Sponsor:** [RV Anveshana](https://rvanveshana.com) · **[Documentation & API Reference](https://rvanveshana.github.io/kiranaonnx/)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Providers: DirectML · CUDA · CoreML · CPU](https://img.shields.io/badge/Providers-DirectML%20%7C%20CUDA%20%7C%20CoreML%20%7C%20CPU-8b5cf6.svg)](docs/runtime-and-execution-providers.md)
[![Runtime: KiranaLang VM + Native AOT](https://img.shields.io/badge/KiranaLang-VM%20%2B%20Native%20AOT-10b981.svg)](https://rvanveshana.github.io/kiranalang/)

**KiranaONNX** is a compact, production-hardened local AI inference bridge for **[KiranaLang](https://rvanveshana.github.io/kiranalang/)** and C-ABI hosts. Compiled from Zig into a tiny shared/static library with zero heavyweight runtime dependencies, it dynamically loads Microsoft's official **ONNX Runtime C API (`v17` with `v14` fallback)** at runtime, negotiates hardware acceleration (**DirectML** on Windows, **CUDA** on NVIDIA GPUs, **CoreML** on Apple Silicon) with automatic **CPU fallback**, and pairs with **`ModelHub`** for constant-memory, atomically staged, **SHA-256-verified** local `.onnx` model caching.

---

## Why Use KiranaONNX for Local AI Inference?

Shipping local machine learning models inside desktop apps, CLIs, or edge tools usually forces a painful trade-off: bundle a multi-gigabyte Python + PyTorch environment or maintain brittle C++ wrapper code. KiranaONNX eliminates both.

| Capability | KiranaONNX | PyTorch / TorchVision | Python `onnxruntime` |
| :--- | :---: | :---: | :---: |
| **Native bridge footprint** | **Tiny Zig shared/static lib** (dynamic ORT load) | 1.5–3.0 GB | 150+ MB Python runtime |
| **Hardware acceleration** | **Auto DirectML / CUDA / CoreML + CPU fallback** | CUDA-centric | Separate platform wheels |
| **Contiguous tensor memory** | **Direct `kirana.buffers` (`f32` / `i64`)** | Python/NumPy copies | NumPy array copies |
| **Multi-output forward pass** | **Single pass (`run_multi_f32`)** | Yes | Yes |
| **Built-in verified `ModelHub`** | **Streaming `.part` staging + native SHA-256** | External `huggingface_hub` | Manual |
| **Standalone Native AOT `.exe` / binary** | **Yes (VM + AOT compatible)** | No | No |
| **Thread & lifetime safety** | **OS mutexes + atomic runtime refcounting** | GIL-bound | GIL-bound |

---

## Architecture at a Glance

```mermaid
flowchart LR
    App["KiranaLang App (VM / AOT)"] --> Hub["ModelHub (lib/kiranaonnx/hub.krn)<br/>Streaming .part + Native SHA-256"]
    App --> RT["OnnxRuntime & OnnxSession<br/>(lib/kiranaonnx.krn)"]
    RT --> Bridge["Zig Dynamic ORT Bridge<br/>(src/runtime.zig + src/c_api.zig)"]
    Bridge --> ORT["Official onnxruntime (.dll / .so / .dylib)<br/>OrtGetApiBase() v17 -> v14"]
    ORT --> Accel["DirectML (Win) / CUDA / CoreML (macOS)"]
    ORT --> CPU["Multi-Threaded CPU Fallback"]
```

### Hardened Runtime Guarantees
- **Safe dynamic loading**: Discovers `onnxruntime` via explicit path, `ONNXRUNTIME_LIB`, executable directory, and OS library paths; degrades cleanly (`rt.available() == false`, `rt.provider() == "unavailable"`) when absent.
- **Exact output dtype & bounds validation**: Queries `GetTensorElementType` on every output tensor (`f32`, `f16`, `bf16`, `i8`/`u8`/`bool`, `i16`/`u16`, `i32`/`u32`, `i64`/`u64`/`f64`) so non-`f32` models never over-read ORT memory, and rejects truncated output buffers instead of silently dropping values.
- **Validated shapes & zero per-frame heap churn**: Rejects negative dimensions, non-integers, ranks > 8, and undersized input buffers; reuses input staging buffers in place when frame sizes match.
- **Atomic lifetime safety**: Reference-counts active sessions on `OnnxRuntime` so closing a runtime before a session never causes use-after-free, while Kirana handle guards reject calls on closed objects immediately.
- **Poison-proof ModelHub cache**: Streams downloads to `<dest>.part`, checks non-empty size and SHA-256 digest via KiranaONNX's native 64 KiB streaming hasher, and atomically renames to `<dest>`—deleting `.part` on any error.

---

## Quick Start

### 1. Inspect Runtime, Execution Provider & ModelHub

```kirana
from kiranaonnx import create_runtime, create_model_hub, sha256_file

rt = create_runtime("", 4)
try:
    print("KiranaONNX version:", rt.version())
    print("ORT available:     ", rt.available())
    print("Active provider:   ", rt.provider())   # "DirectML", "CUDA", "CoreML", "CPU", or "unavailable"
    if not rt.available():
        print("Diagnostic:", rt.last_error())
finally:
    rt.close()

hub = create_model_hub("models")
for m in hub.list_status():
    print(m["id"], "|", m["tier"], "|", str(m["size_mb"]) + " MB | installed:", m["installed"])
```

### 2. Run Validated Local Inference (`bind_f32` -> `run_f32`)

```kirana
from kirana.buffers import alloc
from kiranaonnx import create_runtime, create_model_hub

hub = create_model_hub("models")
model_path = hub.ensure_downloaded(
    "mobileclip_s2_image",
    "https://models.example.com/mobileclip_s2_image.onnx",
    expected_sha256 = ""  # Pass pinned 64-char SHA-256 hex digest in production
)

rt = create_runtime("", 4)
try:
    sess = rt.load_session(model_path)
    try:
        # Bind a contiguous [1, 3, 224, 224] f32 tensor (e.g., from KiranaIMG.to_tensor_f32(224))
        in_tensor = alloc("f32", 1 * 3 * 224 * 224)
        sess.bind_f32("image", [1, 3, 224, 224], in_tensor)

        # Execute forward pass and receive a validated f32 output buffer
        embedding = sess.run_f32("image_embeddings", 512)
        print("Embedding elements:", sess.last_output_len(), "| ONNX dtype:", sess.last_output_dtype())
    finally:
        sess.close()
finally:
    rt.close()
```

### 3. Single-Pass Multi-Output Inference (`run_multi_f32`)

For multi-head models such as face detectors (`scrfd_2_5g`) that emit scores, bounding boxes, and keypoints together, run a single ONNX Runtime pass instead of repeating inference:

```kirana
sess.bind_f32("input.1", [1, 3, 640, 640], frame_tensor)
outputs = sess.run_multi_f32(["score_8", "bbox_8", "kps_8"])
scores = outputs[0]
bboxes = outputs[1]
keypoints = outputs[2]
```

---

## Documentation Guides

| Guide | What You Will Learn |
| :--- | :--- |
| [Runtime & Execution Providers](docs/runtime-and-execution-providers.md) | Library discovery (`ONNXRUNTIME_LIB`, `KIRANAONNX_LIB`, `kirana.ffi.open`), DirectML/CUDA/CoreML probing, thread tuning, and graceful fallback |
| [ModelHub & Offline Caching](docs/model-hub-and-offline-caching.md) | Complete 8-model Core/Pro catalog, atomic `.part` staging, built-in native `sha256_file()`, and air-gapped desktop app packaging |
| [End-to-End AI Pipelines](docs/end-to-end-ai-pipelines.md) | Full `OnnxSession` API (`bind_f32`, `bind_i64`, `run_f32`, `run_multi_f32`) plus runnable `KiranaIMG` -> `KiranaONNX` -> `KiranaVec` -> `KiranaDB` pipelines |
| [Architecture & Safety Design](docs/architecture.md) | Dynamic `OrtGetApiBase()` v17/v14 dispatch, DirectML session configuration, dtype bounds, atomic refcounting, and C-ABI (`include/kiranaonnx.h`) |
| [Complete API Reference](https://rvanveshana.github.io/kiranaonnx/latest/api/kiranaonnx/) | Generated KDoc reference for `OnnxRuntime`, `OnnxSession`, `ModelHub`, and helpers |
| [Use Cases & Advantages](docs/use-cases-and-advantages.md) | Offline desktop search, wedding/event face ranking, neural 3D-LUT grading, and edge deployments |

---

## Build, Test & Verify

### Prerequisites
- **Zig `0.17.x`** (builds `kiranaonnx.dll` / `libkiranaonnx.so` / `libkiranaonnx.dylib`, static archive, and `include/kiranaonnx.h`)
- **KiranaLang CLI (`kirana`)** for running `.krn` integration tests

### Windows (PowerShell)

```powershell
zig build -Doptimize=ReleaseSafe
zig build test

# Run KiranaLang integration tests (auto-discovers zig-out/bin/kiranaonnx.dll)
kirana test

# Verify source & binding line-count budgets
./tools/check_src_sizes.ps1
```

### Linux & macOS

```bash
zig build -Doptimize=ReleaseSafe -Dcpu=baseline
zig build test
kirana test
```

---

## Part of the KiranaLang Official Ecosystem

- [KiranaLang](https://github.com/rvanveshana/kiranalang) · [KiranaUI](https://github.com/rvanveshana/kiranaui) · [KiranaDB](https://github.com/rvanveshana/kiranadb) · [KiranaIMG](https://github.com/rvanveshana/kiranaimg) · [KiranaVec](https://github.com/rvanveshana/kiranavec) · [kproc](https://github.com/rvanveshana/kproc)

---

## Documentation, Author & Sponsor

- **Documentation & API Reference**: [https://rvanveshana.github.io/kiranaonnx/](https://rvanveshana.github.io/kiranaonnx/)
- **Author**: Ravikirana Byadarahalli
- **Sponsored by**: **[RV Anveshana](https://rvanveshana.com)** ([https://rvanveshana.com](https://rvanveshana.com))
- **License**: [MIT](LICENSE)

---

## Sponsors & Support

**KiranaONNX** is free, open-source software maintained independently by **Ravikirana Byadarahalli**. Sponsors receive visible logo, name, and link credit across our documentation sites, repository READMEs, and releases.

| Tier | Sponsors | How to Sponsor |
| :--- | :--- | :--- |
| **Founding & Platinum** | **[RV Anveshana](https://rvanveshana.com)** — *Open-Source Systems & AI Research* | [Contact RV Anveshana](https://rvanveshana.com/contact/) *(corporate sponsorship, invoices & priority support)* |
| **Gold & Community Backers** | *Your name or company logo here!* | [Support via Razorpay (UPI / Card)](https://razorpay.me/@ravikiranabyadarahalli) |

## Contributing

Contributions of every kind — bug fixes, new features, tests, benchmarks, documentation improvements, and examples — are warmly welcomed! See **[CONTRIBUTING.md](CONTRIBUTING.md)** to get started, or support the project for free by starring the repository and sharing your feedback.
