# KiranaONNX — Zero-Copy Local GPU/CPU ONNX Runtime Bridge & ModelHub

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-14b8a6.svg)](https://rvanveshana.github.io/kiranaonnx/) [![Sponsor: RV Anveshana](https://img.shields.io/badge/sponsor-RV%20Anveshana-8b5cf6.svg)](https://rvanveshana.com)

**Author:** Ravikirana Byadarahalli · **Sponsor:** [RV Anveshana](https://rvanveshana.com) · **[Documentation & API Reference](https://rvanveshana.github.io/kiranaonnx/)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Providers: DirectML GPU + CPU](https://img.shields.io/badge/Providers-DirectML%20GPU%20%2B%20CPU-8b5cf6.svg)](docs/architecture.md)
[![Runtime: KiranaLang VM + AOT](https://img.shields.io/badge/KiranaLang-VM%20%2B%20Native%20AOT-10b981.svg)](https://rvanveshana.github.io/kiranalang/)

**KiranaONNX** is an ultra-lightweight (~26 KB compiled Zig bridge) local AI inference library for **KiranaLang** (with a standard C ABI for polyglot use). It dynamically loads Microsoft's official **ONNX Runtime v17 C API** at runtime, automatically enables **Windows DirectML GPU acceleration** (NVIDIA, AMD, Intel Arc/Iris) with transparent CPU fallback, passes `kirana.buffers` tensors with **zero copies**, and includes a streaming `ModelHub` for on-demand offline model downloads.

---

## Why KiranaONNX?

| Capability | KiranaONNX | PyTorch / TorchVision | Python `onnxruntime-directml` |
| :--- | :---: | :---: | :---: |
| **Native bridge binary size** | **~26 KB** (dynamic ORT load) | 1.5–3.0 GB | 150+ MB Python env |
| **GPU acceleration (NVIDIA + AMD + Intel)** | **Auto DirectML + CPU fallback** | CUDA-only on Windows | Separate wheel |
| **Zero-copy tensor buffer binding** | **Direct `kirana.buffers` ptr** | NumPy/Tensor copy | NumPy copy |
| **Built-in constant-memory streaming `ModelHub`** | **Yes (`download_file`)** | External `huggingface_hub` | Manual |
| **Standalone Native AOT `.exe` compatible** | **Yes** | No | No |

---

## Architecture Overview

```mermaid
flowchart LR
    App["KiranaLang App (VM / AOT .exe)"] --> Hub["ModelHub (Streaming Cache & Catalog)"]
    App --> RT["OnnxRuntime & OnnxSession"]
    RT --> Bridge["Zig Dynamic ORT v17 Bridge (kiranaonnx.dll)"]
    Bridge --> ORT["Official onnxruntime.dll / libonnxruntime.so"]
    ORT --> GPU["DirectML GPU (NVIDIA / AMD / Intel)"]
    ORT --> CPU["Multi-Thread CPU Fallback"]
```

---

## Quick Start

```kirana
from kiranaonnx import create_runtime, create_model_hub
from kirana.buffers import alloc

rt = create_runtime()
print("Active Execution Provider:", rt.provider())  # "DirectML" or "CPU"

hub = create_model_hub("models")
for m in hub.list_status():
    print(m["id"], m["tier"], m["installed"])

# Run inference directly on a zero-copy kirana.buffers f32 tensor
# sess = rt.load_session("models/dinov2_small_q.onnx")
# out_buf = alloc("f32", 384)
# sess.run_f32("pixel_values", in_tensor, [1, 3, 224, 224], "last_hidden_state", out_buf)
rt.close()
```

---

## Documentation

| Guide | Description |
| :--- | :--- |
| [Runtime & Execution Providers](docs/runtime-and-execution-providers.md) | `create_runtime()`, dynamic ORT v17/v14 loading, DirectML GPU vs CPU fallback, and thread tuning |
| [ModelHub & Offline Caching](docs/model-hub-and-offline-caching.md) | Complete 8-model Core/Pro catalog, constant-memory streaming downloads, SHA-256 verification, and air-gapped bundles |
| [End-to-End AI Pipelines](docs/end-to-end-ai-pipelines.md) | Complete `OnnxSession` API plus runnable `KiranaIMG` → `KiranaONNX` → `KiranaVec` → `KiranaDB` pipelines |
| [Architecture & DirectML Loader](docs/architecture.md) | Dynamic `OrtGetApiBase()` v17 dispatch, DirectML GPU detection, and zero-copy tensor binding |
| [Complete API Reference](https://rvanveshana.github.io/kiranaonnx/latest/api/kiranaonnx/) | `OnnxRuntime`, `OnnxSession`, `ModelHub` catalog & C-ABI signatures |
| [Use Cases & Advantages](docs/use-cases-and-advantages.md) | Offline desktop AI apps, vision/CLIP search, local face/landmark pipelines, and tiny installers |

---

## Build & Test

```powershell
zig build -Doptimize=ReleaseFast
zig build test

$env:KIRANA_LIB_DIRS = "lib"
kirana run tests/kiranaonnx_test.krn
```

---

## Part of the KiranaLang Official Ecosystem

- [KiranaLang](https://github.com/rvanveshana/kiranalang) · [KiranaUI](https://github.com/rvanveshana/kiranaui) · [KiranaDB](https://github.com/rvanveshana/kiranadb) · [KiranaIMG](https://github.com/rvanveshana/kiranaimg) · [KiranaVec](https://github.com/rvanveshana/kiranavec) · [kproc](https://github.com/rvanveshana/kproc)

---

## Documentation, Author & Sponsor

- **Documentation & API Reference**: [https://rvanveshana.github.io/kiranaonnx/](https://rvanveshana.github.io/kiranaonnx/)
- **Author**: Ravikirana Byadarahalli
- **Sponsored by**: **[RV Anveshana](https://rvanveshana.com)** ([https://rvanveshana.com](https://rvanveshana.com))
- **License**: MIT
---

## Sponsors & Support

**KiranaONNX** is free, open-source software maintained independently by **Ravikirana Byadarahalli**. Sponsors receive visible logo, name, and link credit across our documentation sites, repository READMEs, and releases.

| Tier | Sponsors | How to Sponsor |
| :--- | :--- | :--- |
| **Founding & Platinum** | **[RV Anveshana](https://rvanveshana.com)** — *Open-Source Systems & AI Research* | [Contact RV Anveshana](https://rvanveshana.com/contact/) *(corporate sponsorship, invoices & priority support)* |
| **Gold & Community Backers** | *Your name or company logo here!* | [Support via Razorpay (UPI / Card)](https://razorpay.me/@ravikiranabyadarahalli) |

## Contributing

Contributions of every kind — bug fixes, new features, tests, benchmarks, documentation improvements, and examples — are warmly welcomed! See **[CONTRIBUTING.md](CONTRIBUTING.md)** to get started, or support the project for free by starring the repository and sharing your feedback.