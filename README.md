# KiranaONNX — Local GPU & CPU ONNX Runtime Bridge and ModelHub for KiranaLang

[![Docs](https://img.shields.io/badge/docs-GitHub%20Pages-14b8a6.svg)](https://rvanveshana.github.io/kiranaonnx/) [![Sponsor: RV Anveshana](https://img.shields.io/badge/sponsor-RV%20Anveshana-8b5cf6.svg)](https://rvanveshana.com)

**Author:** Ravikirana Byadarahalli · **Sponsor:** [RV Anveshana](https://rvanveshana.com) · **[Documentation & API Reference](https://rvanveshana.github.io/kiranaonnx/)**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Providers: DirectML · CUDA · CoreML · CPU](https://img.shields.io/badge/Providers-DirectML%20%7C%20CUDA%20%7C%20CoreML%20%7C%20CPU-8b5cf6.svg)](docs/reference/providers-and-env-vars.md)
[![Runtime: KiranaLang VM + Native AOT](https://img.shields.io/badge/KiranaLang-VM%20%2B%20Native%20AOT-10b981.svg)](https://rvanveshana.github.io/kiranalang/)

**KiranaONNX** is a compact local ONNX inference bridge and verified model cache for **[KiranaLang](https://rvanveshana.github.io/kiranalang/)** and C-ABI hosts. Compiled from Zig into a small shared/static library, it dynamically loads Microsoft's official **ONNX Runtime C API (`v17`, with `v14` fallback)** at runtime, probes hardware execution providers (**DirectML**, **CUDA**, **CoreML**) with automatic **CPU fallback**, and pairs with **`ModelHub`** for atomically staged, **SHA-256-verified** offline `.onnx` caching.

---

## First Steps

Run local inference in three steps: inspect your runtime, load an `.onnx` session, and execute a validated `f32` forward pass.

```kirana
from kirana.buffers import alloc
from kiranaonnx import create_runtime, create_model_hub

hub = create_model_hub("models")
rt = create_runtime("", 4)
try:
    print("KiranaONNX:", rt.version(), "| Available:", rt.available(), "| EP:", rt.provider())
    if not rt.available():
        raise "ONNX Runtime missing: " + rt.last_error()

    sess = rt.load_session(hub.model_path("mobileclip_s2_image"))
    try:
        tensor = alloc("f32", 1 * 3 * 224 * 224)
        sess.bind_f32("image", [1, 3, 224, 224], tensor)
        embedding = sess.run_f32("image_embeddings", 512)
        print("Output elements:", sess.last_output_len(), "| ONNX dtype:", sess.last_output_dtype())
    finally:
        sess.close()
finally:
    rt.close()
```

### Build & Test Locally

```powershell
# Windows (PowerShell)
zig build -Doptimize=ReleaseSafe
zig build test
kirana test
./tools/check_src_sizes.ps1
```

```bash
# Linux & macOS
zig build -Doptimize=ReleaseSafe -Dcpu=baseline
zig build test
kirana test
```

---

## Documentation Map

### Tutorials
Step-by-step walkthroughs that build working local inference pipelines from scratch.

- [Tutorial 1: Run Your First Local ONNX Inference](docs/tutorials/01-first-local-inference.md) — Build the bridge, inspect `OnnxRuntime`, bind an `f32` tensor, run inference, and read output scores.
- [Tutorial 2: Build an End-to-End Offline Vision Pipeline](docs/tutorials/02-end-to-end-vision-pipeline.md) — Combine `KiranaIMG`, `KiranaONNX`, `KiranaVec`, and `KiranaDB` for offline CLIP search, multi-head face detection (`run_multi_f32`), and neural 3D-LUT grading.

### How-to Guides
Practical recipes for configuring providers, offline caches, dynamic shapes, and troubleshooting.

- [Select GPU Execution Providers and Tune CPU Threads](docs/how-to/select-gpu-execution-providers.md) — Configure DirectML, CUDA, CoreML, forced CPU execution, and `intra_threads` budgets.
- [Cache and Verify ONNX Models Offline with ModelHub](docs/how-to/cache-and-verify-models-offline.md) — Pin SHA-256 digests, stage `.part` downloads, report worker progress, and ship air-gapped desktop bundles.
- [Handle Dynamic Shapes, Batching, and Multi-I/O Graphs](docs/how-to/handle-dynamic-shapes-and-batching.md) — Work with variable batch sizes, dynamic sequence lengths, persistent inputs, exact-size multi-output runs, and staging buffer reuse.
- [Troubleshoot ONNX Runtime, Drivers, and Tensor Errors](docs/how-to/troubleshoot-ort-runtime-and-drivers.md) — Diagnose missing libraries, unexpected CPU fallback, shape/dtype/truncation errors, and closed-handle guards.

### Topic Guides
Architecture notes, safety invariants, and hardware trade-offs.

- [Architecture and the Dynamic ONNX Runtime Bridge](docs/topics/architecture-and-ort-bridge.md) — Dynamic `OrtGetApiBase()` v17/v14 dispatch, overflow-checked bounds, in-place buffer reuse, OS mutexes, atomic refcounting, and native streaming SHA-256.
- [Execution Provider Trade-offs](docs/topics/execution-provider-tradeoffs.md) — Compare latency, warmup cost, VRAM, DirectML session options (`DisableMemPattern`, `ORT_SEQUENTIAL`), and portability across DirectML, CUDA, CoreML, and CPU.

### Reference
Complete specifications for every class, method, catalog entry, C-ABI export, and environment variable.

- [Session, Runtime, and C-ABI API Reference](docs/reference/session-and-runtime-api.md) — `OnnxRuntime`, `OnnxSession`, `create_runtime`, `load_native`, ONNX dtype codes, and `include/kiranaonnx.h`.
- [ModelHub API and Built-In Catalog Reference](docs/reference/model-hub-api.md) — `ModelHub`, `default_catalog` (all 8 Core/Pro entries), `sha256_file`, and error conditions.
- [Execution Providers, Library Discovery, and Environment Variables](docs/reference/providers-and-env-vars.md) — Provider matrix, `KIRANAONNX_LIB`, `ONNXRUNTIME_LIB`, platform search paths, and `OrtApi` slots.

### API Reference
Generated KEP-002 module reference published on GitHub Pages:

- **[`kiranaonnx` Module API](https://rvanveshana.github.io/kiranaonnx/latest/api/kiranaonnx/)**
- **[`kiranaonnx.hub` Module API](https://rvanveshana.github.io/kiranaonnx/latest/api/kiranaonnx-hub/)**
- **[`kiranaonnx.loader` Module API](https://rvanveshana.github.io/kiranaonnx/latest/api/kiranaonnx-loader/)**

---

## Key Runtime Guarantees

- **Safe dynamic loading**: Discovers `onnxruntime` via explicit path, `ONNXRUNTIME_LIB`, executable directory, and OS defaults; degrades cleanly (`available() == false`, `provider() == "unavailable"`) when absent.
- **Exact dtype & bounds validation**: Queries `GetTensorElementType` and `GetTensorShapeElementCount` on every output (`1`, `2`, `4`, or `8` bytes across 13 numeric/bool dtypes), rejects truncated `run_f32()` buffers, and enforces overflow-checked input byte lengths.
- **In-place input buffer reuse**: Reuses per-input staging buffers when frame sizes match and allocates replacements before freeing old buffers on resize (OOM-safe).
- **Atomic lifetime & thread safety**: Reference-counts active child sessions on `OnnxRuntime`, protects state with native OS mutexes (`SRWLOCK` / `pthread_mutex_t`), guards closed Kirana handles, and handles `NULL` pointers cleanly across `src/c_api.zig`.
- **Poison-proof `ModelHub`**: Downloads into `<dest>.part`, validates non-empty size and constant-memory native SHA-256 (`64 KiB` chunks), and renames atomically—deleting `.part` on any failure.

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
