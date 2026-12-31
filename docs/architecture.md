# KiranaONNX Architecture & Dynamic ORT Loader

**KiranaONNX** brings local GPU and CPU neural inference to **KiranaLang** (and C-ABI polyglot hosts) in a **~26 KB** native bridge. Rather than statically coupling your application to a multi-hundred-megabyte C++ SDK, KiranaONNX dynamically binds to Microsoft's official **ONNX Runtime C API (v17 / v14)** at startup.

```mermaid
flowchart LR
    App["KiranaLang App (VM / AOT .exe)"] --> Hub["ModelHub (lib/kiranaonnx/hub.krn)<br/>8-Model Catalog + Streaming Cache"]
    App --> RT["OnnxRuntime & OnnxSession<br/>(lib/kiranaonnx.krn)"]
    RT --> Bridge["Dynamic ORT Bridge (~26 KB)<br/>(src/runtime.zig)"]
    Bridge --> ORT["Official onnxruntime.dll / .so / .dylib<br/>OrtGetApiBase() v17 -> v14"]
    ORT --> DML["DirectML GPU<br/>(NVIDIA / AMD / Intel on Windows)"]
    ORT --> CPU["Multi-Thread CPU<br/>(intra_threads + ORT_ENABLE_ALL)"]
```

---

## 1. Dynamic `OrtGetApiBase()` Resolution (`src/runtime.zig`)

1. At startup (`create_runtime(ort_lib_path, intra_threads, bridge_lib_path)`), `kiranaonnx` searches any explicit `ort_lib_path` first, followed by platform-standard locations (`onnxruntime.dll`, `bin/onnxruntime.dll`, `models/onnxruntime.dll` on Windows; `libonnxruntime.dylib` / `/usr/local/lib/libonnxruntime.dylib` on macOS; `libonnxruntime.so` / `/usr/lib/libonnxruntime.so` on Linux).
2. Resolves `OrtGetApiBase()` and requests the **ORT v17 `OrtApi`** function table (compatible with ONNX Runtime `1.17`–`1.22+`), automatically falling back to **ORT v14** when running against older installations.
3. If ONNX Runtime is absent on a user's machine, `create_runtime()` degrades gracefully (`rt.available() == false`, `rt.provider() == "unavailable"`, diagnostic stored in `rt.last_error()`) without crashing the host application.

See [Runtime & Execution Providers](runtime-and-execution-providers.md) for search order, `intra_threads` tuning, and fallback patterns.

---

## 2. Automatic Windows DirectML GPU Negotiation

- Probes `OrtSessionOptionsAppendExecutionProvider_DML` on the dynamically loaded ORT library.
- Every session enables **`GraphOptimizationLevel = 99` (`ORT_ENABLE_ALL`)** and configures `SetIntraOpNumThreads(intra_threads)`.
- When DirectML is present, `load_session()` automatically appends DirectML device `0` (unlocking GPU acceleration across NVIDIA, AMD Radeon, and Intel Arc/Iris hardware without a CUDA toolkit). If device initialization fails on a headless CI runner or unsupported driver, it seamlessly falls back to `"CPU"`.

---

## 3. Contiguous `kirana.buffers` Tensor Pipeline

Traditional Python AI stacks bounce arrays across PIL → NumPy → PyTorch → ONNX Runtime, multiplying peak RAM and GC pressure.

With **`KiranaIMG` + `KiranaONNX` + `KiranaVec`**:
1. `KiranaIMG.to_tensor_f32(224)` writes aspect-preserving, CLIP-normalized `NCHW f32` floats straight into an unboxed `kirana.buffers` buffer.
2. `OnnxSession.bind_f32()` / `bind_i64()` binds contiguous `FLOAT` (`dtype = 1`) or `INT64` (`dtype = 7`) tensor buffers alongside their shape (`set_shape()`) and wraps them directly via `CreateTensorWithDataAsOrtValue`.
3. `OnnxSession.run_f32(output_name, max_floats)` copies the resulting output tensor straight into a caller-owned `kirana.buffers` `f32` buffer (reporting exact output length via `last_output_len()`), ready for `KiranaVec` cosine search or `KiranaIMG.apply_lut3d()`.

See [End-to-End AI Pipelines](end-to-end-ai-pipelines.md) for complete runnable KiranaLang examples.

---

## 4. Constant-Memory Streaming `ModelHub` (`lib/kiranaonnx/hub.krn`)

- Ships a built-in 8-model catalog (`default_catalog()`) partitioned into **Core** (`74 MB`, 5 models: `mobileclip_s2_image`, `mobileclip_s2_text`, `scrfd_2_5g`, `face_landmarker`, `adaint_3dlut`) and **Pro** (`43 MB`, 3 models: `nafnet_sidd32`, `bisenet_face_parse`, `mobilefacenet_arc`).
- Downloads missing `.onnx` files via KiranaLang's `kirana.http.download_file()` streaming primitive—maintaining constant memory even for 200+ MB model files—and supports 100% air-gapped offline desktop bundles.

See [ModelHub & Offline Caching](model-hub-and-offline-caching.md) for the complete catalog reference, SHA-256 verification helper, and offline bundling layout.
