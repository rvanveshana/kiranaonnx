# KiranaONNX Architecture, Dynamic ORT Loader & Memory Safety Design

**KiranaONNX** delivers local GPU and CPU neural network inference to **KiranaLang** applications (and any C-ABI host language) through a compact Zig bridge (`src/runtime.zig`, `src/c_api.zig`, `src/sha256.zig`). Instead of statically linking hundreds of megabytes of C++ inference code into your executable, KiranaONNX binds dynamically to Microsoft's official **ONNX Runtime C API (`v17`, with `v14` fallback)** at startup.

```mermaid
flowchart LR
    App["KiranaLang App (VM / AOT)"] --> Hub["ModelHub (lib/kiranaonnx/hub.krn)<br/>8-Model Catalog + .part Staging + SHA-256"]
    App --> RT["OnnxRuntime & OnnxSession<br/>(lib/kiranaonnx.krn)"]
    RT --> Loader["Bridge Loader (lib/kiranaonnx/loader.krn)<br/>kirana.ffi.open('kiranaonnx')"]
    Loader --> CAPI["Null-Safe C-ABI (src/c_api.zig)<br/>include/kiranaonnx.h"]
    CAPI --> Core["Core Runtime (src/runtime.zig)<br/>Atomic Refcount + OS Mutexes + Bounds Checks"]
    Core --> ORT["Official onnxruntime (.dll / .so / .dylib)<br/>OrtGetApiBase() v17 -> v14"]
    ORT --> EP["DirectML (Windows) / CUDA / CoreML (macOS)"]
    ORT --> CPU["Multi-Threaded CPU (ORT_ENABLE_ALL)"]
```

---

## 1. Dynamic `OrtGetApiBase()` Dispatch (`src/runtime.zig`)

1. **Multi-stage library discovery**: `Runtime.init()` probes, in order:
   - Explicit `ort_lib_path` argument passed to `create_runtime()`
   - `ONNXRUNTIME_LIB` environment variable
   - Executable directory (`<exe_dir>/`, `<exe_dir>/bin/`, `<exe_dir>/lib/`, `<exe_dir>/models/`)
   - Platform defaults (`onnxruntime.dll`, `bin/onnxruntime.dll`, `models/onnxruntime.dll` on Windows; `libonnxruntime.dylib`, `/opt/homebrew/lib/libonnxruntime.dylib`, `/usr/local/lib/libonnxruntime.dylib` on macOS; `libonnxruntime.so`, `/usr/local/lib/libonnxruntime.so`, `/usr/lib/libonnxruntime.so`, and multiarch GNU/Linux paths).
2. **Version negotiation**: Looks up `OrtGetApiBase()`, requests **ORT API v17** (compatible across ONNX Runtime `1.17` through `1.22+`), and automatically falls back to **v14** on older runtimes.
3. **Graceful degradation**: If ONNX Runtime is absent on the host machine, `create_runtime()` never crashes—it returns an initialized runtime with `available() == false`, `provider() == "unavailable"`, and a clear diagnostic in `last_error()`.

---

## 2. Verified Execution Provider Negotiation

KiranaONNX never guesses or optimistically advertises a GPU provider merely because a factory symbol exists. Every provider is verified by actually registering it onto an `OrtSessionOptions` instance:

- **DirectML (Windows)**: Looks up `OrtSessionOptionsAppendExecutionProvider_DML`. Before appending device `0`, KiranaONNX configures `DisableMemPattern(opts)` (ORT slot `17`) and `SetSessionExecutionMode(opts, ORT_SEQUENTIAL)` (ORT slot `13`) as required by Microsoft's DirectML execution provider specification. If DirectML initialization fails (for example on headless CI runners without a D3D12 adapter), memory pattern optimization is re-enabled and KiranaONNX falls through cleanly.
- **CUDA (Windows & Linux)**: Looks up `OrtSessionOptionsAppendExecutionProvider_CUDA` and attempts device `0` registration when DirectML is not active.
- **CoreML (macOS)**: Looks up `OrtSessionOptionsAppendExecutionProvider_CoreML` (or `OrtAppendExecutionProvider_CoreML`) on Apple platforms for Apple Silicon Neural Engine / Metal GPU execution.
- **Multi-Threaded CPU**: Always available as the guaranteed fallback, configured with `SetIntraOpNumThreads(intra_threads)` and `SetSessionGraphOptimizationLevel(99)` (`ORT_ENABLE_ALL`).

See [Runtime & Execution Providers](runtime-and-execution-providers.md) for deployment layouts and thread tuning.

---

## 3. Memory Safety, Dtype Validation & Lifetime Management

Production desktop apps run long-lived inference loops across background threads. KiranaONNX enforces five core invariants in native code:

| Safety Domain | Mechanism in KiranaONNX |
| :--- | :--- |
| **Zero per-frame heap churn & OOM safety** | `Session.bindBytes()` reuses existing input staging buffers in place whenever `in.bytes.len == data.len`. When resizing is needed, it allocates the replacement buffer *before* freeing the previous buffer—preventing dangling pointers and double-frees on OOM. |
| **Input shape & overflow validation** | `parseShapeCsv()` rejects empty strings, non-integers, negative dimensions, and ranks > 8. Before calling `CreateTensorWithDataAsOrtValue`, `computeTensorByteLen()` calculates `product(shape) * dtypeByteSize(dtype)` with checked integer multiplication and verifies the bound buffer is large enough. |
| **Output dtype & heap bounds** | Every inference call queries `GetTensorElementType` (ORT slot `60`) alongside `GetTensorShapeElementCount` (slot `64`) and releases the shape descriptor via `ReleaseTensorTypeAndShapeInfo` (slot `99`). Byte size is computed from the exact element width (`1`, `2`, `4`, or `8` bytes), preventing out-of-bounds reads on `f16`/`bf16`/`i8`/`u8`/`bool`/`i64`/`f64` outputs. |
| **Atomic runtime refcounting** | `Runtime` tracks `ref_count` and `active_sessions` atomically. Even if user code calls `rt.close()` before `sess.close()`, `OrtEnv`, `OrtMemoryInfo`, and `FreeLibrary`/`dlclose` remain alive until the final child `Session` finishes tearing down. |
| **Thread & NULL C-ABI safety** | Cross-platform OS mutexes (`SRWLOCK` on Windows, `pthread_mutex_t` on POSIX) protect `Runtime` error/provider buffers and `Session` input/output state. Every exported `konnx_*` function in `src/c_api.zig` accepts nullable pointers and returns clean error codes instead of dereferencing `NULL`. |

---

## 4. Contiguous `kirana.buffers` Tensor Flow

Traditional Python stacks repeatedly box and copy tensors across Pillow, NumPy, PyTorch, and ONNX Runtime. In the KiranaLang ecosystem:

1. `KiranaIMG.to_tensor_f32(224)` writes aspect-preserving, CLIP-normalized `NCHW f32` pixels into a contiguous `kirana.buffers` allocation.
2. `OnnxSession.bind_f32()` / `bind_i64()` validates the tensor shape, binds bytes into a reusable staging buffer, and wraps it directly via `CreateTensorWithDataAsOrtValue`.
3. `OnnxSession.run_f32()` (single output) or `OnnxSession.run_multi_f32()` (single-pass multi-head models) returns exact-sized `kirana.buffers` `f32` tensors ready for `KiranaVec` cosine search or `KiranaIMG.apply_lut3d()`.

---

## 5. Native Streaming SHA-256 & Poison-Proof `ModelHub`

`src/sha256.zig` exports `konnx_sha256_file`, which hashes files of arbitrary size in **64 KiB streaming chunks** using Zig's `std.crypto.hash.sha2.Sha256` (zero external `certutil`/`sha256sum` subprocesses, full UTF-8 path support on Windows via `CreateFileW`). `ModelHub` downloads into `<dest>.part`, validates non-empty payload and SHA-256 checksum, and atomically promotes to `<dest>`—removing `.part` on any error.

See [ModelHub & Offline Caching](model-hub-and-offline-caching.md) and [End-to-End AI Pipelines](end-to-end-ai-pipelines.md) for runnable guides.
