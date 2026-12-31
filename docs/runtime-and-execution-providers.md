# Runtime Initialization & Hardware Execution Providers

**KiranaONNX** dynamically loads Microsoft's official **ONNX Runtime C API (`v17`, with `v14` fallback)** so your **KiranaLang** apps stay tiny while unlocking full hardware acceleration across **Windows DirectML**, **NVIDIA CUDA**, **Apple CoreML**, and **multi-threaded CPU**.

```mermaid
flowchart LR
    App["KiranaLang App<br/>create_runtime()"] --> Loader["Bridge Loader<br/>kirana.ffi.open('kiranaonnx')"]
    Loader --> Bridge["KiranaONNX Bridge<br/>(src/runtime.zig)"]
    Bridge --> ORT["Dynamic Load: onnxruntime<br/>OrtGetApiBase() -> v17 (or v14)"]
    ORT --> Probe["Verified EP Probe<br/>DirectML -> CUDA -> CoreML -> CPU"]
    Probe -->|Win GPU OK| DML["DirectML<br/>(DisableMemPattern + ORT_SEQUENTIAL)"]
    Probe -->|NVIDIA OK| CUDA["CUDA GPU"]
    Probe -->|macOS OK| CoreML["CoreML (Neural Engine / GPU)"]
    Probe -->|Fallback| CPU["Multi-Threaded CPU<br/>(intra_threads + ORT_ENABLE_ALL)"]
    ORT -.->|Library Missing| Unavail["Graceful Degrade<br/>available() == false<br/>provider() == 'unavailable'"]
```

---

## 1. Creating & Inspecting `OnnxRuntime`

Create one `OnnxRuntime` per process (or per worker pool) and reuse it to load one or more `OnnxSession` models:

```kirana
from kiranaonnx import create_runtime

# Signature: create_runtime(ort_lib_path: str = "", intra_threads: int = 4, bridge_lib_path: str = "")
rt = create_runtime("", 4, "")
try:
    print("KiranaONNX version:", rt.version())      # e.g. "0.1.0"
    print("ORT available:     ", rt.available())    # true or false
    print("Active provider:   ", rt.provider())     # "DirectML", "CUDA", "CoreML", "CPU", or "unavailable"
    if not rt.available():
        print("Diagnostic:", rt.last_error())
finally:
    rt.close()
```

### `OnnxRuntime` Method Reference

| Method | Return Type | Behavior |
| :--- | :---: | :--- |
| `rt.version()` | `str` | Semantic version of the KiranaONNX bridge (e.g., `"0.1.0"`). |
| `rt.available()` | `bool` | `true` when ONNX Runtime loaded cleanly, `OrtApi` v17/v14 resolved, and `OrtEnv` + CPU memory info initialized. |
| `rt.provider()` | `str` | Verified execution provider: `"DirectML"`, `"CUDA"`, `"CoreML"`, `"CPU"`, or `"unavailable"`. |
| `rt.last_error()` | `str` | Most recent ONNX Runtime or loader diagnostic string (`""` if no error occurred). |
| `rt.load_session(model_path)` | `OnnxSession` | Loads and optimizes an `.onnx` graph (raises on error with `rt.last_error()`). |
| `rt.close()` | `none` | Idempotently closes the runtime handle. Active child sessions safely keep native resources alive via atomic refcounting until they close. |

> [!NOTE]
> Calling `version()`, `available()`, `provider()`, `last_error()`, or `load_session()` after `rt.close()` raises a clear `"KiranaONNX: OnnxRuntime is closed"` error instead of touching a freed handle.

---

## 2. Shared Library Discovery & Environment Variables

KiranaONNX resolves two native libraries cleanly in sequence:

### Stage A: KiranaONNX Bridge (`lib/kiranaonnx/loader.krn`)

1. Explicit `bridge_lib_path` argument passed to `create_runtime()` (or `create_model_hub()`).
2. `KIRANAONNX_LIB` environment variable (via `kirana.path.env_get`).
3. Built-in `kirana.ffi.open("kiranaonnx")` cross-OS auto-discovery—automatically searching the executable directory, `KIRANA_LIB_DIRS`, `dist/lib`, `zig-out/bin`, `zig-out/lib`, and sibling package folders across Windows (`.dll`), Linux (`.so`), and macOS (`.dylib`).

### Stage B: Official ONNX Runtime Library (`src/runtime.zig`)

1. Explicit `ort_lib_path` argument passed to `create_runtime(ort_lib_path, ...)`.
2. `ONNXRUNTIME_LIB` environment variable (UTF-8 safe on Windows via `GetEnvironmentVariableW`, POSIX `getenv` on Linux/macOS).
3. Executable directory (`<exe_dir>/`, `<exe_dir>/bin/`, `<exe_dir>/lib/`, `<exe_dir>/models/`).
4. Platform default locations:

| Platform | Default Library Search Paths |
| :--- | :--- |
| **Windows** | `onnxruntime.dll`, `bin/onnxruntime.dll`, `models/onnxruntime.dll` |
| **Linux** | `libonnxruntime.so`, `/usr/local/lib/libonnxruntime.so`, `/usr/lib/libonnxruntime.so`, `/usr/lib/x86_64-linux-gnu/libonnxruntime.so`, `/usr/lib/aarch64-linux-gnu/libonnxruntime.so` |
| **macOS** | `libonnxruntime.dylib`, `/opt/homebrew/lib/libonnxruntime.dylib`, `/usr/local/lib/libonnxruntime.dylib` |

---

## 3. Execution Providers: DirectML, CUDA, CoreML & CPU

Every session enables **`GraphOptimizationLevel = 99` (`ORT_ENABLE_ALL`)** for operator fusion, constant folding, and layout transforms. KiranaONNX probes hardware providers in priority order and **only reports a GPU/NPU provider when EP registration actually succeeds**:

| Provider | Target Hardware | Native Registration Details |
| :--- | :--- | :--- |
| **DirectML (`"DirectML"`)** | Windows 10/11 — NVIDIA, AMD Radeon, Intel Arc & Iris Xe | Probes `OrtSessionOptionsAppendExecutionProvider_DML`. Automatically sets `DisableMemPattern` and `SetSessionExecutionMode(ORT_SEQUENTIAL)` before attaching device `0`. Falls back cleanly if no D3D12 GPU is available (e.g., headless CI). |
| **CUDA (`"CUDA"`)** | Linux & Windows NVIDIA GPUs | Probes `OrtSessionOptionsAppendExecutionProvider_CUDA` and attaches CUDA device `0` when using a CUDA-enabled ONNX Runtime build. |
| **CoreML (`"CoreML"`)** | macOS Apple Silicon (M1–M4 Neural Engine / GPU) | Probes `OrtSessionOptionsAppendExecutionProvider_CoreML` (and `OrtAppendExecutionProvider_CoreML`) with default flags on macOS. |
| **CPU (`"CPU"`)** | Windows, Linux, macOS (x86_64 & ARM64) | Always available on every ONNX Runtime build; tuned via `intra_threads` and full `ORT_ENABLE_ALL` optimizations. |

> [!TIP]
> **Vendor-Agnostic Windows GPU Acceleration**: Bundle Microsoft's official `Microsoft.ML.OnnxRuntime.DirectML` (`onnxruntime.dll` + `DirectML.dll`) in `bin/` next to your KiranaLang executable. End users with NVIDIA, AMD, or Intel GPUs get instant acceleration without installing a 2 GB CUDA toolkit.

---

## 4. Tuning `intra_threads` for Interactive vs Batch Workloads

`intra_threads` sets ONNX Runtime's `SetIntraOpNumThreads` on every session created by that runtime:

| Workload Profile | Recommended `intra_threads` | Why |
| :--- | :---: | :--- |
| **Interactive `KiranaUI` Desktop App (60 fps)** | `2`–`4` (`clamp(cpu_count() // 2, 2, 6)`) | Keeps physical cores responsive for UI rendering, image decoding, and SQLite WAL writes. |
| **Headless CLI / Server Batch Indexer (CPU)** | Physical core count (`4`–`8`) | Maximizes GEMM and convolution throughput without oversubscribing L3 cache. |
| **GPU Active (`DirectML` / `CUDA` / `CoreML`)** | `2`–`4` (default `4`) | Heavy matrix kernels execute on GPU/NPU; 2–4 CPU threads handle pre/post ops efficiently. |
| **Concurrent Multi-Session Workers** | `1`–`2` per worker | Avoids thread-pool oversubscription (`workers * intra_threads <= physical_cores`). |

```kirana
from kirana.tasks import cpu_count
from kiranaonnx import create_runtime

cores = cpu_count()
threads = cores // 2
if threads < 2:
    threads = 2
if threads > 6:
    threads = 6

rt = create_runtime("", threads)
print("Initialized ONNX Runtime with", threads, "intra-op threads | Provider:", rt.provider())
rt.close()
```

---

## 5. Graceful Fallback Pattern for Desktop Apps

Design production desktop tools so missing ORT binaries or uncached models degrade smoothly to fast deterministic heuristics instead of failing startup:

```kirana
from kirana.buffers import alloc, get as buf_get, set as buf_set
from kiranaonnx import create_runtime, create_model_hub

class EmbeddingEngine:
    def __init__(model_dir: str = "models"):
        self.hub = create_model_hub(model_dir)
        self.rt = create_runtime("", 4)
        self.sess = none
        self.mode = "histogram_fallback"

        if self.rt.available() and self.hub.is_installed("mobileclip_s2_image"):
            try:
                mpath = self.hub.model_path("mobileclip_s2_image")
                self.sess = self.rt.load_session(mpath)
                self.mode = "onnx_" + self.rt.provider().lower()
            except err:
                print("ONNX session load failed, falling back:", str(err))
                self.sess = none
        elif not self.rt.available():
            print("ONNX Runtime unavailable:", self.rt.last_error())

    def compute_vector(img_ctx):
        if self.sess != none:
            tensor = img_ctx.to_tensor_f32(224)
            self.sess.bind_f32("image", [1, 3, 224, 224], tensor)
            return self.sess.run_f32("image_embeddings", 512)

        # Zero-dependency fallback: 16-bin color histogram signature
        hist = img_ctx.histogram_rgba()
        vec = alloc("f32", 16)
        i = 0
        while i < 16:
            acc = 0.0
            j = 0
            while j < 64:
                acc = acc + float(buf_get(hist, i * 64 + j))
                j = j + 1
            buf_set(vec, i, acc)
            i = i + 1
        return vec

    def close():
        if self.sess != none:
            self.sess.close()
            self.sess = none
        self.rt.close()
        return none
```

### Troubleshooting Quick Checks
- **`rt.available() == false`**: Set `ONNXRUNTIME_LIB` to the full path of `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` or place it next to your executable, then inspect `rt.last_error()`.
- **Expected `"DirectML"`, got `"CPU"`**: Verify you are using Microsoft's `DirectML` build of `onnxruntime.dll` (not the CPU-only package) alongside `DirectML.dll`, and check `rt.last_error()` for driver diagnostics.
- **`KiranaONNX: failed to load native library 'kiranaonnx'`**: Build the native bridge with `zig build -Doptimize=ReleaseSafe` or set `KIRANAONNX_LIB` to the compiled shared library path.
