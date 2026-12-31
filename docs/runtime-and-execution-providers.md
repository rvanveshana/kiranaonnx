# Runtime Initialization & Hardware Execution Providers

**KiranaONNX** brings local, zero-copy neural network inference to **KiranaLang** desktop, CLI, and server applications in a **~26 KB** native bridge. Rather than statically bundling a multi-hundred-megabyte AI runtime inside your app binary, `OnnxRuntime` dynamically resolves Microsoft's official **ONNX Runtime C API (v17 / v14)** at startup, automatically negotiates **Windows DirectML GPU acceleration** with transparent **CPU fallback**, and degrades gracefully when ONNX Runtime is absent on a user's machine.

```mermaid
flowchart LR
    App["KiranaLang App<br/>create_runtime()"] --> Loader["Bridge Loader<br/>(lib/kiranaonnx/loader.krn)"]
    Loader --> Bridge["kiranaonnx Bridge (~26 KB)<br/>(src/runtime.zig)"]
    Bridge --> ORT["Dynamic Load: onnxruntime<br/>OrtGetApiBase() -> API v17 (or v14)"]
    ORT --> Check{"OrtSessionOptionsAppend<br/>ExecutionProvider_DML?"}
    Check -->|Found & Device 0 OK| DML["DirectML GPU<br/>(NVIDIA / AMD / Intel)"]
    Check -->|Absent or Init Error| CPU["Multi-Threaded CPU<br/>(intra_threads + Graph Opt 99)"]
    ORT -.->|Library Missing| Unavail["Graceful Degrade<br/>available() == false<br/>provider() == 'unavailable'"]
```

---

## 1. Creating & Inspecting `OnnxRuntime`

Use `create_runtime()` (or `OnnxRuntime(...)`) once at application startup and reuse that runtime handle to load one or more `OnnxSession` models:

```kirana
from kiranaonnx import create_runtime

# Signature: create_runtime(ort_lib_path: str = "", intra_threads: int = 4, bridge_lib_path: str = "")
rt = create_runtime("", 4, "")
try:
    print("KiranaONNX version:", rt.version())      # e.g. "0.1.0"
    print("ORT available:     ", rt.available())    # true or false
    print("Active provider:   ", rt.provider())     # "DirectML", "CPU", or "unavailable"
    if not rt.available():
        print("Diagnostic:", rt.last_error())
finally:
    rt.close()
```

### Runtime Status Methods

| Method | Return Type | Meaning |
| :--- | :---: | :--- |
| `rt.version()` | `str` | Semantic version of the KiranaONNX bridge (e.g., `"0.1.0"`). |
| `rt.available()` | `bool` | `true` when ONNX Runtime loaded cleanly, `OrtApi` v17/v14 resolved, and `OrtEnv` + `CpuMemoryInfo` initialized. |
| `rt.provider()` | `str` | Active hardware execution provider: `"DirectML"`, `"CPU"`, or `"unavailable"`. |
| `rt.last_error()` | `str` | Most recent ONNX Runtime or loader diagnostic string (`""` if no error occurred). |
| `rt.load_session(model_path)` | `OnnxSession` | Loads and optimizes an `.onnx` graph (raises on error; inspect `rt.last_error()` for details). |
| `rt.close()` | `none` | Deterministically releases `OrtMemoryInfo`, `OrtEnv`, and the dynamically loaded library handle (safe to call multiple times). |

---

## 2. Shared Library Discovery & Search Order

KiranaONNX loads **two** shared libraries cleanly in sequence:

### Stage A: KiranaONNX Bridge Discovery (`lib/kiranaonnx/loader.krn`)

When `create_runtime(..., bridge_lib_path)` runs, `load_native()` searches in this exact order:
1. Explicit `bridge_lib_path` argument (if non-empty)
2. `KIRANAONNX_LIB` environment variable
3. Windows: `kiranaonnx.dll`, `dist/lib/kiranaonnx.dll`, `dist/kiranaonnx.dll`, `.kirana/deps/kiranaonnx.dll`, `zig-out/bin/kiranaonnx.dll`, `../kiranaonnx/dist/lib/kiranaonnx.dll`, `../kiranaonnx/zig-out/bin/kiranaonnx.dll`, `../../kiranaonnx/zig-out/bin/kiranaonnx.dll`, `bin/kiranaonnx.dll`
4. Linux: `libkiranaonnx.so`, `dist/lib/libkiranaonnx.so`, `zig-out/lib/libkiranaonnx.so`
5. macOS: `libkiranaonnx.dylib`, `dist/lib/libkiranaonnx.dylib`, `zig-out/lib/libkiranaonnx.dylib`

### Stage B: Official ONNX Runtime Library Discovery (`src/runtime.zig`)

Once the bridge is open, `Runtime.init()` dynamically loads Microsoft's ONNX Runtime shared library (`LoadLibraryW` on Windows, `std.DynLib.open` on Linux/macOS):

| Platform | Search Order |
| :--- | :--- |
| **All OS (First)** | Explicit `ort_lib_path` argument passed to `create_runtime(ort_lib_path, ...)` (if non-empty) |
| **Windows** | `onnxruntime.dll` → `bin/onnxruntime.dll` → `models/onnxruntime.dll` |
| **macOS** | `libonnxruntime.dylib` → `/usr/local/lib/libonnxruntime.dylib` |
| **Linux** | `libonnxruntime.so` → `/usr/lib/libonnxruntime.so` |

After opening the library, KiranaONNX resolves `OrtGetApiBase()` and requests **ORT API v17** (supported across ONNX Runtime `1.17` through `1.22+`), automatically falling back to **ORT API v14** on older system installations.

---

## 3. Execution Providers: DirectML, CUDA, CoreML & CPU

KiranaONNX configures every loaded session with **`GraphOptimizationLevel = 99` (`ORT_ENABLE_ALL`)** so operator fusion, constant folding, and layout optimizations run automatically.

| Execution Provider | Platform / GPUs | How KiranaONNX Handles It |
| :--- | :--- | :--- |
| **DirectML (`"DirectML"`)** | Windows 10/11 — NVIDIA, AMD Radeon, Intel Arc / Iris Xe | **Automatic zero-config detection**: if `onnxruntime.dll` exports `OrtSessionOptionsAppendExecutionProvider_DML` (shipped in `Microsoft.ML.OnnxRuntime.DirectML`), KiranaONNX attaches DirectML device `0` on `load_session()`. If GPU init fails (e.g. headless CI or outdated driver), `rt.provider()` automatically falls back to `"CPU"` and records the diagnostic in `rt.last_error()`. |
| **Multi-Threaded CPU (`"CPU"`)** | Windows, Linux, macOS (x86_64 & ARM64) | Always available with any standard `onnxruntime` build; controlled by `intra_threads` and full `ORT_ENABLE_ALL` graph optimizations. |
| **CUDA** | Linux / Windows with NVIDIA GPUs | Supported via CUDA-enabled `libonnxruntime.so` / `onnxruntime.dll` loaded through `ort_lib_path` (with CPU execution active by default until explicit CUDA EP registration is added to your ORT build/bridge). |
| **CoreML** | macOS Apple Silicon (M1–M4 Neural Engine / GPU) | Supported via macOS `libonnxruntime.dylib` loaded through `ort_lib_path` alongside multi-core ARM64 NEON CPU execution. |

> [!TIP]
> **Windows GPU Acceleration in One File**: Drop Microsoft's official DirectML `onnxruntime.dll` (and `DirectML.dll`) into `bin/` or `models/` next to your KiranaLang AOT executable. Every user with an NVIDIA, AMD, or Intel GPU gets instant hardware acceleration with **no 2 GB CUDA toolkit install**.

---

## 4. Tuning `intra_threads` for Throughput vs UI Smoothness

`intra_threads` controls ONNX Runtime's intra-operator parallelism (`SetIntraOpNumThreads`) inside each `OnnxSession`:

| Workload Profile | Recommended `intra_threads` | Rationale |
| :--- | :---: | :--- |
| **Interactive `KiranaUI` Desktop App (60 fps)** | `2` to `4` (or `max(2, cpu_count() // 2)`) | Leaves physical cores free for the UI render thread, `KiranaIMG` decoding, and `KiranaDB` WAL I/O. |
| **Headless CLI / Server Batch Indexer (CPU)** | Physical core count (typically `4`–`8`) | Maximizes single-session GEMM / Conv throughput without oversubscribing L3 cache. |
| **DirectML GPU Active (`rt.provider() == "DirectML"`)** | `2` to `4` (default `4`) | Heavy matrix ops execute on the GPU; 2–4 CPU threads smoothly handle pre/post-processing and small CPU fallback ops. |
| **Multiple Parallel Worker Sessions** | `1` or `2` per runtime | Prevents thread-pool contention (`workers × intra_threads <= physical_cores`). |

```kirana
from kirana.tasks import cpu_count
from kiranaonnx import create_runtime

# Adaptive thread tuning for a desktop app
cores = cpu_count()
threads = cores // 2
if threads < 2:
    threads = 2
if threads > 6:
    threads = 6

rt = create_runtime("", threads)
print("Initialized ONNX Runtime with", threads, "intra-op threads | Provider:", rt.provider())
```

---

## 5. Graceful Fallback Patterns in Production Apps

One of KiranaONNX's core design principles is **never crashing a desktop app when ONNX Runtime or a model file is missing**. Always branch cleanly on `rt.available()` and `hub.is_installed(...)`:

```kirana
# kirana: language=en
# graceful_ai_fallback.krn — Automatic GPU -> CPU -> Non-AI Heuristic Degradation.

from kirana.buffers import alloc, get as buf_get, set as buf_set
from kiranaimg import create_image_context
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
                print("ONNX session load failed, falling back:", self.rt.last_error())
                self.sess = none
        elif not self.rt.available():
            print("ONNX Runtime unavailable:", self.rt.last_error())

    def compute_vector(img_ctx):
        # Fast path: GPU / CPU MobileCLIP-S2 semantic embedding (512-d)
        if self.sess != none:
            tensor = img_ctx.to_tensor_f32(224)
            self.sess.bind_f32("image", [1, 3, 224, 224], tensor)
            return self.sess.run_f32("image_embeddings", 512)

        # Zero-dependency fallback: 16-d KiranaIMG histogram color signature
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

### Next Steps

- Inspect all 8 built-in models, offline caching, and SHA-256 verification in [ModelHub & Offline Caching](model-hub-and-offline-caching.md).
- Build complete vision, text-search, and neural 3D-LUT pipelines in [End-to-End AI Pipelines](end-to-end-ai-pipelines.md).
