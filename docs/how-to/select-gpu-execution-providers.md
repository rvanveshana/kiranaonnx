# How to Select GPU Execution Providers and Tune CPU Threads

Configure DirectML on Windows, CUDA on Linux or Windows, CoreML on macOS, forced CPU fallback, and intra-op thread counts for interactive and batch workloads.

KiranaONNX selects its execution provider dynamically based on the `onnxruntime` shared library it loads and the hardware available on the host. Every provider is verified by actually appending it to `OrtSessionOptions` during initialization and on every `load_session()` call—KiranaONNX never reports a GPU provider unless registration succeeds.

## Probe Priority Order

When `create_runtime()` initializes and when `rt.load_session()` creates a session, `Runtime.configureExecutionProvider()` probes in strict order:

1. **DirectML** (Windows only): Looks up `OrtSessionOptionsAppendExecutionProvider_DML` and attaches device `0`. Before appending, KiranaONNX calls `DisableMemPattern` and `SetSessionExecutionMode(ORT_SEQUENTIAL)` as required by DirectML. If attachment fails (for example on a headless CI runner without a D3D12 adapter), KiranaONNX calls `EnableMemPattern` and falls through.
2. **CUDA** (Linux and Windows): Looks up `OrtSessionOptionsAppendExecutionProvider_CUDA` and attaches CUDA device `0`.
3. **CoreML** (macOS only): Looks up `OrtSessionOptionsAppendExecutionProvider_CoreML` (or legacy symbol `OrtAppendExecutionProvider_CoreML`) with flags `0`.
4. **CPU** (all platforms): Always available fallback configured with `SetIntraOpNumThreads(intra_threads)` and `SetSessionGraphOptimizationLevel(99)` (`ORT_ENABLE_ALL`).

## Select DirectML on Windows (NVIDIA, AMD, Intel GPUs)

DirectML runs on any DirectX 12 GPU without requiring end users to install a CUDA toolkit.

1. Obtain Microsoft's `Microsoft.ML.OnnxRuntime.DirectML` native binaries (`onnxruntime.dll` and `DirectML.dll`).
2. Place both DLLs in `bin/` next to your executable (or point `ONNXRUNTIME_LIB` / `ort_lib_path` to `onnxruntime.dll`).
3. Initialize the runtime and verify `"DirectML"` is active:

```kirana
# kirana: language=en
from kiranaonnx import create_runtime

rt = create_runtime("bin/onnxruntime.dll", 4)
try:
    print("Available:", rt.available(), "| Provider:", rt.provider())
    if rt.provider() != "DirectML":
        print("Fell back to", rt.provider(), "| Diagnostic:", rt.last_error())
finally:
    rt.close()
```

Keep `DirectML.dll` in the same directory as `onnxruntime.dll` (or on `PATH`). If `DirectML.dll` is missing, DirectML registration fails and KiranaONNX falls back to `"CPU"` while recording the driver/loader status in `rt.last_error()`.

## Select CUDA on Linux or Windows (NVIDIA GPUs)

KiranaONNX probes CUDA whenever the loaded `onnxruntime` binary exports `OrtSessionOptionsAppendExecutionProvider_CUDA` (and on Windows, only if DirectML was not already attached).

- **Linux**: Install or bundle Microsoft's `onnxruntime-linux-x64-gpu` package alongside matching CUDA/cuDNN runtime libraries on `LD_LIBRARY_PATH`, and set `ONNXRUNTIME_LIB`:

```bash
export ONNXRUNTIME_LIB=/opt/onnxruntime-gpu/lib/libonnxruntime.so
kirana run app.krn
```

- **Windows**: Point `ort_lib_path` or `ONNXRUNTIME_LIB` at Microsoft's CUDA `onnxruntime.dll` build (which does not export `OrtSessionOptionsAppendExecutionProvider_DML`), so the probe skips DirectML and attaches CUDA device `0`.

```kirana
# kirana: language=en
from kiranaonnx import create_runtime

rt = create_runtime("C:/opt/ort-cuda/lib/onnxruntime.dll", 4)
try:
    print("Active EP:", rt.provider())   # "CUDA" when CUDA + cuDNN load cleanly
finally:
    rt.close()
```

## Select CoreML on macOS (Apple Silicon)

On macOS, KiranaONNX probes `OrtSessionOptionsAppendExecutionProvider_CoreML` (and falls back to the older `OrtAppendExecutionProvider_CoreML` symbol name).

1. Install ONNX Runtime built with CoreML support (for example via Homebrew `/opt/homebrew/lib/libonnxruntime.dylib` or a bundled dylib under `<exe_dir>/lib/libonnxruntime.dylib`).
2. Initialize `create_runtime()` normally:

```kirana
# kirana: language=en
from kiranaonnx import create_runtime

rt = create_runtime("", 4)
try:
    print("macOS provider:", rt.provider())  # "CoreML" or "CPU"
finally:
    rt.close()
```

## Force Deterministic CPU Execution

`create_runtime()` does not expose a separate provider-override flag; provider selection is determined by the loaded ONNX Runtime shared library. To force deterministic CPU execution (for CI regression tests, headless servers, or diagnosing GPU driver issues), point `ort_lib_path` or `ONNXRUNTIME_LIB` at Microsoft's CPU-only ONNX Runtime build:

```powershell
$env:ONNXRUNTIME_LIB = "C:\opt\ort-cpu\lib\onnxruntime.dll"
kirana run tests/eval_embeddings.krn
```

Or pass it explicitly in code:

```kirana
rt = create_runtime("bin/cpu/onnxruntime.dll", 4)
```

Because the CPU-only build exports none of the GPU EP append symbols, KiranaONNX selects `"CPU"` directly.

## Tune `intra_threads` for Your Workload

The second argument to `create_runtime(ort_lib_path, intra_threads)` sets `SetIntraOpNumThreads` on every session loaded by that runtime. Passing `0` or a negative number falls back to `4`.

| Workload | Recommended `intra_threads` | Rationale |
| :--- | :---: | :--- |
| Interactive `KiranaUI` app (60 fps) | `2`–`4` (`clamp(cores // 2, 2, 6)`) | Leaves physical cores free for UI layout, image decoding, and SQLite WAL commits. |
| Headless CLI / batch indexer on CPU | Physical core count (`4`–`8`) | Maximizes GEMM and convolution throughput without hyperthread thrashing. |
| Active GPU (`DirectML`, `CUDA`, `CoreML`) | `2`–`4` (default `4`) | Heavy operators run on the accelerator; 2–4 CPU threads handle shape/host ops cleanly. |
| Multiple concurrent worker sessions | `1`–`2` per worker | Keep `workers * intra_threads <= physical_cores` to avoid OS scheduler contention. |

```kirana
# kirana: language=en
from kirana.tasks import cpu_count
from kiranaonnx import create_runtime

def recommended_threads() -> int:
    t = cpu_count() // 2
    if t < 2:
        return 2
    if t > 6:
        return 6
    return t

rt = create_runtime("", recommended_threads())
try:
    print("Provider:", rt.provider())
finally:
    rt.close()
```

## Implement a Graceful Fallback When ONNX Runtime Is Absent

For desktop tools where ONNX inference is an enhancement rather than a hard startup requirement, check `rt.available()` and fall back cleanly to a lightweight heuristic:

```kirana
# kirana: language=en
from kiranaonnx import create_runtime, create_model_hub

def init_optional_session(models_dir: str, model_id: str):
    hub = create_model_hub(models_dir)
    rt = create_runtime("", 4)
    if not rt.available():
        print("ONNX disabled (library missing):", rt.last_error())
        return {"rt": rt, "sess": none, "mode": "fallback"}
    if not hub.is_installed(model_id):
        print("ONNX disabled (model not installed):", hub.model_path(model_id))
        return {"rt": rt, "sess": none, "mode": "fallback"}
    try:
        sess = rt.load_session(hub.model_path(model_id))
        return {"rt": rt, "sess": sess, "mode": "onnx_" + rt.provider().lower()}
    except err:
        print("ONNX session failed, falling back:", str(err))
        return {"rt": rt, "sess": none, "mode": "fallback"}
```

## Related Guides

- Understand latency, VRAM, and warmup trade-offs in [Execution Provider Trade-offs](../topics/execution-provider-tradeoffs.md).
- Inspect all shared library search paths in [Providers and Environment Variables Reference](../reference/providers-and-env-vars.md).
- Fix provider fallback issues in [Troubleshoot ORT Runtime and Drivers](troubleshoot-ort-runtime-and-drivers.md).
