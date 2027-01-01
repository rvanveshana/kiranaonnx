# Execution Provider Trade-offs: DirectML, CUDA, CoreML, and CPU

Compare throughput, first-inference warmup latency, VRAM footprint, session option effects, and packaging portability across every execution provider supported by KiranaONNX.

KiranaONNX supports four verified execution backends through a single KiranaLang API: **DirectML**, **CUDA**, **CoreML**, and **CPU**. Choosing which ONNX Runtime binary to bundle—and how to size batches and threads—depends on your target hardware, installer size budget, and workload shape.

## Provider Comparison Matrix

| Dimension | DirectML (`"DirectML"`) | CUDA (`"CUDA"`) | CoreML (`"CoreML"`) | CPU (`"CPU"`) |
| :--- | :--- | :--- | :--- | :--- |
| **Operating systems** | Windows 10/11 | Linux, Windows | macOS (Apple Silicon / Intel) | Windows, Linux, macOS |
| **Hardware coverage** | NVIDIA, AMD Radeon, Intel Arc & Iris Xe (any DirectX 12 GPU) | NVIDIA GPUs only | Apple Neural Engine (ANE), Metal GPU, CPU | Any x86_64 or ARM64 CPU |
| **End-user prerequisites** | None beyond bundled `onnxruntime.dll` + `DirectML.dll` | Matching NVIDIA driver + CUDA/cuDNN runtime libs | Built into macOS | None beyond `onnxruntime` binary |
| **First-run warmup cost** | Moderate (D3D12 shader/graph compilation on first `load_session` + first `run`) | Moderate–High (CUDA context init + cuDNN algorithm search) | Moderate–High (CoreML model compilation on first load) | Low (fast graph optimization only) |
| **VRAM / memory profile** | Uses GPU VRAM; `DisableMemPattern` disables static arena reuse to satisfy DirectML | High peak VRAM with fast arena caching; scales well to larger batches | Unified memory on Apple Silicon (no PCIe host-to-device copy penalty) | Host RAM only; predictable footprint |
| **Batch scaling** | Strong for CNNs/ViTs at batch 4–16; dim changes can re-trigger shader work | Strongest throughput on large batches and transformer workloads | Best on fixed shapes; dynamic shapes may fall back to CPU subgraphs | Near-linear latency per item; small batches (`1`–`4`) are usually optimal |
| **Determinism across runs** | Minor floating-point variance across GPU vendors/drivers | Minor variance across GPU architectures/cuDNN kernels | Minor variance across ANE vs GPU execution | Highest numeric reproducibility across machines |

## Why KiranaONNX Configures DirectML with `DisableMemPattern` and `ORT_SEQUENTIAL`

Microsoft's DirectML execution provider requires two specific session options before `OrtSessionOptionsAppendExecutionProvider_DML(opts, 0)` is called:

1. **`DisableMemPattern`** (`OrtApi` slot `17`): DirectML manages GPU buffer lifetimes asynchronously through Direct3D 12 command queues rather than ORT's static CPU memory pattern planner. Leaving memory pattern optimization enabled can cause invalid memory reuse or session creation errors on DirectML.
2. **`SetSessionExecutionMode(ORT_SEQUENTIAL)`** (`OrtApi` slot `13`, value `0`): Enforces sequential operator dispatch onto the D3D12 command list so GPU kernels do not race across parallel inter-op threads.

If DirectML attachment fails (for instance on a headless VM with no D3D12 GPU), KiranaONNX automatically calls `EnableMemPattern` (slot `16`) before falling through to CUDA or CPU so CPU sessions keep full memory pattern reuse.

## Warmup Cost vs Steady-State Latency

All GPU and NPU providers pay a one-time initialization cost:
- **Session load (`rt.load_session`)**: Runs `ORT_ENABLE_ALL` (`99`) graph optimizations (operator fusion, constant folding, layout rewrites) and initializes the execution provider.
- **First forward pass (`run_f32` / `run_multi_f32`)**: Compiles GPU shaders or selects kernel algorithms for the bound input shape.

Practical implications for application design:
- **Keep sessions long-lived**: Load each model once at startup (or lazily on first use) and keep the `OnnxSession` open across the entire batch or app lifetime.
- **Warm up once off the UI thread**: In interactive `KiranaUI` apps, run one dummy inference on a background `kirana.tasks` worker if you want the first user interaction to feel instant.
- **Stabilize shapes on GPU**: Changing `[N, 3, H, W]` on every call can force DirectML or CoreML to rebuild execution plans. Bucket dynamic sizes or use a consistent full-batch size (`N = 4` or `N = 8`) with only one tail-batch resize at the end.

## When CPU Is the Better Choice

GPU acceleration is not automatically faster for every model:

- **Tiny models at batch 1**: Lightweight networks like `adaint_3dlut` (`3 MB`) or `face_landmarker` (`4 MB`) on small `[1, 3, 256, 256]` inputs can finish in a few milliseconds on 4 CPU threads—sometimes faster than PCIe transfer + GPU dispatch overhead on discrete GPUs.
- **CI and golden-output regression tests**: Pinning the CPU-only `onnxruntime` build via `ONNXRUNTIME_LIB` gives consistent floating-point outputs across Linux and Windows CI runners without GPU hardware.
- **Memory-constrained headless servers**: CPU-only ONNX Runtime avoids GPU driver dependencies and keeps container images small.

## Packaging Portability Recommendations

- **Windows consumer desktop apps**: Ship `Microsoft.ML.OnnxRuntime.DirectML` (`onnxruntime.dll` + `DirectML.dll`) in `bin/`. Users on NVIDIA, AMD, and Intel GPUs get automatic DirectML acceleration, and users without D3D12 hardware fall back cleanly to `"CPU"`.
- **Linux workstations / GPU servers**: Ship or require `onnxruntime-linux-x64-gpu` with CUDA when targeting NVIDIA servers, or `onnxruntime-linux-x64` CPU-only for portable CLI tools.
- **macOS desktop apps**: Ship universal/arm64 `libonnxruntime.dylib` with CoreML enabled so Apple Silicon users leverage unified memory and ANE/Metal while Intel Macs fall back to `"CPU"`.

## Related Guides

- Step-by-step setup for each provider in [Select GPU Execution Providers](../how-to/select-gpu-execution-providers.md).
- Complete platform matrix and environment overrides in [Providers and Environment Variables Reference](../reference/providers-and-env-vars.md).
