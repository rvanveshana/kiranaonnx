# KiranaONNX Architecture & Dynamic ORT Loader

KiranaONNX avoids static SDK coupling and gigabyte runtime bundles by binding directly to Microsoft's official **ONNX Runtime v17 C ABI** at runtime.

## 1. Dynamic `OrtGetApiBase()` Resolution (`src/runtime.zig`)

1. At startup (`create_runtime()`), `kiranaonnx.dll` dynamically probes `onnxruntime.dll` (Windows), `libonnxruntime.so` (Linux), or `libonnxruntime.dylib` (macOS) from the executable directory, `models/`, or system search path.
2. Resolves `OrtGetApiBase()` and fetches the exact **ORT v17 `OrtApi`** function pointer table (`CreateEnv`, `CreateSessionOptions`, `CreateSession`, `CreateCpuMemoryInfo`, `CreateTensorWithDataAsOrtValue`, `Run`, etc.).
3. If ONNX Runtime is absent on a user's machine, `create_runtime()` degrades gracefully (`provider() == "Unavailable"`) without crashing the host application.

## 2. Automatic Windows DirectML GPU Negotiation

- Probes `OrtSessionOptionsAppendExecutionProvider_DML` on the loaded ORT library.
- When available, configures device 0 (NVIDIA, AMD Radeon, or Intel Arc/Iris GPU) with sequential execution & disabled mem-pattern as required by DirectML.
- Automatically falls back to multi-threaded CPU execution when running on headless CI runners or GPUs without DirectML support.

## 3. Zero-Copy `kirana.buffers` Tensor Pipeline

Traditional Python AI pipelines bounce pixel arrays across PIL → NumPy → PyTorch → ORT, tripling peak memory.

With `KiranaIMG` + `KiranaONNX`:
1. `KiranaIMG.to_tensor_f32(224)` writes normalized NCHW `f32` floats straight into a `kirana.buffers` `ManagedBuffer`.
2. `OnnxSession.run_f32(...)` wraps that exact memory pointer using `CreateTensorWithDataAsOrtValue` (**zero allocation, zero copy**).
3. Output embeddings write directly into a caller-owned `kirana.buffers` buffer ready for `KiranaVec`.

## 4. Constant-Memory Streaming `ModelHub` (`bindings/kirana/kiranaonnx/hub.krn`)

- Maintains a declarative catalog split into **Core** (lightweight essential models) and **Optional Pro Pack** (specialized denoise/segmentation/LUT models).
- Downloads large ONNX weights using KiranaLang's `kirana.http.download_file()` streaming primitive—using constant RAM even for 200+ MB model files.
