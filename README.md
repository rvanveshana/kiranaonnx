# KiranaONNX

Zero-copy local GPU/CPU ONNX Runtime C-API bridge (`DirectML` on Windows GPU, `CoreML`/`CUDA`/CPU fallback) and streaming `ModelHub` for **KiranaLang**.

## Features

- **Zero Compile-Time SDK Bloat**: Dynamically loads official `onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib` via `OrtGetApiBase()`.
- **Auto GPU Acceleration**: Automatically probes `OrtSessionOptionsAppendExecutionProvider_DML` on Windows (NVIDIA, AMD, Intel Iris/Arc) with graceful CPU fallback.
- **Zero-Copy `kirana.buffers` Tensors**: Binds `f32` and `i64` `ManagedBuffer` pointers directly to ONNX Runtime inputs and writes outputs back into `kirana.buffers`.
- **`ModelHub`**: Local model cache & constant-memory streaming downloader (`kirana.http.download_file`) for core & optional Pro AI packs (`MobileCLIP-S2`, `SCRFD-2.5G`, `FaceLandmarker`, `AdaInt 3D-LUT`, `NAFNet`, `BiSeNet`, `MobileFaceNet`).

## Build & Test

```powershell
zig build -Doptimize=ReleaseFast
zig build test
```
