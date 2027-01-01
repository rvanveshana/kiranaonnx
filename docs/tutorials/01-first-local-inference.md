# Tutorial 1: Run Your First Local ONNX Inference

Build and run a complete local ONNX inference script in KiranaLang: verify the runtime and execution provider, load a model, bind a `float32` tensor, and inspect output scores.

By the end of this walkthrough you will have:
- Built the native `kiranaonnx` shared library and verified it against your local ONNX Runtime shared library.
- Initialized `OnnxRuntime` with safe `try / finally` teardown and checked the active hardware provider (`DirectML`, `CUDA`, `CoreML`, or `CPU`).
- Loaded an `.onnx` model into an `OnnxSession`, bound a contiguous `f32` tensor from `kirana.buffers`, executed a forward pass with `run_f32()`, and read the resulting scores and output metadata.

## Prerequisites

1. **Zig `0.17.x`** installed on `PATH` to compile the native `kiranaonnx` bridge.
2. **KiranaLang CLI (`kirana`)** installed to run `.krn` scripts.
3. **Microsoft ONNX Runtime** (`1.17`–`1.22+`, or `1.14+` via fallback):
   - Windows: `onnxruntime.dll` (plus `DirectML.dll` if using Microsoft's DirectML NuGet package)
   - Linux: `libonnxruntime.so`
   - macOS: `libonnxruntime.dylib`
4. A local `.onnx` model file with an `f32` input and an `f32` output (this tutorial uses `adaint_3dlut.onnx` or `mobileclip_s2_image.onnx` from the built-in catalog, and shows how to adapt the tensor names and shapes to any custom model).

## Step 1: Build the Native Bridge and Verify Tests

From the `kiranaonnx` repository root, compile the native bridge and run the Zig unit tests:

```powershell
zig build -Doptimize=ReleaseSafe
zig build test
```

On Linux or macOS:

```bash
zig build -Doptimize=ReleaseSafe -Dcpu=baseline
zig build test
```

This produces `zig-out/bin/kiranaonnx.dll` (Windows), `zig-out/lib/libkiranaonnx.so` (Linux), or `zig-out/lib/libkiranaonnx.dylib` (macOS). `kiranaonnx.loader.load_native()` finds `zig-out/bin` and `zig-out/lib` automatically via `kirana.ffi.open("kiranaonnx")`.

## Step 2: Check Runtime Availability and Execution Provider

Create a file named `check_runtime.krn` to verify that KiranaONNX discovers both the native bridge and Microsoft's `onnxruntime` shared library:

```kirana
# kirana: language=en
from kiranaonnx import create_runtime

rt = create_runtime("", 4)
try:
    print("KiranaONNX version:", rt.version())
    print("ORT available:     ", rt.available())
    print("Active provider:   ", rt.provider())
    diag = rt.last_error()
    if diag != "":
        print("Last diagnostic:   ", diag)
finally:
    rt.close()
```

Run it:

```powershell
kirana run check_runtime.krn
```

Expected output when `onnxruntime` is discovered on a Windows GPU machine:

```text
KiranaONNX version: 0.1.0
ORT available:      true
Active provider:    DirectML
```

If `onnxruntime` is not in a default search path, `create_runtime()` does not crash. Instead it reports:

```text
KiranaONNX version: 0.1.0
ORT available:      false
Active provider:    unavailable
Last diagnostic:    onnxruntime shared library not found (set ONNXRUNTIME_LIB or place onnxruntime next to executable)
```

If you see `unavailable`, point `ONNXRUNTIME_LIB` at your `onnxruntime` shared library or pass the path as the first argument to `create_runtime("bin/onnxruntime.dll", 4)`. See [Troubleshoot ORT Runtime and Drivers](../how-to/troubleshoot-ort-runtime-and-drivers.md) if the library still fails to load.

## Step 3: Load a Model and Bind a `float32` Input Tensor

KiranaONNX binds input tensors by their exact ONNX graph input names (such as `"image"` for `mobileclip_s2_image.onnx` or `"input"` for `adaint_3dlut.onnx`). Before running inference, confirm your model's input and output tensor names and shapes (for example from your export script or Netron).

Create `first_inference.krn`. This script loads `models/mobileclip_s2_image.onnx`, allocates a contiguous `[1, 3, 224, 224]` `f32` buffer, populates normalized pixel values, runs `run_f32()`, and reads the top values and output metadata:

```kirana
# kirana: language=en
from kirana.buffers import alloc, get as buf_get, set as buf_set
from kiranaonnx import create_runtime, create_model_hub

def main():
    hub = create_model_hub("models")
    model_path = hub.model_path("mobileclip_s2_image")

    if not hub.is_installed("mobileclip_s2_image"):
        raise "Place mobileclip_s2_image.onnx at: " + model_path

    rt = create_runtime("", 4)
    try:
        if not rt.available():
            raise "ONNX Runtime unavailable: " + rt.last_error()

        print("Loading model on provider:", rt.provider())
        sess = rt.load_session(model_path)
        try:
            # Allocate a contiguous [1, 3, 224, 224] f32 input tensor (150,528 floats = 602,112 bytes)
            elem_count = 1 * 3 * 224 * 224
            input_buf = alloc("f32", elem_count)

            # Fill with a synthetic mid-gray normalized pattern (replace with KiranaIMG pixels in real apps)
            i = 0
            while i < elem_count:
                buf_set(input_buf, i, 0.5)
                i = i + 1

            bound_bytes = sess.bind_f32("image", [1, 3, 224, 224], input_buf)
            print("Bound input bytes:", bound_bytes)

            # Execute forward inference into a validated f32 output buffer
            output_buf = sess.run_f32("image_embeddings", 512)
            out_len = sess.last_output_len()
            out_dtype = sess.last_output_dtype()

            print("Output elements:", out_len, "| ONNX dtype code:", out_dtype)

            # Inspect the first 5 output values and track the peak activation
            peak_idx = 0
            peak_val = buf_get(output_buf, 0)
            k = 0
            while k < out_len:
                v = buf_get(output_buf, k)
                if k < 5:
                    print("  output[" + str(k) + "] =", v)
                if v > peak_val:
                    peak_val = v
                    peak_idx = k
                k = k + 1
            print("Peak element: index", peak_idx, "value", peak_val)
        finally:
            sess.close()
    finally:
        rt.close()

main()
```

Run the script:

```powershell
kirana run first_inference.krn
```

Expected output (numeric values depend on the exact model weights):

```text
Loading model on provider: DirectML
Bound input bytes: 602112
Output elements: 512 | ONNX dtype code: 1
  output[0] = -0.014283
  output[1] = 0.039104
  output[2] = -0.008512
  output[3] = 0.021944
  output[4] = 0.006731
Peak element: index 187 value 0.148921
```

## Step 4: Understand What KiranaONNX Validated Automatically

Even in this small script, `OnnxSession` enforced several safety checks across the FFI boundary:

1. **Shape rank and sign checks**: `bind_f32()` calls `set_shape()`, which rejects empty shapes, negative dimensions, non-integers, and ranks greater than 8.
2. **Overflow-checked byte-length check**: Before calling `CreateTensorWithDataAsOrtValue`, native code computes `product(shape) * 4` with checked multiplication and rejects undersized buffers.
3. **Output dtype check**: `run_f32()` inspects `last_output_dtype()` and confirms ONNX dtype `1` (`FLOAT` / `f32`). If your model emits `FLOAT16` (`10`) or `INT64` (`7`), KiranaONNX raises a clear dtype mismatch error instead of misinterpreting raw bytes.
4. **Truncation protection**: If `max_floats` is smaller than `last_output_len()`, `run_f32()` raises an error instead of silently dropping tail elements.
5. **Deterministic teardown**: Closing `sess` before `rt` releases GPU and CPU allocations deterministically. Even if an exception skips session cleanup or closes `rt` early, atomic reference counting inside `src/runtime.zig` keeps `OrtEnv` alive until all child sessions finish tearing down.

## Step 5: Reuse the Session Across Multiple Frames

Never call `rt.load_session()` inside a loop. Load each model once and rebind new tensors on the same `OnnxSession`. When consecutive frames share the same byte length, `Session.bindBytes()` copies directly into the existing staging allocation with zero heap reallocation:

```kirana
# Reuse one loaded session across a stream of inputs
frame = 0
while frame < 10:
    sess.bind_f32("image", [1, 3, 224, 224], input_buf)
    emb = sess.run_f32("image_embeddings", 512)
    print("Frame", frame, "first feature:", buf_get(emb, 0))
    frame = frame + 1
```

## Next Steps

- Connect real camera JPEGs/RAW files, vector search, and multi-head face detection in [Tutorial 2: End-to-End Vision Pipeline](02-end-to-end-vision-pipeline.md).
- Pin SHA-256 digests and automate local caching in [Cache and Verify Models Offline](../how-to/cache-and-verify-models-offline.md).
- Tune DirectML, CUDA, CoreML, and CPU threads in [Select GPU Execution Providers](../how-to/select-gpu-execution-providers.md).
- Browse the full method signatures in [Session and Runtime API Reference](../reference/session-and-runtime-api.md).
