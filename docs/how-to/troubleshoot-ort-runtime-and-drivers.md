# How to Troubleshoot ONNX Runtime, Drivers, and Tensor Errors

Diagnose missing shared libraries, unexpected CPU fallback, ORT API version mismatches, shape or dtype validation failures, truncation errors, and closed-handle exceptions.

Start every investigation by running a 10-line diagnostic snippet to capture `rt.version()`, `rt.available()`, `rt.provider()`, and `rt.last_error()`:

```kirana
# kirana: language=en
from kiranaonnx import create_runtime

rt = create_runtime("", 4)
try:
    print("version:   ", rt.version())
    print("available: ", rt.available())
    print("provider:  ", rt.provider())
    print("last_error:", rt.last_error())
finally:
    rt.close()
```

## 1. `KiranaONNX: failed to load native library 'kiranaonnx'`

**Cause**: `kiranaonnx.loader.load_native()` could not find or open the compiled Zig bridge (`kiranaonnx.dll`, `libkiranaonnx.so`, or `libkiranaonnx.dylib`).

**Fixes**:
- Build the native bridge from the `kiranaonnx` repository root:
  ```powershell
  zig build -Doptimize=ReleaseSafe
  ```
- Point `KIRANAONNX_LIB` directly to the compiled shared library:
  ```powershell
  $env:KIRANAONNX_LIB = "D:\path\to\kiranaonnx.dll"
  ```
- Or pass `bridge_lib_path` explicitly to `create_runtime("", 4, "bin/kiranaonnx.dll")` and `create_model_hub("models", "bin/kiranaonnx.dll")`.
- Confirm architecture alignment (x86_64 vs ARM64): a 64-bit `kirana` host cannot load a 32-bit DLL or mismatched-architecture `.so`/`.dylib`.

## 2. `rt.available() == false` and `rt.provider() == "unavailable"`

Inspect `rt.last_error()` to pinpoint the exact native failure stage in `Runtime.init()`:

| `rt.last_error()` message | Root Cause | Resolution |
| :--- | :--- | :--- |
| `onnxruntime shared library not found (set ONNXRUNTIME_LIB or place onnxruntime next to executable)` | `platform.openOrtLibrary()` exhausted explicit path, `ONNXRUNTIME_LIB`, `<exe_dir>{/,/bin/,/lib/,/models/}`, and OS defaults. | Set `ONNXRUNTIME_LIB` to the exact shared library path, pass `ort_lib_path` to `create_runtime()`, or copy `onnxruntime` into `<exe_dir>/bin/`. |
| `OrtGetApiBase symbol missing` | The loaded file is not an official ONNX Runtime C-API shared library (or is a stub/wrong DLL with the same name). | Replace it with an official Microsoft ONNX Runtime binary exporting `OrtGetApiBase`. |
| `unsupported ONNX Runtime API version` | `OrtGetApiBase()->GetApi(17)` and `GetApi(14)` both returned `NULL` (ORT older than `1.14`). | Upgrade ONNX Runtime to `1.17`–`1.22+` (minimum supported API is `v14`). |
| Any ORT status string (from `CreateEnv` or `CreateCpuMemoryInfo`) | ONNX Runtime loaded, but environment creation failed internally. | Inspect the ORT status string, check available memory, and confirm matching dependent runtime DLLs/shared libs. |

> [!TIP]
> On Windows, `LoadLibraryW` fails silently (returning `NULL`) if `onnxruntime.dll` depends on a missing companion DLL (such as `DirectML.dll`, `vcruntime140.dll`, or CUDA/cuDNN DLLs). Keep all companion DLLs from Microsoft's ORT package in the same directory as `onnxruntime.dll`.

## 3. Expected `"DirectML"`, `"CUDA"`, or `"CoreML"`, Got `"CPU"`

KiranaONNX only advertises a GPU/NPU provider after successfully attaching it to `OrtSessionOptions`. When hardware attachment fails, it captures the ORT status into `rt.last_error()` and falls back to `"CPU"`.

### DirectML (Windows) fell back to `"CPU"`
- **CPU-only `onnxruntime.dll`**: Verify you downloaded `Microsoft.ML.OnnxRuntime.DirectML`, not the CPU-only `Microsoft.ML.OnnxRuntime` package. Only the DirectML build exports `OrtSessionOptionsAppendExecutionProvider_DML`.
- **Missing `DirectML.dll`**: Place `DirectML.dll` alongside `onnxruntime.dll`.
- **Headless / VM / outdated GPU driver**: Headless CI runners or machines without a DirectX 12 adapter return an error from `AppendExecutionProvider_DML(opts, 0)`. Check `rt.last_error()` for the D3D12 error code and update GPU drivers on physical Windows workstations.

### CUDA (Linux / Windows) fell back to `"CPU"`
- **Windows probe order**: If your `onnxruntime.dll` exports both DirectML and CUDA symbols, DirectML is probed first on Windows. Use Microsoft's CUDA-specific `onnxruntime.dll` build when targeting CUDA on Windows.
- **Missing CUDA / cuDNN runtime libraries**: On Linux, ensure the CUDA and cuDNN versions required by your ONNX Runtime release are on `LD_LIBRARY_PATH` (plus `libonnxruntime_providers_shared.so` and `libonnxruntime_providers_cuda.so` next to `libonnxruntime.so`). Check `rt.last_error()` for missing `.so` details.

### CoreML (macOS) fell back to `"CPU"`
- Verify your `libonnxruntime.dylib` was built with CoreML support enabled (check `/opt/homebrew/lib/libonnxruntime.dylib` or your bundled build).

## 4. `rt.load_session()` Fails on a Model File

Typical causes surfaced in the raised error (`KiranaONNX: failed to load model '<path>': <last_error>`):

- **Runtime is unavailable**: Check `rt.available()` before calling `rt.load_session()`.
- **File missing or unreadable**: Verify `exists(model_path)` and confirm `ModelHub` did not reject a corrupt download.
- **Corrupt or partial `.onnx` file**: Run `sha256_file(model_path)` and compare against your known-good digest, or run `hub.verify_model(model_id, expected_sha256)`.
- **Unsupported opset or operator on GPU EP**: Newer ONNX opsets require a newer `onnxruntime` release (for example ORT `1.19+`). Some dynamic control-flow operators may fail on DirectML/CoreML and succeed on the CPU-only build.

## 5. Shape, Buffer Size, Dtype, and Truncation Errors

| Error Message | Cause | Fix |
| :--- | :--- | :--- |
| `input shape rank for '<name>' must be between 1 and 8` | Passed `[]` or a shape with `> 8` dimensions to `set_shape()` / `bind_*()`. | Pass a non-empty list of 1–8 integer dimensions. |
| `set_shape failed for input '<name>' with shape [...] (code -2)` | A dimension was negative (such as `-1` from a symbolic ONNX export) or non-integer, or `name` was empty. | Substitute concrete non-negative runtime dimensions (for example `[1, 3, 224, 224]`) before binding. |
| `run_f32 failed for output '<name>'` with no ORT message | No inputs were bound (`NoInputs`), an input buffer was smaller than `product(shape) * dtype_bytes` (`BufferTooSmall`), or a dimension was `0`. | Ensure every required input is bound with `bind_f32()` or `bind_i64()` and that buffer length `>= product(shape)`. |
| `run_f32 failed for output '<name>': ... Invalid Feed Input Name / Invalid Output Name` | Tensor name does not match the ONNX graph's exact input/output name. | Inspect the `.onnx` graph (for example in Netron or your export script) and match the exact case-sensitive tensor name (such as `"input.1"` vs `"image"`). |
| `output '<name>' has ONNX dtype <N>, expected f32 (1)` | The model emitted a non-`f32` tensor (commonly `10` = `FLOAT16`, `7` = `INT64`, `6` = `INT32`, `16` = `BFLOAT16`). | Cast the output node to `float32` in the ONNX export, or consume raw typed outputs via the C-ABI (`konnx_session_run` + `konnx_session_last_output_dtype`). |
| `output '<name>' truncated (<actual> elements > max_floats=<cap>)` | `max_floats` passed to `run_f32()` was smaller than the tensor produced by the model. | Increase `max_floats` to at least `<actual>`, or switch to `run_multi_f32(["<name>"])` for exact-size allocation. |
| `max_floats must be > 0` | Passed `0` or a negative value to `run_f32()`. | Pass a positive `max_floats` integer. |

## 6. Closed Handle Errors (`OnnxRuntime is closed` / `OnnxSession ... is closed`)

KiranaONNX guards every method on `OnnxRuntime` and `OnnxSession` with `_check_open()` to prevent use-after-free bugs:

- Always close `OnnxSession` and `OnnxRuntime` inside `finally:` blocks after all inference calls complete.
- Never share a closed session back into a worker loop; if a worker exits or cancels, construct a fresh session on the next run.
- Both `sess.close()` and `rt.close()` are idempotent—calling `close()` more than once is safe.

## 7. `ModelHub` Download or SHA-256 Failures

- **`ModelHub unknown model id: <id>`**: The ID is not in `default_catalog()` and has not been added to `hub.catalog`. Check spelling (for example `"scrfd_2_5g"`, not `"scrfd_2.5g"`).
- **`ModelHub: SHA-256 mismatch for <id>`**: The downloaded `.part` file was automatically deleted. Verify the URL serves the exact expected file (not an HTML login/404 page) and regenerate the pinned digest with `sha256_file()`.
- **`ModelHub: download returned 0 bytes` / `downloaded file is empty`**: Check network connectivity, firewall rules, TLS certificates, and the 300-second timeout in `ensure_downloaded()`.

## Related Guides

- Review the full search path and environment variable order in [Providers and Environment Variables Reference](../reference/providers-and-env-vars.md).
- Verify exact ONNX dtype integers in [Session and Runtime API Reference](../reference/session-and-runtime-api.md).
