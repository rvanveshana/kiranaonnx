# Execution Providers, Library Discovery, and Environment Variables Reference

Complete reference for supported execution providers, platform library search order, environment variables (`KIRANAONNX_LIB`, `ONNXRUNTIME_LIB`), and ONNX Runtime C-API slots used by KiranaONNX.

## Supported Execution Providers

Returned by `rt.provider()` (`konnx_runtime_provider`). KiranaONNX probes providers in priority order (`DirectML` -> `CUDA` -> `CoreML` -> `CPU`) and reports a provider only after registering it onto an `OrtSessionOptions` instance.

| Provider String | Platforms | Probed Symbol(s) in `onnxruntime` | Session Options Applied |
| :--- | :--- | :--- | :--- |
| **`"DirectML"`** | Windows | `OrtSessionOptionsAppendExecutionProvider_DML(opts, 0)` | `DisableMemPattern(opts)` + `SetSessionExecutionMode(opts, ORT_SEQUENTIAL)` before append; `EnableMemPattern(opts)` if append fails. |
| **`"CUDA"`** | Linux, Windows | `OrtSessionOptionsAppendExecutionProvider_CUDA(opts, 0)` | Default device `0` attachment. |
| **`"CoreML"`** | macOS | `OrtSessionOptionsAppendExecutionProvider_CoreML(opts, 0)` or fallback `OrtAppendExecutionProvider_CoreML(opts, 0)` | Default CoreML flags (`0`). |
| **`"CPU"`** | Windows, Linux, macOS | Built-in fallback | `SetIntraOpNumThreads(opts, intra_threads)` and `SetSessionGraphOptimizationLevel(opts, 99)` (`ORT_ENABLE_ALL`). |
| **`"unavailable"`** | All | Returned when `onnxruntime` failed to load or initialize (`rt.available() == false`). | None. |

Note: `SetIntraOpNumThreads` and `SetSessionGraphOptimizationLevel(99)` are applied on every loaded session regardless of which execution provider attaches.

---

## Environment Variables

| Variable | Read By | Purpose |
| :--- | :--- | :--- |
| **`KIRANAONNX_LIB`** | `lib/kiranaonnx/loader.krn` (`load_native`) | Explicit path to the native KiranaONNX bridge (`kiranaonnx.dll` / `libkiranaonnx.so` / `libkiranaonnx.dylib`). Used when `bridge_lib_path` argument is `""`. |
| **`ONNXRUNTIME_LIB`** | `src/platform.zig` (`openOrtLibrary`) | Explicit path to Microsoft's official ONNX Runtime shared library (`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`). Used when `ort_lib_path` argument is `""`. Read UTF-16 safely via `GetEnvironmentVariableW` on Windows and `getenv` on POSIX. |
| **`KIRANA_LIB_DIRS`** | KiranaLang runtime (`kirana.ffi.open`) | Additional search directories consulted when `load_native()` falls back to `kirana.ffi.open("kiranaonnx")`. |

---

## Shared Library Search Order

### 1. KiranaONNX Bridge (`lib/kiranaonnx/loader.krn`)

1. Explicit `bridge_lib_path` parameter (stripped of whitespace).
2. `KIRANAONNX_LIB` environment variable (stripped of whitespace).
3. `kirana.ffi.open("kiranaonnx")`, which searches KiranaLang's standard native library directories (`<exe_dir>`, `KIRANA_LIB_DIRS`, `dist/lib`, `zig-out/bin`, `zig-out/lib`, and sibling packages) using the OS shared library naming convention.

### 2. Official ONNX Runtime (`src/platform.zig`)

1. Explicit `ort_lib_path` parameter (passed to `create_runtime(ort_lib_path, ...)`).
2. `ONNXRUNTIME_LIB` environment variable.
3. Executable directory subdirectories (`<exe_dir>` resolved via `GetModuleFileNameW` on Windows, `_NSGetExecutablePath` on macOS, `/proc/self/exe` on Linux):
   - `<exe_dir>/<lib_name>`
   - `<exe_dir>/bin/<lib_name>`
   - `<exe_dir>/lib/<lib_name>`
   - `<exe_dir>/models/<lib_name>`
4. OS default paths:

| OS | Library Filename | Default Candidate Paths (in order) |
| :--- | :--- | :--- |
| **Windows** | `onnxruntime.dll` | `onnxruntime.dll`, `bin/onnxruntime.dll`, `models/onnxruntime.dll` |
| **macOS** | `libonnxruntime.dylib` | `libonnxruntime.dylib`, `/opt/homebrew/lib/libonnxruntime.dylib`, `/usr/local/lib/libonnxruntime.dylib` |
| **Linux** | `libonnxruntime.so` | `libonnxruntime.so`, `/usr/local/lib/libonnxruntime.so`, `/usr/lib/libonnxruntime.so`, `/usr/lib/x86_64-linux-gnu/libonnxruntime.so`, `/usr/lib/aarch64-linux-gnu/libonnxruntime.so` |

---

## ONNX Runtime C-API Version & Function Table Slots

KiranaONNX requests `OrtGetApiBase()->GetApi(17)` (ONNX Runtime `1.17`–`1.22+`) and falls back to `GetApi(14)` (`1.14`–`1.16`). The following `OrtApi` table indices are used in `src/runtime.zig`:

| Slot | `OrtApi` Function | Used For |
| :---: | :--- | :--- |
| `2` | `GetErrorMessage` | Extracting human-readable `OrtStatus` errors into `rt.err_buf` |
| `3` | `CreateEnv` | Creating `OrtEnv` (log level `3` = error, log ID `"kiranaonnx"`) |
| `7` | `CreateSession` | Loading `.onnx` files (UTF-16 wide path on Windows, UTF-8 on POSIX) |
| `9` | `Run` | Single-output and multi-output graph execution |
| `10` | `CreateSessionOptions` | Allocating per-probe / per-session options |
| `13` | `SetSessionExecutionMode` | Setting `ORT_SEQUENTIAL` (`0`) for DirectML |
| `16` | `EnableMemPattern` | Restoring memory pattern optimization if DirectML probe fails |
| `17` | `DisableMemPattern` | Disabling memory pattern optimization before DirectML attachment |
| `23` | `SetSessionGraphOptimizationLevel` | Enabling `ORT_ENABLE_ALL` (`99`) |
| `24` | `SetIntraOpNumThreads` | Applying `intra_threads` |
| `49` | `CreateTensorWithDataAsOrtValue` | Wrapping validated staging buffers as `OrtValue` inputs |
| `51` | `GetTensorMutableData` | Reading raw output tensor data pointer |
| `60` | `GetTensorElementType` | Querying exact output `ONNXTensorElementDataType` |
| `64` | `GetTensorShapeElementCount` | Querying exact output element count |
| `65` | `GetTensorTypeAndShape` | Inspecting output tensor type and shape info |
| `69` | `CreateCpuMemoryInfo` | Creating CPU `OrtMemoryInfo` (`OrtArenaAllocator = 1`, `OrtMemTypeDefault = 0`) |
| `92` | `ReleaseEnv` | Releasing `OrtEnv` when runtime refcount reaches `0` |
| `93` | `ReleaseStatus` | Freeing `OrtStatus` after capturing its message |
| `94` | `ReleaseMemoryInfo` | Releasing CPU `OrtMemoryInfo` |
| `95` | `ReleaseSession` | Releasing `OrtSession` on `sess.close()` |
| `96` | `ReleaseValue` | Releasing input and output `OrtValue` handles |
| `99` | `ReleaseTensorTypeAndShapeInfo` | Releasing output shape/type descriptor |
| `100` | `ReleaseSessionOptions` | Releasing `OrtSessionOptions` |

## Related Guides

- Practical provider setup and thread tuning in [Select GPU Execution Providers](../how-to/select-gpu-execution-providers.md).
- Troubleshooting missing libraries and fallback errors in [Troubleshoot ORT Runtime and Drivers](../how-to/troubleshoot-ort-runtime-and-drivers.md).
