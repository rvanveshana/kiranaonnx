# Session, Runtime, and C-ABI API Reference

Complete reference for `OnnxRuntime`, `OnnxSession`, `create_runtime`, `load_native`, supported ONNX data type codes, error conditions, and the native C-ABI header (`include/kiranaonnx.h`).

## Module `kiranaonnx` (`lib/kiranaonnx.krn`)

### `create_runtime(ort_lib_path: str = "", intra_threads: int = 4, bridge_lib_path: str = "") -> OnnxRuntime`

Factory helper returning a new `OnnxRuntime(ort_lib_path, intra_threads, bridge_lib_path)`.

| Parameter | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `ort_lib_path` | `str` | `""` | Explicit path to `onnxruntime.dll`, `libonnxruntime.so`, or `libonnxruntime.dylib`. Empty uses automatic discovery (`ONNXRUNTIME_LIB`, `<exe_dir>`, OS defaults). |
| `intra_threads` | `int` | `4` | CPU intra-op thread count (`SetIntraOpNumThreads`). Values `<= 0` default to `4`. |
| `bridge_lib_path` | `str` | `""` | Explicit path to the native `kiranaonnx` bridge library. Empty uses `KIRANAONNX_LIB` or `kirana.ffi.open("kiranaonnx")`. |

- **Returns**: `OnnxRuntime` instance.
- **Raises**: `RuntimeError` if the native `kiranaonnx` bridge cannot be loaded or native runtime allocation fails. Does **not** raise if `onnxruntime` is missing (check `rt.available()`).

---

### `class OnnxRuntime`

Manages the dynamically loaded ONNX Runtime environment (`OrtEnv`, CPU `OrtMemoryInfo`), verified execution provider, and child `OnnxSession` instances.

#### Attributes

| Attribute | Type | Description |
| :--- | :---: | :--- |
| `lib` | `int` | Loaded FFI handle for the native `kiranaonnx` bridge. |
| `handle` | `int` | Opaque native `Runtime*` pointer handle. |
| `closed` | `bool` | `false` while open; `true` after `close()`. |

#### Methods

| Method | Signature | Returns | Raises | Behavior |
| :--- | :--- | :---: | :--- | :--- |
| **`__init__`** | `(ort_lib_path: str = "", intra_threads: int = 4, bridge_lib_path: str = "")` | `OnnxRuntime` | Bridge load or allocation failure | Opens native bridge and initializes `Runtime` (`konnx_runtime_create`). |
| **`version`** | `() -> str` | `str` | Closed runtime | Returns semantic version of KiranaONNX bridge (currently `"0.1.0"`). |
| **`available`** | `() -> bool` | `bool` | Closed runtime | Returns `true` when `onnxruntime` loaded, ORT API v17/v14 resolved, and `OrtEnv` + `OrtMemoryInfo` initialized. |
| **`provider`** | `() -> str` | `str` | Closed runtime | Verified active provider: `"DirectML"`, `"CUDA"`, `"CoreML"`, `"CPU"`, or `"unavailable"`. |
| **`last_error`** | `() -> str` | `str` | Closed runtime | Latest ORT or loader diagnostic string (up to 255 bytes; `""` when none). |
| **`load_session`** | `(model_path: str) -> OnnxSession` | `OnnxSession` | Closed runtime, unavailable ORT, missing/invalid `.onnx` | Loads `.onnx` file with `intra_threads`, `ORT_ENABLE_ALL` (`99`), and negotiated execution provider. |
| **`close`** | `()` | `none` | Never | Idempotently destroys runtime handle (`konnx_runtime_destroy`) and releases FFI pointer. Defers native teardown while child sessions remain open. |

---

### `class OnnxSession`

Loaded ONNX neural network session supporting validated `f32`/`i64` tensor binding, single-output and single-pass multi-output inference, and deterministic teardown.

#### Attributes

| Attribute | Type | Description |
| :--- | :---: | :--- |
| `lib` | `int` | Loaded FFI handle for the native `kiranaonnx` bridge. |
| `handle` | `int` | Opaque native `Session*` pointer handle. |
| `model_path` | `str` | Filesystem path of the loaded `.onnx` model. |
| `runtime` | `OnnxRuntime` or `none` | Optional parent `OnnxRuntime` reference used to attach `last_error()` details. |
| `closed` | `bool` | `false` while open; `true` after `close()`. |

#### Methods

| Method | Signature | Returns | Raises | Behavior |
| :--- | :--- | :---: | :--- | :--- |
| **`__init__`** | `(lib: int, handle: int, model_path: str, runtime = none)` | `OnnxSession` | — | Wraps a native `Session*` handle (prefer `rt.load_session()`). |
| **`set_shape`** | `(name: str, shape: list) -> int` | `int` (`0`) | Closed session, rank not in `1..8`, empty `name`, negative/non-int dim | Declares dimensions for named input `name`. |
| **`bind_f32`** | `(name: str, shape: list, f32_buf) -> int` | `int` (bound bytes) | Closed session, invalid shape, bind failure | Calls `set_shape()` and copies `f32` (`FLOAT`, dtype `1`) bytes into reusable input staging buffer. |
| **`bind_i64`** | `(name: str, shape: list, i64_buf) -> int` | `int` (bound bytes) | Closed session, invalid shape, bind failure | Calls `set_shape()` and copies `i64` (`INT64`, dtype `7`) bytes into reusable input staging buffer. |
| **`run_f32`** | `(output_name: str, max_floats: int)` | `f32` buffer | Closed session, `max_floats <= 0`, ORT failure, non-`f32` dtype, truncation (`last_output_len() > max_floats`) | Runs graph on all bound inputs and writes output into a new `f32` buffer of capacity `max_floats`. |
| **`run_multi_f32`** | `(output_names: list) -> list` | `list` of `f32` buffers | Closed session, empty `output_names`, ORT failure, any non-`f32` output | Executes one forward pass fetching all listed outputs; returns exact-sized `f32` buffers in order. |
| **`last_output_len`** | `() -> int` | `int` | Closed session | Exact element count of most recent `run_f32()` output, or output `#0` of `run_multi_f32()` (`0` before first run). |
| **`last_output_dtype`** | `() -> int` | `int` | Closed session | `ONNXTensorElementDataType` code of most recent output (`0` before first run). |
| **`close`** | `()` | `none` | Never | Idempotently frees `OrtSession`, staging inputs, cached outputs, and releases parent runtime refcount. |

---

## Module `kiranaonnx.loader` (`lib/kiranaonnx/loader.krn`)

### `load_native(explicit_path: str = "") -> int`

Discovers and opens the compiled Zig `kiranaonnx` bridge library in order:
1. `explicit_path` (if non-empty after trimming)
2. `KIRANAONNX_LIB` environment variable
3. `kirana.ffi.open("kiranaonnx")`

- **Returns**: Non-negative FFI library handle.
- **Raises**: `RuntimeError` (`KiranaONNX: failed to load native library '<target>': <err>`) on failure.

---

## ONNX Tensor Element Data Type Codes (`ONNXTensorElementDataType`)

Returned by `sess.last_output_dtype()`, `konnx_session_last_output_dtype`, and `konnx_session_output_dtype`. Native `dtypeByteSize()` in `src/runtime.zig` supports all 13 fixed-width numeric and boolean types below:

| Code | ONNX Name | Byte Width | Kirana `OnnxSession` Support |
| :---: | :--- | :---: | :--- |
| `0` | `UNDEFINED` | — | Initial value before first run; unsupported as runtime output dtype |
| `1` | `FLOAT` (`f32`) | `4` | Input (`bind_f32`) and output (`run_f32`, `run_multi_f32`) |
| `2` | `UINT8` | `1` | Native C-ABI byte copy & bounds check |
| `3` | `INT8` | `1` | Native C-ABI byte copy & bounds check |
| `4` | `UINT16` | `2` | Native C-ABI byte copy & bounds check |
| `5` | `INT16` | `2` | Native C-ABI byte copy & bounds check |
| `6` | `INT32` | `4` | Native C-ABI byte copy & bounds check |
| `7` | `INT64` (`i64`) | `8` | Input (`bind_i64`) and native C-ABI byte copy |
| `8` | `STRING` | — | Unsupported (`error.UnsupportedDtype`) |
| `9` | `BOOL` | `1` | Native C-ABI byte copy & bounds check |
| `10` | `FLOAT16` (`f16`) | `2` | Native C-ABI byte copy & bounds check |
| `11` | `DOUBLE` (`f64`) | `8` | Native C-ABI byte copy & bounds check |
| `12` | `UINT32` | `4` | Native C-ABI byte copy & bounds check |
| `13` | `UINT64` | `8` | Native C-ABI byte copy & bounds check |
| `16` | `BFLOAT16` (`bf16`) | `2` | Native C-ABI byte copy & bounds check |

---

## Native C-ABI Reference (`include/kiranaonnx.h`)

All functions in `src/c_api.zig` are NULL-safe (passing `NULL` returns `NULL`, `0`, `-1`, `""`, or `"unavailable"` instead of crashing). Negative return codes distinguish `-1` (null pointer / invalid argument) from `-2` (runtime / I/O / ORT error).

```c
const char* konnx_version(void);

void*       konnx_runtime_create(const char* ort_lib_path, int64_t intra_threads, int64_t flags);
void        konnx_runtime_destroy(void* rt);
int64_t     konnx_runtime_available(void* rt);
const char* konnx_runtime_provider(void* rt);
const char* konnx_runtime_last_error(void* rt);

void*       konnx_session_load(void* rt, const char* model_path);
void        konnx_session_destroy(void* sess);
int64_t     konnx_session_set_input_shape(void* sess, const char* name, const char* shape_csv);
int64_t     konnx_session_bind_f32(void* sess, const char* name, const uint8_t* f32_bytes, size_t byte_len);
int64_t     konnx_session_bind_i64(void* sess, const char* name, const uint8_t* i64_bytes, size_t byte_len);

int64_t     konnx_session_run(void* sess, const char* output_name, uint8_t* out_bytes, size_t byte_len);
int64_t     konnx_session_last_output_len(void* sess);
int64_t     konnx_session_last_output_dtype(void* sess);
int64_t     konnx_session_run_multi(void* sess, const char* output_names_csv);
int64_t     konnx_session_output_len(void* sess, int64_t index, int64_t unused);
int64_t     konnx_session_output_dtype(void* sess, int64_t index, int64_t unused);
int64_t     konnx_session_read_output(void* sess, int64_t index, uint8_t* out_bytes, size_t byte_len);

int64_t     konnx_sha256_file(void* reserved, const char* file_path, uint8_t* out_hex, size_t byte_len);
```

## Related Reference Pages

- [ModelHub API Reference](model-hub-api.md)
- [Providers and Environment Variables Reference](providers-and-env-vars.md)
