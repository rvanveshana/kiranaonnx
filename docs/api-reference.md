# KiranaONNX API Reference

## Runtime & Session (`from kiranaonnx import create_runtime`)

### `OnnxRuntime`
- `rt = create_runtime(ort_path: str = "", lib_path: str = "")` — Initializes ONNX Runtime environment and detects best execution provider.
- `rt.version() -> str` — Returns KiranaONNX bridge version.
- `rt.provider() -> str` — Returns `"DirectML"`, `"CPU"`, or `"Unavailable"`.
- `rt.is_ready() -> bool` — Returns `true` if ONNX Runtime loaded cleanly.
- `rt.load_session(model_path: str, threads: int = 4) -> OnnxSession` — Loads an `.onnx` model graph onto the active provider.
- `rt.close()` — Releases native ORT environment deterministically.

### `OnnxSession`
- `sess.run_f32(in_name: str, in_buf, dims: list[int], out_name: str, out_buf) -> int` — Runs zero-copy `f32` tensor inference, returning number of output floats written.
- `sess.close()` — Releases native `OrtSession`.

## `ModelHub` (`from kiranaonnx import create_model_hub`)

- `hub = create_model_hub(cache_dir: str = "models")` — Manages local ONNX model storage.
- `hub.list_status() -> list[dict]` — Lists catalog entries (`id`, `tier`, `size_mb`, `desc`, `installed`, `path`).
- `hub.model_path(model_id: str) -> str` — Returns resolved local `.onnx` file path.
- `hub.is_installed(model_id: str) -> bool` — Checks whether model weights exist locally.
- `hub.ensure(model_id: str) -> str` — Downloads model via constant-memory streaming HTTP if not already cached.

## C ABI Header (`include/kiranaonnx.h`)
Exports `konnx_version`, `konnx_rt_create`, `konnx_rt_destroy`, `konnx_rt_provider`, `konnx_session_create`, `konnx_session_destroy`, and `konnx_session_run_f32` for direct consumption by C, Rust, Zig, or Python.
