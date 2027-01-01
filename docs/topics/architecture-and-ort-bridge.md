# Architecture and the Dynamic ONNX Runtime Bridge

Understand how KiranaONNX dynamically dispatches Microsoft's ONNX Runtime v17/v14 C API, bridges contiguous `kirana.buffers` tensors, enforces bounds safety, and manages session lifetimes atomically.

Shipping local neural inference inside native apps typically forces a choice between bundling a multi-gigabyte Python stack or statically linking hundreds of megabytes of C++ inference code. KiranaONNX takes a third path: a compact Zig shared/static library (`src/runtime.zig`, `src/platform.zig`, `src/c_api.zig`, `src/sha256.zig`) that loads Microsoft's official `onnxruntime` C-API binary dynamically at runtime.

```mermaid
flowchart LR
    App["KiranaLang App (VM / AOT)"] --> Hub["ModelHub (lib/kiranaonnx/hub.krn)<br/>Catalog + .part Staging + SHA-256"]
    App --> RT["OnnxRuntime & OnnxSession<br/>(lib/kiranaonnx.krn)"]
    RT --> Loader["Bridge Loader (lib/kiranaonnx/loader.krn)<br/>explicit -> KIRANAONNX_LIB -> kirana.ffi.open"]
    Loader --> CAPI["Null-Safe C-ABI (src/c_api.zig)<br/>include/kiranaonnx.h"]
    CAPI --> Core["Core Bridge (src/runtime.zig + src/platform.zig)<br/>Refcount + OS Mutexes + Dtype/Shape Bounds"]
    Core --> ORT["Official onnxruntime (.dll / .so / .dylib)<br/>OrtGetApiBase() -> v17 (fallback v14)"]
    ORT --> EP["DirectML / CUDA / CoreML"]
    ORT --> CPU["Multi-Threaded CPU (ORT_ENABLE_ALL)"]
```

## Two-Stage Native Discovery

KiranaONNX decouples its own tiny bridge from Microsoft's ONNX Runtime binary so applications can upgrade or swap `onnxruntime` (CPU, DirectML, CUDA, CoreML) without recompiling KiranaONNX or their KiranaLang binary:

1. **Stage 1 — KiranaONNX Bridge (`lib/kiranaonnx/loader.krn`)**: Resolves `explicit_path`, then `KIRANAONNX_LIB`, then `kirana.ffi.open("kiranaonnx")`.
2. **Stage 2 — Official ONNX Runtime (`src/platform.zig`)**: Resolves `ort_lib_path`, then `ONNXRUNTIME_LIB`, then `<exe_dir>` (`""`, `/bin`, `/lib`, `/models`), then OS-specific default directories via `LoadLibraryW` (Windows, UTF-16 safe) or `std.DynLib.open` (Linux/macOS).

If Stage 2 does not find `onnxruntime`, `Runtime.init()` does not fail or abort. It allocates a valid `Runtime` struct with `available() == false`, `provider() == "unavailable"`, and a diagnostic in `err_buf`, letting the host application degrade cleanly.

## Dynamic `OrtGetApiBase()` v17/v14 Dispatch

Instead of compiling against platform-specific ONNX Runtime headers and import libraries, `src/runtime.zig` looks up one exported symbol—`OrtGetApiBase`—and reads function pointers directly from the ABI-stable `OrtApi` table:

- Requests `base.GetApi(17)` first (covering ONNX Runtime `1.17` through `1.22+`), falling back to `base.GetApi(14)` on older installations.
- Dispatches only the verified `OrtApi` table slots needed for environment creation (`3`), session creation (`7`), graph execution (`9`), session options (`10`, `13`, `16`, `17`, `23`, `24`), tensor creation and inspection (`49`, `51`, `60`, `64`, `65`, `69`), error extraction (`2`), and resource release (`92`–`96`, `99`, `100`).
- Calls `CreateEnv` with log level `3` (`ORT_LOGGING_LEVEL_ERROR`) and log ID `"kiranaonnx"`, and `CreateCpuMemoryInfo` with `OrtArenaAllocator (1)` and `OrtMemTypeDefault (0)`.
- On Windows, converts UTF-8 `model_path` strings to UTF-16 via `utf8ToUtf16LeAllocZ` before calling `CreateSession`, so international file paths work reliably.

## Execution Provider Verification and Session Options

Every provider is verified by actually registering it onto an `OrtSessionOptions` instance—both during `Runtime.init()` (via a temporary probe `OrtSessionOptions`) and during every `Session.load()`:

- **Graph Optimization**: Sets `SetSessionGraphOptimizationLevel(opts, 99)` (`ORT_ENABLE_ALL`) for constant folding, operator fusion, and layout transformations.
- **CPU Threading**: Applies `SetIntraOpNumThreads(opts, intra_threads)` (`<= 0` normalized to `4`).
- **DirectML Guardrails**: On Windows, before calling `OrtSessionOptionsAppendExecutionProvider_DML(opts, 0)`, KiranaONNX disables memory pattern optimization (`DisableMemPattern`, slot `17`) and sets sequential execution mode (`ORT_SEQUENTIAL = 0`, slot `13`). If DirectML attachment returns an `OrtStatus` error, KiranaONNX captures the message, calls `EnableMemPattern` (slot `16`), and falls through to CUDA or CPU.

## Contiguous Tensor Flow and In-Place Buffer Reuse

KiranaLang's `kirana.buffers` module exposes raw contiguous `f32` and `i64` byte allocations directly over FFI. KiranaONNX pairs that with bounded, reusable native staging buffers:

```mermaid
sequenceDiagram
    participant App as KiranaLang App
    participant Sess as OnnxSession (src/runtime.zig)
    participant ORT as ONNX Runtime (OrtApi)

    App->>Sess: bind_f32("image", [1,3,224,224], buf)
    Sess->>Sess: parseShapeCsv() + reuse or OOM-safe realloc staging bytes
    App->>Sess: run_f32("image_embeddings", 512)
    Sess->>Sess: computeTensorByteLen() (overflow-checked) <= bytes.len
    Sess->>ORT: CreateTensorWithDataAsOrtValue(mem_info, bytes.ptr, ...)
    Sess->>ORT: Run(raw_sess, inputs, outputs)
    ORT-->>Sess: OrtValue* output
    Sess->>ORT: GetTensorTypeAndShape + GetTensorElementType + GetTensorShapeElementCount
    Sess->>Sess: Copy min(total_bytes, out_buf.len), ReleaseValue + ReleaseTypeAndShapeInfo
    Sess-->>App: Validate dtype == 1 (f32) and last_output_len <= max_floats
```

Key native memory-safety invariants enforced in `src/runtime.zig`:

1. **Zero per-frame heap churn**: `Session.bindBytes()` reuses `in.bytes` in place whenever `in.bytes.len == data.len`.
2. **OOM-safe resizing**: When a tensor size changes, `bindBytes()` calls `allocator.dupe(u8, data)` *before* freeing the previous `in.bytes`. If allocation fails, the previous buffer stays intact—never leaving a dangling pointer or triggering a double-free.
3. **Overflow-checked input bounds**: `computeTensorByteLen()` multiplies dimensions and element byte width with checked `std.math.mul` and rejects shapes whose byte requirement exceeds the bound buffer or equals `0`.
4. **Exact output dtype and byte-width calculation**: `extractOutputTensor()` queries `GetTensorElementType` and maps it through `dtypeByteSize()` (`1`, `2`, `4`, or `8` bytes across 13 numeric/bool ONNX dtypes) before computing `elem_count * elem_size` with overflow protection. A model returning `f16` (`2` bytes/element) or `u8` (`1` byte/element) can never cause an over-read past ORT's buffer.
5. **Single-pass multi-output caching**: `runMulti()` runs `OrtApi.Run` once, duplicates each output tensor's exact byte payload into `Session.outputs`, and releases all `OrtValue` handles immediately via `defer`. Kirana then queries `output_dtype` and `output_len` per index and reads each output into an exact-sized `kirana.buffers` `f32` buffer.

## Thread Safety, NULL C-ABI Safety, and Atomic Runtime Lifetimes

- **Cross-platform OS mutexes (`src/platform.zig`)**: Uses Windows `SRWLOCK` (`AcquireSRWLockExclusive`/`ReleaseSRWLockExclusive`) and POSIX `pthread_mutex_t`—zero external runtime dependencies. `Runtime.mutex` guards `provider_name` and `err_buf`; `Session.mutex` serializes input binding, inference, and output cache access per session.
- **Atomic runtime refcounting**: `Runtime` maintains `ref_count` (starts at `1`), `active_sessions`, and `closing` atomically. `Session.load()` calls `retainForSession()`, and `Session.deinit()` calls `releaseFromSession()`. If caller code closes `OnnxRuntime` before closing a child `OnnxSession`, `Runtime.deinit()` sets `closing = true` (blocking any new sessions) and decrements `ref_count`, deferring `ReleaseMemoryInfo`, `ReleaseEnv`, and `FreeLibrary`/`dlclose` until the final child session closes.
- **Kirana-level closed guards**: `OnnxRuntime` and `OnnxSession` both track `self.closed` and call `_check_open()` before invoking FFI, turning post-close calls into deterministic Kirana exceptions while keeping `close()` idempotent.
- **NULL-safe C-ABI (`src/c_api.zig`)**: Every exported `konnx_*` function accepts nullable pointers and returns clean sentinel values (`null`, `0`, `-1`, `""`, or `"unavailable"`) rather than dereferencing `NULL`.

## Constant-Memory Native SHA-256 (`src/sha256.zig`)

`konnx_sha256_file` streams files through a stack-allocated 64 KiB buffer (`var buf: [65536]u8`) into Zig's `std.crypto.hash.sha2.Sha256`, using `CreateFileW`/`ReadFile` on Windows (full UTF-8 path support) and `fopen`/`fread`/`ferror` on POSIX. Memory consumption stays constant regardless of whether an `.onnx` checkpoint is 3 MB or 4 GB, and verification never spawns external shell utilities.

## Related Guides

- Compare hardware provider behavior and session option trade-offs in [Execution Provider Trade-offs](execution-provider-tradeoffs.md).
- Browse all C-ABI exports and Kirana APIs in [Session and Runtime API Reference](../reference/session-and-runtime-api.md).
