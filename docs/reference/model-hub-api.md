# ModelHub API and Built-In Catalog Reference

Complete reference for `ModelHub`, `create_model_hub`, `default_catalog`, `sha256_file`, all 8 built-in Core and Pro catalog entries, cache staging behavior, and error conditions.

All functions and classes below are defined in `lib/kiranaonnx/hub.krn` and re-exported at top level from `lib/kiranaonnx.krn` (except `ModelHub` itself, which is constructed via `create_model_hub()` or imported directly from `kiranaonnx.hub`).

## Top-Level Functions

### `create_model_hub(cache_dir: str = "models", bridge_lib_path: str = "") -> ModelHub`

Creates a `ModelHub` targeting `cache_dir` with a fresh copy of `default_catalog()`. Does not create `cache_dir` until a file is staged or downloaded.

| Parameter | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `cache_dir` | `str` | `"models"` | Local directory where `.onnx` files are resolved and cached. |
| `bridge_lib_path` | `str` | `""` | Optional explicit path to the native `kiranaonnx` bridge library used by `sha256_file()`. |

### `default_catalog() -> dict`

Returns a freshly allocated dictionary mapping each built-in model ID to a metadata dictionary with keys `filename` (`str`), `size_mb` (`int`), `tier` (`str`), `desc` (`str`), and `sha256` (`str`, default `""`).

### `sha256_file(path: str, bridge_lib_path: str = "") -> str`

Streams `path` in 64 KiB chunks through native `konnx_sha256_file` (`src/sha256.zig`) and returns its 64-character lowercase hexadecimal SHA-256 digest.

- **Parameters**: `path: str`, `bridge_lib_path: str = ""`
- **Returns**: 64-character lowercase hex string.
- **Raises**: `RuntimeError` if the native bridge cannot be loaded, `path` cannot be opened/read, or native return code `!= 64` (`-1` invalid args/buffer, `-2` I/O failure).
- **Empty file behavior**: Hashing a 0-byte file succeeds and returns `"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"`.

---

## `class ModelHub` (`lib/kiranaonnx/hub.krn`)

### Attributes

| Attribute | Type | Description |
| :--- | :---: | :--- |
| `cache_dir` | `str` | Root directory for cached model files. |
| `bridge_lib_path` | `str` | Optional bridge library path forwarded to `sha256_file()`. |
| `catalog` | `dict` | Mutable model catalog initialized from `default_catalog()`. Add custom entries or pin `"sha256"` strings here. |

### Methods

| Method | Signature | Returns | Raises | Behavior |
| :--- | :--- | :---: | :--- | :--- |
| **`__init__`** | `(cache_dir: str = "models", bridge_lib_path: str = "")` | `ModelHub` | — | Stores configuration and initializes `self.catalog = default_catalog()`. |
| **`model_path`** | `(model_id: str) -> str` | `str` | Unknown `model_id` | Returns `path_join(self.cache_dir, self.catalog[model_id]["filename"])`. Does not check disk existence. |
| **`is_installed`** | `(model_id: str) -> bool` | `bool` | Unknown `model_id` | Returns `true` iff `<dest>` exists and `file_size(dest) > 0`. Does not compute SHA-256. |
| **`verify_model`** | `(model_id: str, expected_sha256: str = "") -> bool` | `bool` | Unknown `model_id` or hash I/O error | Returns `false` if missing or empty. If a digest is configured (via `expected_sha256` or catalog `"sha256"`), compares against `sha256_file(dest)`. Returns `true` if no digest is configured and file is non-empty. |
| **`list_status`** | `() -> list` | `list` of `dict` | — | Returns one dict per catalog key with keys `id`, `tier`, `size_mb`, `desc`, `installed`, and `path`. |
| **`install_staged`** | `(model_id: str, part_path: str, expected_sha256: str = "") -> str` | `str` (`dest`) | Unknown `model_id`, missing/empty `part_path`, SHA-256 mismatch, I/O error | Verifies `part_path` (`file_size > 0` + optional SHA-256), creates `cache_dir` if needed, removes any existing `<dest>`, and renames `part_path` to `<dest>`. Always deletes `part_path` on error. |
| **`ensure_downloaded`** | `(model_id: str, url: str, expected_sha256: str = "") -> str` | `str` (`dest`) | Unknown `model_id`, HTTP failure, 0-byte payload, SHA-256 mismatch | Reuses valid cached `<dest>` (removes stale/corrupt `<dest>`), downloads `url` to `<dest>.part` (`download_file(url, part, 300000)`), and promotes via `install_staged()`. Always deletes `<dest>.part` on error. |

### Checksum Precedence and Normalization

Both `verify_model()`, `install_staged()`, and `ensure_downloaded()` resolve the expected digest with `_expected_sha256(model_id, caller_sha256)`:

1. If `caller_sha256.strip().lower()` is non-empty, use it.
2. Otherwise, if `self.catalog[model_id]` contains a non-`none`, non-empty `"sha256"` value, strip and lowercase it.
3. Otherwise, skip cryptographic comparison (checking only `file_size > 0`).

---

## Built-In 8-Model Catalog (`default_catalog()`)

Total built-in footprint: **Core tier = `74 MB` (5 models)**, **Pro tier = `43 MB` (3 models)**, **Full catalog = `117 MB` (8 models)**.

| Model ID | Filename | `size_mb` | `tier` | Description (`desc`) |
| :--- | :--- | :---: | :---: | :--- |
| **`mobileclip_s2_image`** | `mobileclip_s2_image.onnx` | `38` | `core` | Aspect-preserving visual embeddings for bursts, semantic search & smart albums |
| **`mobileclip_s2_text`** | `mobileclip_s2_text.onnx` | `26` | `core` | Offline natural-language text encoder paired with MobileCLIP-S2 |
| **`scrfd_2_5g`** | `scrfd_2.5g.onnx` | `3` | `core` | High-recall 50+ face detector for wide group and wedding shots |
| **`face_landmarker`** | `face_landmarker.onnx` | `4` | `core` | ROI face landmarks for blink, smile, and front-gaze prominence scoring |
| **`adaint_3dlut`** | `adaint_3dlut.onnx` | `3` | `core` | Image-adaptive 33x33x33 3D-LUT predictor for studio color grading |
| **`nafnet_sidd32`** | `nafnet_sidd_w32.onnx` | `17` | `pro` | Optional Pro Pack tiled high-ISO denoiser (triggers at ISO >= 1600) |
| **`bisenet_face_parse`** | `bisenet_face_parsing.onnx` | `13` | `pro` | Optional Pro Pack skin/eye/hair segmentation mask for portrait polish |
| **`mobilefacenet_arc`** | `w600k_mbf.onnx` | `13` | `pro` | Optional Pro Pack face identity embeddings for 1-click People albums |

### Custom Catalog Entry Schema

When adding your own model to `hub.catalog[custom_id]`, provide these keys so `list_status()`, `model_path()`, and `verify_model()` work uniformly:

```kirana
hub.catalog["my_model_id"] = {
    "filename": "my_model.onnx",
    "size_mb": 12,
    "tier": "custom",
    "desc": "Short human-readable description",
    "sha256": ""  # Optional 64-char hex digest
}
```

---

## Error Conditions

| Raised Message Pattern | Trigger | Side Effects |
| :--- | :--- | :--- |
| `ModelHub unknown model id: <id>` | `model_id` is not a key in `self.catalog`. | None. |
| `ModelHub: failed to compute SHA-256 for '<path>' (code <rc>)` | Native `konnx_sha256_file` returned `-1` or `-2`. | None. |
| `ModelHub: staged file missing for <id>` | `part_path` passed to `install_staged()` does not exist. | None. |
| `ModelHub: downloaded file is empty for <id>` | `part_path` has `file_size <= 0`. | `part_path` is deleted; `<dest>` untouched. |
| `ModelHub: SHA-256 mismatch for <id> (expected <want>, got <actual>)` | Staged file digest does not match resolved expected SHA-256. | `part_path` is deleted; `<dest>` untouched. |
| `ModelHub: download returned 0 bytes from <url>` | `download_file(url, part, 300000)` wrote `0` bytes. | `<dest>.part` is deleted; `<dest>` untouched. |

## Related Guides

- Practical download, staging, and offline bundle workflows in [Cache and Verify Models Offline](../how-to/cache-and-verify-models-offline.md).
- Runtime and session methods in [Session and Runtime API Reference](session-and-runtime-api.md).
