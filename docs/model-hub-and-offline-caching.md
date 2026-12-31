# ModelHub, Atomic Staging, SHA-256 Verification & Offline Caching

Bundling 120+ MB of neural network weights inside an installer slows down updates and wastes bandwidth for features a user may never enable. **`ModelHub`** (`lib/kiranaonnx/hub.krn`) gives **KiranaLang** apps a clean, poison-proof local model cache supporting both **on-demand verified downloads** and **100% air-gapped offline bundles**.

```mermaid
flowchart LR
    Catalog["default_catalog()<br/>5 Core (74 MB) + 3 Pro (43 MB)"] --> Hub["ModelHub(cache_dir)"]
    Hub --> Check{"Cached & Valid?"}
    Check -->|Yes| Sess["rt.load_session(dest)"]
    Check -->|No| Part["Stream Download -> dest.part<br/>(kirana.http.download_file)"]
    Part --> Verify{"Size > 0 &<br/>Native SHA-256 OK?"}
    Verify -->|Pass| Promote["Atomic Rename:<br/>dest.part -> dest"]
    Verify -->|Fail| Cleanup["Delete dest.part<br/>Raise Error (Cache Untouched)"]
    Promote --> Sess
```

---

## 1. Built-in Model Catalog (`default_catalog()`)

`default_catalog()` provides **8 curated ONNX models** organized into a lightweight **Core** tier (`74 MB`, 5 models) and an optional **Pro** tier (`43 MB`, 3 models). Each entry exposes `filename`, `size_mb`, `tier`, `desc`, and `sha256`:

| Model ID (`key`) | Filename | Size | Tier | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **`mobileclip_s2_image`** | `mobileclip_s2_image.onnx` | `38 MB` | `core` | Aspect-preserving visual embeddings for bursts, semantic search & smart albums |
| **`mobileclip_s2_text`** | `mobileclip_s2_text.onnx` | `26 MB` | `core` | Offline natural-language text encoder paired with MobileCLIP-S2 |
| **`scrfd_2_5g`** | `scrfd_2.5g.onnx` | `3 MB` | `core` | High-recall 50+ face detector for wide group and wedding shots |
| **`face_landmarker`** | `face_landmarker.onnx` | `4 MB` | `core` | ROI face landmarks for blink, smile, and front-gaze prominence scoring |
| **`adaint_3dlut`** | `adaint_3dlut.onnx` | `3 MB` | `core` | Image-adaptive 33×33×33 3D-LUT predictor for studio color grading |
| **`nafnet_sidd32`** | `nafnet_sidd_w32.onnx` | `17 MB` | `pro` | Optional Pro Pack tiled high-ISO denoiser (triggers at ISO >= 1600) |
| **`bisenet_face_parse`** | `bisenet_face_parsing.onnx` | `13 MB` | `pro` | Optional Pro Pack skin/eye/hair segmentation mask for portrait polish |
| **`mobilefacenet_arc`** | `w600k_mbf.onnx` | `13 MB` | `pro` | Optional Pro Pack face identity embeddings for 1-click People albums |

- **Core Tier Total**: `74 MB` (5 models)
- **Pro Tier Total**: `43 MB` (3 models)
- **Full Catalog Total**: `117 MB` (8 models)

---

## 2. `ModelHub` API Reference

Create a hub targeting any writable cache folder with `create_model_hub(cache_dir = "models", bridge_lib_path = "")`:

| Function / Method | Signature | Behavior |
| :--- | :--- | :--- |
| **`sha256_file`** | `sha256_file(path: str, bridge_lib_path: str = "") -> str` | Computes the lowercase 64-character SHA-256 hex digest in constant memory (64 KiB native streaming chunks via `konnx_sha256_file`). |
| **`model_path`** | `hub.model_path(model_id: str) -> str` | Resolves `<cache_dir>/<filename>` via `kirana.path.path_join`. Raises on unknown `model_id`. |
| **`is_installed`** | `hub.is_installed(model_id: str) -> bool` | Returns `true` only when the cached file exists **and** has `file_size > 0`. |
| **`verify_model`** | `hub.verify_model(model_id: str, expected_sha256: str = "") -> bool` | Checks non-empty presence and verifies the file's SHA-256 digest against `expected_sha256` (or the catalog entry's `"sha256"` field). |
| **`list_status`** | `hub.list_status() -> list` | Returns a list of dicts (`id`, `tier`, `size_mb`, `desc`, `installed`, `path`) for every catalog model. |
| **`ensure_downloaded`** | `hub.ensure_downloaded(model_id: str, url: str, expected_sha256: str = "") -> str` | Reuses a valid cached file (re-fetching if corrupt); otherwise streams `url` to `<dest>.part`, checks size & SHA-256, and atomically renames to `<dest>`. Deletes `.part` on any failure. |
| **`install_staged`** | `hub.install_staged(model_id: str, part_path: str, expected_sha256: str = "") -> str` | Validates an already-staged `.part` file (non-empty + optional SHA-256) and promotes it atomically into `cache_dir`, deleting `part_path` on error. |

---

## 3. Built-in Atomic Staging & SHA-256 Verification

You no longer need external shell tools (`certutil`, `sha256sum`, `shasum`) to verify downloaded weights. KiranaONNX ships a native Zig SHA-256 engine inside `kiranaonnx` that runs identically on Windows, Linux, and macOS with constant RAM.

### Pinning Checksums on the Catalog or Per Call

```kirana
from kiranaonnx import create_model_hub, sha256_file

hub = create_model_hub("models")

# Option A: Pin SHA-256 directly on your catalog entries at app startup
hub.catalog["adaint_3dlut"]["sha256"] = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

# Option B: Pass expected_sha256 explicitly on download
base_url = "https://models.example.com/kirana-v1/"
path = hub.ensure_downloaded(
    "adaint_3dlut",
    base_url + "adaint_3dlut.onnx",
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
)

print("Verified cached model:", path)
print("On-disk SHA-256:", sha256_file(path))
```

### Why `.part` Staging Prevents Cache Poisoning
- If a CDN returns an HTTP error page, drops a connection mid-stream, or delivers a corrupted file, **only `<dest>.part` is touched**.
- `ensure_downloaded()` detects zero-byte payloads or SHA-256 mismatches, **deletes `<dest>.part` immediately**, and raises a descriptive error—guaranteeing `<dest>` never contains partial or untrusted bytes.
- If an already-cached `<dest>` fails `expected_sha256` on a subsequent run (for instance after disk corruption or a model upgrade with a new hash), `ensure_downloaded()` removes the stale file and downloads a fresh verified copy automatically.

---

## 4. Registering Custom Organization Models

Because `hub.catalog` is a standard KiranaLang `dict`, you can register private or fine-tuned `.onnx` models alongside the built-in entries:

```kirana
hub = create_model_hub("models")
hub.catalog["dinov2_small_q"] = {
    "filename": "dinov2_small_q.onnx",
    "size_mb": 22,
    "tier": "custom",
    "desc": "Quantized DINOv2 ViT-S/14 visual similarity backbone",
    "sha256": "your_64_char_lowercase_sha256_here"
}

if not hub.verify_model("dinov2_small_q"):
    hub.ensure_downloaded("dinov2_small_q", "https://intranet.example.com/models/dinov2_small_q.onnx")
```

---

## 5. Air-Gapped & Offline Desktop App Bundling

Desktop applications deployed in photography studios, clinics, manufacturing floors, or offline laptops frequently run without internet access. Because `ModelHub` resolves cached files from `cache_dir` before making any network request, offline bundling requires zero special flags:

```text
MyStudioApp/
├── MyStudioApp.exe               # Compiled KiranaLang Native AOT binary
├── kiranaimg.dll                 # Native imaging engine
├── kiranaonnx.dll                # Native ONNX Runtime bridge + SHA-256 hasher
├── kiranadb.dll                  # Bundled SQLite WAL engine
├── bin/
│   ├── onnxruntime.dll           # Official Microsoft ORT DirectML build
│   └── DirectML.dll              # Windows DirectML runtime
└── assets/
    └── models/                   # Pre-populated offline ModelHub cache_dir
        ├── mobileclip_s2_image.onnx
        ├── mobileclip_s2_text.onnx
        ├── scrfd_2.5g.onnx
        ├── face_landmarker.onnx
        └── adaint_3dlut.onnx
```

### Offline Startup Preflight Check

```kirana
from kiranaonnx import create_model_hub, create_runtime

def verify_offline_bundle(models_dir: str = "assets/models") -> dict:
    hub = create_model_hub(models_dir)
    rt = create_runtime("bin/onnxruntime.dll", 4)
    ready_core = []
    missing_core = []

    for item in hub.list_status():
        if item["tier"] == "core":
            if item["installed"]:
                ready_core.append(item["id"])
            else:
                missing_core.append(item["id"])

    report = {
        "ort_available": rt.available(),
        "provider": rt.provider(),
        "ready_core": ready_core,
        "missing_core": missing_core,
        "offline_ready": rt.available() and missing_core.length() == 0
    }
    rt.close()
    return report
```

### Installer Best Practices
1. **Bundle the 5 `core` models (`74 MB`)** inside the base installer so first-run semantic search, face/blink detection, and 3D-LUT grading work immediately offline.
2. **Deliver the 3 `pro` models (`43 MB`)** as an optional on-demand pack downloaded into a user-writable cache (`%LOCALAPPDATA%/MyApp/models` on Windows, `~/.cache/myapp/models` on Linux/macOS)—never write runtime downloads into read-only `Program Files/`.
3. **Always pin SHA-256 digests** in your app manifest so `hub.ensure_downloaded()` and `hub.verify_model()` guarantee bit-exact model integrity across updates.
