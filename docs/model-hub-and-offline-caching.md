# ModelHub, Built-in Catalog & Offline Caching

Shipping 150 MB of neural network weights inside a desktop installer bloats downloads and slows updates. **KiranaONNX** includes **`ModelHub`** (`lib/kiranaonnx/hub.krn`), a declarative catalog and constant-memory streaming cache manager for **KiranaLang** applications—supporting both **on-demand downloads** and **100% air-gapped offline bundles**.

```mermaid
flowchart LR
    Catalog["default_catalog()<br/>5 Core (74 MB) + 3 Pro (43 MB)"] --> Hub["ModelHub(cache_dir)"]
    Hub --> Check{"is_installed(id)?"}
    Check -->|Yes| Verify["Verify SHA-256 / Load Directly"]
    Check -->|No| Stream["ensure_downloaded(id, url)<br/>kirana.http.download_file (Constant RAM)"]
    Stream --> Verify
    Verify --> Sess["rt.load_session(path)"]
```

---

## 1. Built-in Model Catalog (`default_catalog()`)

`default_catalog()` ships with **8 curated local vision, face, color, and embedding models** split into two tiers: **Core** (`74 MB` combined) for everyday desktop AI workflows and **Pro** (`43 MB` combined) for optional studio denoising, portrait segmentation, and identity clustering.

Every entry below is read directly from `lib/kiranaonnx/hub.krn`:

| Model ID (`key`) | Filename | Size | Tier | Purpose & Description |
| :--- | :--- | :---: | :---: | :--- |
| **`mobileclip_s2_image`** | `mobileclip_s2_image.onnx` | `38 MB` | `core` | Aspect-preserving visual embeddings for bursts, semantic search & smart albums |
| **`mobileclip_s2_text`** | `mobileclip_s2_text.onnx` | `26 MB` | `core` | Offline natural-language text encoder paired with MobileCLIP-S2 |
| **`scrfd_2_5g`** | `scrfd_2.5g.onnx` | `3 MB` | `core` | High-recall 50+ face detector for wide group and wedding shots |
| **`face_landmarker`** | `face_landmarker.onnx` | `4 MB` | `core` | ROI face landmarks for blink, smile, and front-gaze prominence scoring |
| **`adaint_3dlut`** | `adaint_3dlut.onnx` | `3 MB` | `core` | Image-adaptive 33×33×33 3D-LUT predictor for studio color grading |
| **`nafnet_sidd32`** | `nafnet_sidd_w32.onnx` | `17 MB` | `pro` | Optional Pro Pack tiled high-ISO denoiser (triggers at ISO >= 1600) |
| **`bisenet_face_parse`** | `bisenet_face_parsing.onnx` | `13 MB` | `pro` | Optional Pro Pack skin/eye/hair segmentation mask for portrait polish |
| **`mobilefacenet_arc`** | `w600k_mbf.onnx` | `13 MB` | `pro` | Optional Pro Pack face identity embeddings for 1-click People albums |

**Footprint Summary**:
- **Core Tier Total**: `74 MB` (5 models)
- **Pro Tier Total**: `43 MB` (3 models)
- **Full Catalog Total**: `117 MB` (8 models)

---

## 2. `ModelHub` API Walkthrough

Create a hub targeting any writable cache directory via `create_model_hub(cache_dir = "models")`:

| Method | Signature | Description |
| :--- | :--- | :--- |
| **`model_path`** | `hub.model_path(model_id: str) -> str` | Resolves `<cache_dir>/<filename>`. Raises `"ModelHub unknown model id: ..."` if `model_id` is not in `self.catalog`. |
| **`is_installed`** | `hub.is_installed(model_id: str) -> bool` | Returns `true` if the resolved `.onnx` file currently exists on disk. |
| **`list_status`** | `hub.list_status() -> list` | Returns a list of dicts—one per catalog model—each with keys `id`, `tier`, `size_mb`, `desc`, `installed`, and `path`. |
| **`ensure_downloaded`** | `hub.ensure_downloaded(model_id: str, url: str) -> str` | Returns immediately if already cached; otherwise creates `cache_dir` if missing and streams `url` directly to disk using `kirana.http.download_file(url, dest, 300000)` (5-minute timeout, constant memory). |

### Inspecting Local Cache & Downloading On-Demand

```kirana
from kiranaonnx import create_model_hub, default_catalog

hub = create_model_hub("models")

# Print a clean status table of all 8 cataloged models
for item in hub.list_status():
    state = "READY" if item["installed"] else "MISSING"
    print("[" + state + "]", item["id"], "(" + item["tier"] + ",", str(item["size_mb"]) + " MB) ->", item["path"])

# Download a model only if not already cached locally
base_url = "https://models.example.com/kirana-v1/"
if not hub.is_installed("adaint_3dlut"):
    path = hub.ensure_downloaded("adaint_3dlut", base_url + "adaint_3dlut.onnx")
    print("Downloaded AdaInt 3D-LUT model to:", path)
```

### Registering Custom Organization Models

Because `hub.catalog` is a standard KiranaLang `dict`, you can register private or fine-tuned `.onnx` models right alongside the built-in catalog:

```kirana
hub = create_model_hub("models")
hub.catalog["dinov2_small_q"] = {
    "filename": "dinov2_small_q.onnx",
    "size_mb": 22,
    "tier": "custom",
    "desc": "Quantized DINOv2 ViT-S/14 visual similarity backbone"
}
print("Custom model path:", hub.model_path("dinov2_small_q"))
```

---

## 3. SHA-256 Integrity Verification

`ModelHub.ensure_downloaded(model_id, url)` streams bytes directly to disk using constant RAM via `kirana.http.download_file()`, which prevents out-of-memory spikes even on 200+ MB model files. For production apps downloading weights over public networks, always verify the **SHA-256 digest** against a pinned manifest immediately after download and remove any corrupted or tampered file before calling `rt.load_session()`.

### Production SHA-256 Verification Helper in KiranaLang

```kirana
# kirana: language=en
# verified_hub.krn — Pinned SHA-256 verification wrapper around ModelHub.

from kirana.files import exists, remove
from kirana.process import run_cmd
from kiranaonnx import create_model_hub

EXPECTED_SHA256 = {
    "adaint_3dlut": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "scrfd_2_5g":   "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
}

def compute_file_sha256(path: str) -> str:
    # Try Linux/macOS sha256sum, then macOS shasum, then Windows certutil
    r = run_cmd(["sha256sum", path], 30000)
    if r["code"] == 0:
        parts = r["stdout"].strip().split(" ")
        if parts.length() > 0:
            return parts[0].lower()

    r = run_cmd(["shasum", "-a", "256", path], 30000)
    if r["code"] == 0:
        parts = r["stdout"].strip().split(" ")
        if parts.length() > 0:
            return parts[0].lower()

    r = run_cmd(["certutil", "-hashfile", path, "SHA256"], 30000)
    if r["code"] == 0:
        lines = r["stdout"].split("\n")
        if lines.length() >= 2:
            return lines[1].strip().replace(" ", "").lower()

    raise "Could not compute SHA-256 for " + path

def ensure_verified_model(hub, model_id: str, url: str) -> str:
    dest = hub.ensure_downloaded(model_id, url)
    if EXPECTED_SHA256.contains(model_id):
        expected = EXPECTED_SHA256[model_id].lower()
        actual = compute_file_sha256(dest)
        if actual != expected:
            # Quarantine/remove untrusted file immediately
            if exists(dest):
                remove(dest)
            raise "SHA-256 mismatch for " + model_id + " (expected " + expected + ", got " + actual + ")"
    return dest
```

> [!IMPORTANT]
> Never load an `.onnx` file into `rt.load_session()` after a failed checksum verification. Always delete the partial or mismatched file so the next call to `ensure_downloaded()` fetches a clean copy.

---

## 4. Air-Gapped & Offline Desktop App Bundling

KiranaLang Native AOT apps deployed in photography studios, hospitals, defense networks, or field laptops frequently run **100% offline**. Because `ModelHub` resolves files purely from `cache_dir` before touching the network, bundling offline models requires zero code changes:

### Recommended Desktop Bundle Directory Layout

```text
MyStudioApp/
├── MyStudioApp.exe               # Compiled KiranaLang Native AOT binary
├── kiranaimg.dll                 # ~528 KB native imaging engine
├── kiranaonnx.dll                # ~26 KB native ONNX Runtime bridge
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

### Packaging Tips for Installers (Inno Setup / MSIX / AppImage / DMG)
1. **Bundle the 5 `core` models (`74 MB`)** inside the base installer so users get instant semantic search, face/blink detection, and neural 3D-LUT color grading on first launch with zero internet access.
2. **Offer the 3 `pro` models (`43 MB`)** (`nafnet_sidd32`, `bisenet_face_parse`, `mobilefacenet_arc`) as an optional "Studio Pro Pack" downloaded on-demand into a user-writable app-data cache via `hub.ensure_downloaded(...)`—or shipped as a separate offline `.zip` archive for air-gapped teams.
3. **Never write downloaded models into `Program Files/`**: point `create_model_hub()` at `%LOCALAPPDATA%/MyApp/models` (Windows) or `~/.cache/myapp/models` (Linux/macOS) when downloading at runtime, and fall back to read-only `assets/models` for pre-bundled weights.
