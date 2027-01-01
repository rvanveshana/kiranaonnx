# How to Cache and Verify ONNX Models Offline with ModelHub

Download ONNX weights atomically via `.part` staging, enforce constant-memory SHA-256 verification, ship air-gapped desktop bundles, and report download progress cleanly.

`ModelHub` (`lib/kiranaonnx/hub.krn`) manages a local directory of `.onnx` models backed by `default_catalog()` (5 Core models = 74 MB; 3 Pro models = 43 MB) plus any custom models you register. All SHA-256 hashing runs inside the native Zig bridge (`konnx_sha256_file`) in fixed 64 KiB chunks with zero external shell processes.

```mermaid
flowchart LR
    Catalog["default_catalog()<br/>+ Custom Entries"] --> Hub["ModelHub(cache_dir)"]
    Hub --> Cached{"Cached & Valid?"}
    Cached -->|Yes| Ready["Return dest (Zero Network)"]
    Cached -->|No| Stage["Stream to dest.part<br/>(download_file 300s timeout)"]
    Stage --> Check{"Size > 0 &<br/>Native SHA-256 Match?"}
    Check -->|Pass| Promote["Atomic Rename:<br/>dest.part -> dest"]
    Check -->|Fail| Clean["Remove dest.part<br/>Raise Error"]
    Promote --> Ready
```

## Pin SHA-256 Checksums Before Downloading

Never rely on unverified downloads in production. Pin each model's 64-character SHA-256 hex digest either on `hub.catalog[model_id]["sha256"]` at startup or per call via `expected_sha256`. Uppercase hex strings and surrounding whitespace are normalized automatically.

Generate a digest for a newly exported model file with `sha256_file()`:

```kirana
# kirana: language=en
from kiranaonnx import sha256_file

digest = sha256_file("exports/adaint_3dlut.onnx")
print("Pinned SHA-256:", digest)
```

Then enforce that digest with `ensure_downloaded()`:

```kirana
# kirana: language=en
from kiranaonnx import create_model_hub

hub = create_model_hub("models")

# Option A: Pin on the catalog dictionary once at startup
hub.catalog["adaint_3dlut"]["sha256"] = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
path_a = hub.ensure_downloaded(
    "adaint_3dlut",
    "https://models.example.com/v1/adaint_3dlut.onnx"
)

# Option B: Override per call (takes precedence over catalog["sha256"])
path_b = hub.ensure_downloaded(
    "scrfd_2_5g",
    "https://models.example.com/v1/scrfd_2.5g.onnx",
    "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
)
```

### How `.part` Staging Prevents Cache Poisoning

- `ensure_downloaded()` first checks `<dest>`. If the file exists, has size `> 0`, and matches the resolved SHA-256 digest, it returns `<dest>` immediately with zero network traffic.
- If `<dest>` exists on disk but is empty or fails checksum verification (for example after disk corruption or after you ship a new model version with a new digest), `ensure_downloaded()` removes the stale `<dest>` and re-downloads cleanly.
- Downloads always stream into `<dest>.part` (5-minute timeout: `300000` ms). Only after `install_staged()` confirms `file_size > 0` and matching SHA-256 does it rename `<dest>.part` to `<dest>`.
- Any network error, zero-byte response, or checksum mismatch deletes `<dest>.part` immediately and leaves `<dest>` untouched.

## Register Custom or Private Organization Models

`hub.catalog` is a normal KiranaLang `dict` copied fresh per `ModelHub` instance. Add your own models at startup without modifying `kiranaonnx`:

```kirana
# kirana: language=en
from kiranaonnx import create_model_hub

hub = create_model_hub("models")
hub.catalog["dinov2_small_q"] = {
    "filename": "dinov2_small_q.onnx",
    "size_mb": 22,
    "tier": "custom",
    "desc": "Quantized DINOv2 ViT-S/14 visual similarity backbone",
    "sha256": "YOUR_64_CHAR_LOWERCASE_SHA256"
}

if not hub.verify_model("dinov2_small_q"):
    hub.ensure_downloaded(
        "dinov2_small_q",
        "https://intranet.example.com/models/dinov2_small_q.onnx"
    )
```

## Report Progress or Use Custom Transports with `install_staged()`

`ensure_downloaded()` uses `kirana.http.download_file(url, part, 300000)` directly and does not take a per-chunk callback. When you need UI progress reporting, authenticated enterprise mirrors, or USB/LAN offline imports, there are two clean patterns:

### Pattern A: Multi-Model Progress Channel on a Background Worker

Download a pack of models on a `kirana.tasks` worker and emit per-model progress events before and after each `ensure_downloaded()` call:

```kirana
# kirana: language=en
from kirana.tasks import send
from kirana.json import encode as json_encode
from kiranaonnx import create_model_hub

def download_pack_worker(cache_dir: str, manifest: list, progress_ch) -> int:
    hub = create_model_hub(cache_dir)
    total = manifest.length()
    done = 0
    for item in manifest:
        mid = item["id"]
        send(progress_ch, json_encode({
            "kind": "starting",
            "id": mid,
            "done": done,
            "total": total
        }))
        try:
            dest = hub.ensure_downloaded(mid, item["url"], item["sha256"])
            done = done + 1
            send(progress_ch, json_encode({
                "kind": "installed",
                "id": mid,
                "path": dest,
                "done": done,
                "total": total
            }))
        except err:
            send(progress_ch, json_encode({
                "kind": "error",
                "id": mid,
                "msg": str(err)
            }))
            return done
    send(progress_ch, json_encode({"kind": "complete", "done": done, "total": total}))
    return done
```

### Pattern B: Stage Files Yourself and Promote with `install_staged()`

If you fetch a model with custom HTTP headers, a resumable downloader, or an offline USB archive, write the bytes into a temporary `.part` file and call `hub.install_staged(model_id, part_path, expected_sha256)`:

```kirana
# kirana: language=en
from kiranaonnx import create_model_hub

hub = create_model_hub("models")
part_path = hub.model_path("adaint_3dlut") + ".part"

# After writing bytes into part_path via your custom transport:
dest = hub.install_staged(
    "adaint_3dlut",
    part_path,
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
)
print("Verified and installed at:", dest)
```

> [!WARNING]
> `install_staged()` deletes `part_path` automatically if verification fails. Never pass an original archive or read-only media file directly as `part_path`; always copy or stream to a temporary `.part` path first.

## Ship Air-Gapped Desktop Bundles

Because `ModelHub` never performs network I/O unless `ensure_downloaded()` finds a missing or invalid file, air-gapped deployments work with zero special flags.

Recommended directory layout for a standalone KiranaLang desktop application:

```text
MyStudioApp/
├── MyStudioApp.exe               # Compiled KiranaLang Native AOT binary
├── kiranaonnx.dll                # Native ONNX Runtime bridge + SHA-256 hasher
├── bin/
│   ├── onnxruntime.dll           # Official Microsoft ORT DirectML build
│   └── DirectML.dll              # Windows DirectML runtime
└── assets/
    └── models/                   # Pre-populated read-only Core cache_dir (74 MB)
        ├── mobileclip_s2_image.onnx
        ├── mobileclip_s2_text.onnx
        ├── scrfd_2.5g.onnx
        ├── face_landmarker.onnx
        └── adaint_3dlut.onnx
```

Run an offline startup preflight check using `list_status()` and `verify_model()`:

```kirana
# kirana: language=en
from kiranaonnx import create_model_hub, create_runtime

def verify_offline_bundle(models_dir: str, pinned_hashes: dict) -> dict:
    hub = create_model_hub(models_dir)
    for mid in pinned_hashes.keys():
        if hub.catalog.contains(mid):
            hub.catalog[mid]["sha256"] = pinned_hashes[mid]

    rt = create_runtime("bin/onnxruntime.dll", 4)
    ready_core = []
    invalid_core = []

    for item in hub.list_status():
        if item["tier"] == "core":
            if hub.verify_model(item["id"]):
                ready_core.append(item["id"])
            else:
                invalid_core.append(item["id"])

    report = {
        "ort_available": rt.available(),
        "provider": rt.provider(),
        "ready_core": ready_core,
        "invalid_core": invalid_core,
        "offline_ready": rt.available() and invalid_core.length() == 0
    }
    rt.close()
    return report
```

### Installer Split Strategy

- **Base installer (`assets/models/`, read-only)**: Bundle the 5 `core` models (`74 MB`) so semantic search, face/landmark scoring, and 3D-LUT grading run immediately offline.
- **User-writable cache (`%LOCALAPPDATA%/MyApp/models` or `~/.cache/myapp/models`)**: Download the 3 optional `pro` models (`43 MB`) on demand—never attempt to write downloaded `.part` files into read-only `Program Files/` or `/usr/share/`.

## Related Guides

- See every `ModelHub` method and all 8 catalog entries in [ModelHub API Reference](../reference/model-hub-api.md).
- Read how `konnx_sha256_file` hashes files in constant RAM in [Architecture and ORT Bridge](../topics/architecture-and-ort-bridge.md).
