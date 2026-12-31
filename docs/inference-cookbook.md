# Local GPU/CPU Inference & ModelHub Guide

**KiranaONNX** lets **KiranaLang** desktop, CLI, and server programs run local ONNX neural networks at full hardware speed — using **DirectML (Windows GPU)**, **CUDA**, **CoreML**, or **CPU** — with zero-copy `kirana.buffers` tensor exchange and a built-in `ModelHub` downloader.

```mermaid
flowchart LR
    Hub["ModelHub (Local Cache + SHA256)"] --> Sess["OnnxSession"]
    Img["KiranaIMG to_tensor_f32()"] --> Sess
    Sess --> EP["Execution Provider (DirectML / CUDA / CoreML / CPU)"]
    EP --> Out["Contiguous f32 Embedding / Logits -> KiranaVec"]
```

## 1. Loading & Caching Models with `ModelHub`

```kirana
from kiranaonnx import create_model_hub

hub = create_model_hub("models")
model_path = hub.ensure("clip_vit_b32_visual")
print("Ready model:", model_path)
```

## 2. Running Zero-Copy Image Inference in KiranaLang

```kirana
from kiranaimg import create_image_context
from kiranaonnx import create_session

# Prepare 224x224 NCHW f32 tensor directly from a photo
img = create_image_context()
img.decode("hampi_original.jpg", 640)
tensor = img.to_tensor_f32(224)
img.close()

# Run inference on GPU (DirectML) with automatic CPU fallback
sess = create_session("models/clip_vit_b32_visual.onnx", "directml")
vec = sess.run_f32("pixel_values", tensor, [1, 3, 224, 224])
print("Embedding dimensions:", vec.length())
sess.close()
```

## Execution Providers

| Provider Name | Target Hardware | Notes |
| :--- | :--- | :--- |
| `"directml"` | Windows AMD / Intel / NVIDIA GPUs | Zero CUDA install required on Windows |
| `"cuda"` | NVIDIA GPUs (Linux / Windows) | High-throughput batch inference |
| `"coreml"` | Apple Silicon (macOS) | Hardware Neural Engine acceleration |
| `"cpu"` | Universal x86_64 / ARM64 | Automatic fallback if GPU provider unavailable |

> [!TIP]
> Pair `KiranaONNX` with **[KiranaVec](https://rvanveshana.github.io/kiranavec/)** to index and search thousands of local image or text embeddings in pure KiranaLang with zero external vector database servers.
