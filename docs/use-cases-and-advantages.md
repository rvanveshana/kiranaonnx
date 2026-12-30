# KiranaONNX Use Cases & Advantages

## Key Advantages

1. **100% Local Privacy (Zero Cloud API Costs)**: All vision, embedding, and portrait models execute locally on the user's GPU or CPU—images and documents never leave the machine.
2. **Hardware-Vendor Agnostic GPU Speed**: DirectML unlocks GPU acceleration across NVIDIA, AMD, and Intel integrated GPUs on Windows without requiring a 2 GB CUDA toolkit.
3. **Tiny Installer Footprint**: Ship a ~26 KB native bridge + optional on-demand model downloads via `ModelHub` instead of multi-gigabyte PyInstaller/PyTorch bundles.
4. **Native AOT Speed**: Zero GIL contention when combining background `async` inference threads with 60fps `KiranaUI` rendering.

## Ideal Use Cases

- **Semantic Photo & Document Search**: Run DINOv2, MobileCLIP, or BGE-small text/image encoders locally and index embeddings in `KiranaVec`.
- **Face Detection, Eye-Blink & Portrait Analysis**: Run SCRFD / FaceLandmarker / BiSeNet models during high-throughput photo ingestion.
- **Neural Color Grading & Denoising**: Execute lightweight AdaInt 3D-LUT or NAFNet models natively inside desktop creative tools.
