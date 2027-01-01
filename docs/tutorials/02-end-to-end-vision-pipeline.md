# Tutorial 2: Build an End-to-End Offline Vision Pipeline

Combine KiranaIMG, KiranaONNX, KiranaVec, and KiranaDB to index local photos with MobileCLIP-S2 embeddings, run multi-head face detection, and apply neural 3D-LUT grading.

In this tutorial you will build three practical offline workflows that pass contiguous `kirana.buffers` tensors directly between KiranaLang ecosystem libraries without Python, NumPy, or cloud APIs:

1. **Semantic photo indexing and search**: Decode photos with `KiranaIMG`, generate 512-dim embeddings with `mobileclip_s2_image`, index unit vectors in `KiranaVec`, and persist metadata in `KiranaDB`.
2. **Text-to-image query encoding**: Bind `i64` token IDs to `mobileclip_s2_text` using `bind_i64()`.
3. **Single-pass multi-head face detection and neural 3D-LUT color grading**: Use `run_multi_f32()` with `scrfd_2_5g` and feed `adaint_3dlut` outputs directly into `KiranaIMG.apply_lut3d()`.

```mermaid
flowchart LR
    RAW["Camera RAW / JPEG"] --> IMG["KiranaIMG<br/>decode() + to_tensor_f32()"]
    IMG -->|"f32 NCHW buffer"| ONNX["KiranaONNX OnnxSession<br/>bind_f32 / bind_i64 -> run_f32 / run_multi_f32"]
    ONNX -->|"512-d f32 embedding"| VEC["KiranaVec<br/>VectorIndex (Top-K Cosine)"]
    ONNX -->|"33x33x33x3 f32 LUT"| LUT["KiranaIMG<br/>apply_lut3d() -> save_jpg()"]
    IMG --> DB["KiranaDB<br/>SQLite WAL Persistence"]
    VEC --> DB
```

## Prerequisites

- Native libraries built or installed for `kiranaonnx`, `kiranaimg`, `kiranavec`, and `kiranadb`.
- Microsoft ONNX Runtime (`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`) available on a discovery path or via `ONNXRUNTIME_LIB`.
- Cached `.onnx` files under `models/` (`mobileclip_s2_image.onnx`, `mobileclip_s2_text.onnx`, `scrfd_2.5g.onnx`, `adaint_3dlut.onnx`). See [Cache and Verify Models Offline](../how-to/cache-and-verify-models-offline.md) to stage and verify them with SHA-256.

## Part 1: Offline Semantic Photo Indexer (`KiranaIMG` + `KiranaONNX` + `KiranaVec` + `KiranaDB`)

Create `semantic_photo_index.krn`. Notice that `OnnxRuntime`, `OnnxSession`, and `KiranaIMG`'s image context are created once outside the file loop and closed inside a single `finally` block:

```kirana
# kirana: language=en
from kirana.path import list_dir, path_join, extension
from kirana.time import now_ms
from kiranaimg import create_image_context
from kiranaonnx import create_runtime, create_model_hub
from kiranavec import create_vector_index, normalize_f32
from kiranadb import (
    open_db, define_model, TextField, IntField, FloatField, BlobField, DateTimeField
)

PhotoAsset = define_model("photo_assets", {
    "id":         TextField(primary_key=true),
    "path":       TextField(unique=true, index=true),
    "camera":     TextField(default=""),
    "iso":        IntField(default=0),
    "phash":      TextField(index=true, default=""),
    "sharpness":  FloatField(default=0.0),
    "embedding":  BlobField(nullable=true),
    "indexed_at": DateTimeField(index=true, default=0)
})

def index_and_search_folder(folder: str, db_path: str, models_dir: str = "models"):
    db = await open_db(db_path)
    await db.auto_migrate([PhotoAsset])

    hub = create_model_hub(models_dir)
    if not hub.is_installed("mobileclip_s2_image"):
        await db.close()
        raise "Missing model: " + hub.model_path("mobileclip_s2_image")

    rt = create_runtime("", 4)
    if not rt.available():
        await db.close()
        raise "ONNX Runtime not found: " + rt.last_error()

    sess = rt.load_session(hub.model_path("mobileclip_s2_image"))
    img = create_image_context()
    vec_index = create_vector_index(512)

    rows_to_save = []
    indexed_vectors = {}

    try:
        entries = list_dir(folder)
        idx = 0
        for name in entries:
            ext = extension(name).lower()
            if (
                ext != ".jpg" and ext != ".jpeg" and ext != ".png"
                and ext != ".cr3" and ext != ".nef" and ext != ".arw"
            ):
                continue

            fpath = path_join(folder, name)
            pid = "img_" + str(idx + 1)

            # 1. Extract EXIF metadata and shrink-on-load decode
            meta = img.probe_exif(fpath)
            img.decode(fpath, 640)
            phash = img.phash_hex()
            sharp = img.sharpness()

            # 2. Convert to [1, 3, 224, 224] f32 NCHW tensor and run inference
            tensor = img.to_tensor_f32(224)
            sess.bind_f32("image", [1, 3, 224, 224], tensor)
            raw_emb = sess.run_f32("image_embeddings", 512)

            # 3. L2-normalize and insert into KiranaVec
            unit_emb = normalize_f32(raw_emb)
            vec_index.add(pid, unit_emb)
            indexed_vectors[pid] = unit_emb

            # 4. Stage row for bulk SQLite WAL write
            rows_to_save.append({
                "id": pid,
                "path": fpath,
                "camera": meta["model"] if meta.contains("model") else "",
                "iso": meta["iso"] if meta.contains("iso") else 0,
                "phash": phash,
                "sharpness": sharp,
                "embedding": unit_emb,
                "indexed_at": now_ms()
            })
            idx = idx + 1

        if rows_to_save.length() > 0:
            await db.objects(PhotoAsset).bulk_create(rows_to_save)
            print("Indexed", rows_to_save.length(), "photos on provider:", rt.provider())

        # 5. Query Top-5 visually similar photos
        if rows_to_save.length() > 1:
            query_id = rows_to_save[0]["id"]
            hits = vec_index.search(indexed_vectors[query_id], 5, 0.25)
            print("Top visual matches for", query_id + ":")
            for h in hits:
                rec = await db.objects(PhotoAsset).filter("id", "=", h["id"]).first()
                if rec != none:
                    print("  score=", h["score"], "|", rec.get("path"), "| sharp=", rec.get("sharpness"))
    finally:
        img.close()
        sess.close()
        rt.close()
        await db.close()
```

Example output on a 250-photo shoot folder:

```text
Indexed 250 photos on provider: DirectML
Top visual matches for img_1:
  score= 0.999999 | photos/DSC01001.JPG | sharp= 412.6
  score= 0.941284 | photos/DSC01002.JPG | sharp= 438.1
  score= 0.887410 | photos/DSC01004.JPG | sharp= 390.4
```

## Part 2: Add Offline Natural-Language Text Queries (`bind_i64`)

Once images are indexed in `KiranaVec`, encode text queries with `mobileclip_s2_text.onnx` using `bind_i64()` to bind an `INT64` `[1, 77]` token buffer:

```kirana
# kirana: language=en
from kirana.buffers import alloc, set as buf_set
from kiranavec import normalize_f32

def encode_text_query(rt, hub, token_ids: list, context_len: int = 77):
    ids_buf = alloc("i64", context_len)
    i = 0
    lim = token_ids.length() if token_ids.length() < context_len else context_len
    while i < lim:
        buf_set(ids_buf, i, token_ids[i])
        i = i + 1

    text_sess = rt.load_session(hub.model_path("mobileclip_s2_text"))
    try:
        text_sess.bind_i64("text", [1, context_len], ids_buf)
        raw_text_vec = text_sess.run_f32("text_embeddings", 512)
        return normalize_f32(raw_text_vec)
    finally:
        text_sess.close()
```

Feed the returned normalized 512-dim vector straight into `vec_index.search(text_vec, 10, 0.20)` to retrieve matching photos completely offline.

## Part 3: Single-Pass Multi-Head Face Detection (`run_multi_f32`)

Detectors such as `scrfd_2_5g` expose multiple output tensors (classification scores, bounding boxes, and 5-point landmarks per feature stride). Calling `run_f32()` three separate times would execute the convolutional backbone three times. Use `run_multi_f32()` so ONNX Runtime runs the graph once and returns exact-sized `f32` buffers in the requested order:

```kirana
# kirana: language=en
from kirana.buffers import length as buf_len
from kiranaimg import create_image_context
from kiranaonnx import create_runtime, create_model_hub

def detect_faces_single_pass(image_path: str, models_dir: str = "models"):
    hub = create_model_hub(models_dir)
    rt = create_runtime("", 4)
    img = create_image_context()
    sess = rt.load_session(hub.model_path("scrfd_2_5g"))
    try:
        img.decode(image_path, 640)
        tensor = img.to_tensor_f32(640)
        sess.bind_f32("input.1", [1, 3, 640, 640], tensor)

        # Single forward pass fetches all 3 stride-8 output heads
        heads = sess.run_multi_f32(["score_8", "bbox_8", "kps_8"])
        print("Scores:", buf_len(heads[0]), "| Boxes:", buf_len(heads[1]), "| Keypoints:", buf_len(heads[2]))
        return heads
    finally:
        img.close()
        sess.close()
        rt.close()
```

## Part 4: Neural Adaptive 3D-LUT Color Grading (`adaint_3dlut`)

`adaint_3dlut` (`3 MB`) predicts a `33 x 33 x 33 x 3` contiguous `f32` 3D lookup table (`107,811` floats) directly in the layout expected by `KiranaIMG.apply_lut3d()`:

```kirana
# kirana: language=en
from kiranaimg import create_image_context
from kiranaonnx import create_runtime, create_model_hub

def neural_auto_grade(in_path: str, out_path: str, models_dir: str = "models"):
    hub = create_model_hub(models_dir)
    rt = create_runtime("", 4)
    img = create_image_context()
    sess = rt.load_session(hub.model_path("adaint_3dlut"))
    try:
        # 1. Predict 3D-LUT from a fast 256x256 preview tensor
        img.decode(in_path, 512)
        tensor = img.to_tensor_f32(256)

        lut_floats = 33 * 33 * 33 * 3   # 107,811 f32 values
        sess.bind_f32("input", [1, 3, 256, 256], tensor)
        lut_f32 = sess.run_f32("lut", lut_floats)

        if sess.last_output_len() != lut_floats:
            raise "Unexpected LUT size from adaint_3dlut: " + str(sess.last_output_len())

        # 2. Decode full-resolution master and apply predicted 3D-LUT
        img.decode(in_path, 0)
        img.apply_lut3d(lut_f32)
        img.save_jpg(out_path, 94)
        print("Exported neural-graded master:", out_path)
    finally:
        img.close()
        sess.close()
        rt.close()
```

## Part 5: Keep Desktop UIs Responsive with `kirana.tasks`

For interactive `KiranaUI` applications, move batch inference into a background OS thread using `kirana.tasks` with a lower `intra_threads` budget (such as `2`) and check a shared cancellation flag between frames:

```kirana
# kirana: language=en
from kirana.tasks import send, shared_get
from kirana.json import encode as json_encode
from kiranaimg import create_image_context
from kiranaonnx import create_runtime

def ai_embed_worker(paths: list, model_path: str, progress_ch, cancel_flag) -> int:
    rt = create_runtime("", 2)
    if not rt.available():
        send(progress_ch, json_encode({"kind": "error", "msg": rt.last_error()}))
        rt.close()
        return 0

    sess = rt.load_session(model_path)
    img = create_image_context()
    done = 0

    try:
        total = paths.length()
        for p in paths:
            if shared_get(cancel_flag) != 0:
                break
            try:
                img.decode(p, 480)
                tensor = img.to_tensor_f32(224)
                sess.bind_f32("image", [1, 3, 224, 224], tensor)
                _ = sess.run_f32("image_embeddings", 512)
                done = done + 1
                send(progress_ch, json_encode({
                    "kind": "progress",
                    "path": p,
                    "done": done,
                    "total": total,
                    "dims": sess.last_output_len()
                }))
            except err:
                send(progress_ch, json_encode({"kind": "skip", "path": p, "err": str(err)}))
    finally:
        img.close()
        sess.close()
        rt.close()
        send(progress_ch, json_encode({"kind": "done", "processed": done}))
    return done
```

## Next Steps

- Learn how to package models for air-gapped machines in [Cache and Verify Models Offline](../how-to/cache-and-verify-models-offline.md).
- Batch multiple images per GPU dispatch in [Handle Dynamic Shapes and Batching](../how-to/handle-dynamic-shapes-and-batching.md).
- Compare GPU vs CPU execution trade-offs in [Execution Provider Trade-offs](../topics/execution-provider-tradeoffs.md).
