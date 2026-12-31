# End-to-End Local AI Pipelines in KiranaLang

This guide walks through runnable **KiranaLang** AI pipelines connecting **`KiranaIMG`** -> **`KiranaONNX`** (`OnnxSession`) -> **`KiranaVec`** -> **`KiranaDB`**. Tensors flow between engines as contiguous `kirana.buffers` allocations with **zero Python overhead, deterministic resource cleanup, and full dtype/bounds validation**.

```mermaid
flowchart LR
    RAW["Camera RAW / JPEG"] --> IMG["KiranaIMG<br/>decode() + to_tensor_f32()"]
    IMG -->|f32 NCHW Buffer| ONNX["KiranaONNX OnnxSession<br/>bind_f32() / bind_i64() -> run_f32() / run_multi_f32()"]
    ONNX -->|f32 Embedding| VEC["KiranaVec<br/>VectorIndex (Top-K Cosine Search)"]
    ONNX -->|f32 33^3 LUT| LUT["KiranaIMG<br/>apply_lut3d() -> save_jpg()"]
    IMG --> DB["KiranaDB Async ORM<br/>SQLite WAL Persistence"]
    VEC --> DB
```

---

## 1. `OnnxSession` Method Reference

Every inference pipeline uses these methods on `OnnxSession` (`lib/kiranaonnx.krn`):

| Method | Signature | Role & Validation |
| :--- | :--- | :--- |
| **`set_shape`** | `sess.set_shape(name: str, shape: list) -> int` | Declares input tensor dimensions (rank 1–8, non-negative ints). Raises on invalid shapes or closed sessions. |
| **`bind_f32`** | `sess.bind_f32(name: str, shape: list, f32_buf) -> int` | Sets shape and binds a contiguous `f32` `kirana.buffers` tensor (ONNX `FLOAT`, dtype `1`). Reuses staging buffers in place when byte lengths match. |
| **`bind_i64`** | `sess.bind_i64(name: str, shape: list, i64_buf) -> int` | Sets shape and binds a contiguous `i64` `kirana.buffers` tensor (ONNX `INT64`, dtype `7`) for token IDs and attention masks. |
| **`run_f32`** | `sess.run_f32(output_name: str, max_floats: int)` | Runs the ONNX graph and returns an `f32` buffer. Verifies output dtype is `f32` (`1`) and raises if `last_output_len() > max_floats` (no silent truncation). |
| **`run_multi_f32`** | `sess.run_multi_f32(output_names: list) -> list` | Executes **one** forward pass for multiple `f32` outputs and returns exact-sized `f32` buffers in order (ideal for multi-head detectors like `scrfd_2_5g`). |
| **`last_output_len`** | `sess.last_output_len() -> int` | Exact element count produced by the most recent inference call. |
| **`last_output_dtype`** | `sess.last_output_dtype() -> int` | ONNX `ONNXTensorElementDataType` code of the most recent output (`1` = `f32`, `7` = `i64`, `10` = `f16`, `16` = `bf16`). |
| **`close`** | `sess.close()` | Deterministically releases `OrtSession` and bound buffers (idempotent). |

---

## 2. Pipeline 1: Local Visual Semantic Search (`KiranaIMG` + `KiranaONNX` + `KiranaVec` + `KiranaDB`)

Ingests a folder of photos, computes 512-dimensional MobileCLIP-S2 visual embeddings locally on GPU/CPU, indexes unit vectors in **KiranaVec** for instant Top-K cosine similarity search, and persists metadata + binary embeddings in WAL-mode **KiranaDB**:

```kirana
# kirana: language=en
# semantic_photo_index.krn — End-to-End KiranaIMG -> KiranaONNX -> KiranaVec -> KiranaDB Pipeline.

from kirana.path import list_dir, path_join, extension
from kirana.time import now_ms
from kiranaimg import create_image_context
from kiranaonnx import create_runtime, create_model_hub
from kiranavec import create_vector_index, normalize_f32
from kiranadb import (
    open_db, define_model, TextField, IntField, FloatField, BlobField, DateTimeField
)

PhotoAsset = define_model("photo_assets", {
    "id":          TextField(primary_key=true),
    "path":        TextField(unique=true, index=true),
    "camera":      TextField(default=""),
    "iso":         IntField(default=0),
    "phash":       TextField(index=true, default=""),
    "sharpness":   FloatField(default=0.0),
    "embedding":   BlobField(nullable=true),
    "indexed_at":  DateTimeField(index=true, default=0)
})

def index_and_search_folder(folder: str, db_path: str, models_dir: str = "models"):
    db = await open_db(db_path)
    await db.auto_migrate([PhotoAsset])

    hub = create_model_hub(models_dir)
    rt = create_runtime("", 4)
    if not rt.available():
        await db.close()
        raise "ONNX Runtime not found: " + rt.last_error()

    model_file = hub.model_path("mobileclip_s2_image")
    sess = rt.load_session(model_file)
    img = create_image_context()
    vec_index = create_vector_index(512)

    rows_to_save = []
    indexed_vectors = {}

    try:
        entries = list_dir(folder)
        idx = 0
        for name in entries:
            ext = extension(name).lower()
            if ext != ".jpg" and ext != ".jpeg" and ext != ".png" and ext != ".cr3" and ext != ".nef" and ext != ".arw":
                continue

            fpath = path_join(folder, name)
            pid = "img_" + str(idx + 1)

            # A. Single-pass EXIF + shrink-on-load decode
            meta = img.probe_exif(fpath)
            img.decode(fpath, 640)
            phash = img.phash_hex()
            sharp = img.sharpness()

            # B. 224x224 NCHW f32 tensor -> ONNX inference (reuses input staging buffer!)
            tensor = img.to_tensor_f32(224)
            sess.bind_f32("image", [1, 3, 224, 224], tensor)
            raw_emb = sess.run_f32("image_embeddings", 512)

            # C. L2-normalize and index in KiranaVec
            unit_emb = normalize_f32(raw_emb)
            vec_index.add(pid, unit_emb)
            indexed_vectors[pid] = unit_emb

            # D. Stage row for atomic KiranaDB bulk insert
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

        # E. Top-5 visually similar photos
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

---

## 3. Pipeline 2: Multimodal Text-to-Image Search (`bind_i64`)

Use `sess.bind_i64()` to bind tokenized `INT64` sequences (such as CLIP's `[1, 77]` token IDs) into `mobileclip_s2_text.onnx` and query the same `KiranaVec` index offline:

```kirana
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

> [!TIP]
> For multi-input NLP encoders (BERT, BGE, E5) requiring both `input_ids` and `attention_mask`, call `sess.bind_i64("input_ids", [1, seq_len], ids_buf)` and `sess.bind_i64("attention_mask", [1, seq_len], mask_buf)` before calling `sess.run_f32(...)`.

---

## 4. Pipeline 3: Multi-Head Face Detection in One Pass (`run_multi_f32`)

Detectors like `scrfd_2_5g` expose multiple output tensors (classification scores, bounding boxes, and 5-point landmarks per stride). Use `run_multi_f32()` so ONNX Runtime runs the backbone **once** and returns exact-sized `f32` buffers for every head:

```kirana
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

---

## 5. Pipeline 4: Neural Adaptive 3D-LUT Color Grading (`KiranaONNX` -> `KiranaIMG.apply_lut3d`)

`adaint_3dlut` outputs a `33 × 33 × 33 × 3` contiguous `f32` buffer (`107,811` floats) in the exact R-fastest layout expected by `KiranaIMG.apply_lut3d()`:

```kirana
from kiranaimg import create_image_context
from kiranaonnx import create_runtime, create_model_hub

def neural_auto_grade(in_path: str, out_path: str, models_dir: str = "models"):
    hub = create_model_hub(models_dir)
    rt = create_runtime("", 4)
    img = create_image_context()
    sess = rt.load_session(hub.model_path("adaint_3dlut"))

    try:
        img.decode(in_path, 512)
        tensor = img.to_tensor_f32(256)

        lut_floats = 33 * 33 * 33 * 3   # 107,811 f32 values
        sess.bind_f32("input", [1, 3, 256, 256], tensor)
        lut_f32 = sess.run_f32("lut", lut_floats)

        if sess.last_output_len() != lut_floats:
            raise "Unexpected LUT size from adaint_3dlut: " + str(sess.last_output_len())

        img.decode(in_path, 0)
        img.apply_lut3d(lut_f32)
        img.save_jpg(out_path, 94)
        print("Exported neural-graded master:", out_path)
    finally:
        img.close()
        sess.close()
        rt.close()
```

---

## 6. Pipeline 5: Non-Blocking Background Inference Worker (`kirana.tasks`)

Offload batch embedding or face detection onto a dedicated OS thread with `kirana.tasks` so interactive `KiranaUI` screens remain at 60 fps and respond to cancellation instantly:

```kirana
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
                emb = sess.run_f32("image_embeddings", 512)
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

### Session Lifecycle Checklist
1. **Load once, run thousands of frames**: Keep `OnnxSession` outside tight loops; `bind_f32()` reuses its staging buffer in place when tensor byte sizes remain unchanged.
2. **Always pair `close()` with `try / finally`**: Close sessions before runtimes for clean GPU/CPU teardown (KiranaONNX also refcounts the underlying `Runtime` atomically as a safety net against out-of-order closes).
3. **Use `run_multi_f32()` for multi-head models**: Avoid executing the same neural backbone repeatedly for separate output heads.
