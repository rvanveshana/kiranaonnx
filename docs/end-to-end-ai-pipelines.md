# End-to-End Local AI Pipelines in KiranaLang

This guide demonstrates complete, runnable **KiranaLang** AI pipelines connecting **`KiranaIMG`** → **`KiranaONNX`** (`OnnxSession`) → **`KiranaVec`** → **`KiranaDB`**. Every tensor passes between engines through unboxed `kirana.buffers` memory with **zero Python overhead, zero cloud APIs, and deterministic cleanup**.

```mermaid
flowchart LR
    RAW["Camera RAW / JPEG"] --> IMG["KiranaIMG<br/>decode() + to_tensor_f32()"]
    IMG -->|Zero-Copy f32 NCHW| ONNX["KiranaONNX OnnxSession<br/>bind_f32() / bind_i64() -> run_f32()"]
    ONNX -->|f32 Embedding| VEC["KiranaVec<br/>VectorIndex (Top-K Cosine Search)"]
    ONNX -->|f32 33^3 LUT| LUT["KiranaIMG<br/>apply_lut3d() -> save_jpg()"]
    IMG --> DB["KiranaDB Async ORM<br/>SQLite WAL Persistence"]
    VEC --> DB
```

---

## 1. `OnnxSession` Method Reference

Before building pipelines, note the exact four-step inference contract on `OnnxSession` (`lib/kiranaonnx.krn`):

| Method | Signature | Role |
| :--- | :--- | :--- |
| **`set_shape`** | `sess.set_shape(name: str, shape: list) -> int` | Declares input tensor dimensions (e.g., `[1, 3, 224, 224]` or `[1, 77]`). Called automatically by `bind_f32()` and `bind_i64()`, or manually when updating shapes. |
| **`bind_f32`** | `sess.bind_f32(name: str, shape: list, f32_buf) -> int` | Sets shape and binds a contiguous `f32` `kirana.buffers` tensor (ONNX `FLOAT`, dtype `1`) to input `name`. |
| **`bind_i64`** | `sess.bind_i64(name: str, shape: list, i64_buf) -> int` | Sets shape and binds a contiguous `i64` `kirana.buffers` tensor (ONNX `INT64`, dtype `7`)—ideal for NLP token IDs and attention masks. |
| **`run_f32`** | `sess.run_f32(output_name: str, max_floats: int)` | Executes the ONNX graph on bound inputs and returns a newly allocated `f32` buffer holding up to `max_floats` output elements. Raises on failure. |
| **`last_output_len`** | `sess.last_output_len() -> int` | Returns the exact total element count produced by the most recent `run_f32()` call (handy for dynamic-output detectors like `scrfd_2_5g`). |
| **`close`** | `sess.close()` | Releases the native `OrtSession` and bound input buffers deterministically (idempotent). |

---

## 2. Pipeline 1: Local Visual Semantic Search (`KiranaIMG` + `KiranaONNX` + `KiranaVec` + `KiranaDB`)

This end-to-end pipeline ingests a folder of photos, extracts EXIF & perceptual hashes via **KiranaIMG**, computes 512-dimensional MobileCLIP-S2 visual embeddings via **KiranaONNX**, indexes them in **KiranaVec** for instant Top-K cosine similarity search, and persists every record + binary embedding into a WAL-mode **KiranaDB** SQLite database.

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

# 1. Define KiranaDB SQLite schema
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

            # B. Zero-copy 224x224 NCHW f32 tensor -> ONNX inference
            tensor = img.to_tensor_f32(224)
            sess.bind_f32("image", [1, 3, 224, 224], tensor)
            raw_emb = sess.run_f32("image_embeddings", 512)
            out_len = sess.last_output_len()
            if out_len != 512:
                print("Warning: unexpected embedding dim =", out_len)

            # C. L2-normalize and index in KiranaVec
            unit_emb = normalize_f32(raw_emb)
            vec_index.add(pid, unit_emb)
            indexed_vectors[pid] = unit_emb

            # D. Queue row for atomic KiranaDB bulk insert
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

        # Persist entire batch atomically inside SQLite WAL
        if rows_to_save.length() > 0:
            await db.objects(PhotoAsset).bulk_create(rows_to_save)
            print("Indexed", rows_to_save.length(), "photos on provider:", rt.provider())

        # E. Find Top-5 visually similar photos to the first image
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

Use `sess.bind_i64()` to feed tokenized `INT64` sequences (such as CLIP's `[1, 77]` token IDs) into `mobileclip_s2_text.onnx` and query the exact same `KiranaVec` `VectorIndex` built in Pipeline 1—enabling offline natural-language queries like *"golden sunset temple"* or *"bride smiling outdoors"*.

```kirana
from kirana.buffers import alloc, set as buf_set
from kiranaonnx import create_runtime, create_model_hub
from kiranavec import normalize_f32

def encode_text_query(rt, hub, token_ids: list, context_len: int = 77):
    # Pack integer token IDs into a contiguous i64 buffer padded with 0
    ids_buf = alloc("i64", context_len)
    i = 0
    lim = token_ids.length() if token_ids.length() < context_len else context_len
    while i < lim:
        buf_set(ids_buf, i, token_ids[i])
        i = i + 1

    text_sess = rt.load_session(hub.model_path("mobileclip_s2_text"))
    try:
        # Declare [1, 77] shape and bind i64 token buffer
        text_sess.bind_i64("text", [1, context_len], ids_buf)
        raw_text_vec = text_sess.run_f32("text_embeddings", 512)
        return normalize_f32(raw_text_vec)
    finally:
        text_sess.close()

# Example usage against an existing KiranaVec VectorIndex
# query_vec = encode_text_query(rt, hub, [49406, 2718, 4125, 11890, 49407])
# matches = vec_index.search(query_vec, 10, 0.22)
```

> [!TIP]
> For models with multiple inputs (such as BERT/BGE text encoders taking both `input_ids` and `attention_mask`), call `sess.bind_i64("input_ids", [1, seq_len], ids_buf)` and `sess.bind_i64("attention_mask", [1, seq_len], mask_buf)` before a single `sess.run_f32("last_hidden_state", max_floats)`.

---

## 4. Pipeline 3: Neural Adaptive 3D-LUT Color Grading (`KiranaONNX` → `KiranaIMG.apply_lut3d`)

Because `KiranaIMG.apply_lut3d()` expects a `33 × 33 × 33 × 3` contiguous `f32` buffer (`107,811` floats) in R-fastest order—the exact output format of **`adaint_3dlut`**—you can feed a neural network's predicted 3D-LUT straight back into KiranaIMG with zero format conversion:

```kirana
from kiranaimg import create_image_context
from kiranaonnx import create_runtime, create_model_hub

def neural_auto_grade(in_path: str, out_path: str, models_dir: str = "models"):
    hub = create_model_hub(models_dir)
    rt = create_runtime("", 4)
    img = create_image_context()
    sess = rt.load_session(hub.model_path("adaint_3dlut"))

    try:
        # 1. Fast low-res pass (256x256) to predict image-adaptive 33^3 3D-LUT
        img.decode(in_path, 512)
        tensor = img.to_tensor_f32(256)

        lut_floats = 33 * 33 * 33 * 3   # 107,811 f32 values (431,244 bytes)
        sess.bind_f32("input", [1, 3, 256, 256], tensor)
        lut_f32 = sess.run_f32("lut", lut_floats)

        if sess.last_output_len() < lut_floats:
            raise "Unexpected LUT size from adaint_3dlut: " + str(sess.last_output_len())

        # 2. Apply predicted 3D-LUT at full resolution via tetrahedral interpolation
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

## 5. Pipeline 4: Non-Blocking Async Inference Worker (`kirana.tasks`)

In interactive desktop apps, run model loading and batch inference on a dedicated background OS thread using `kirana.tasks` channels so the UI stays locked at 60 fps and users can cancel long scans instantaneously:

```kirana
from kirana.tasks import channel, send, receive, shared_int, shared_get, shared_set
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

### Best Practices for Session Lifecycles

1. **Load once, run thousands of times**: `rt.load_session()` parses the ONNX protobuf graph and runs `ORT_ENABLE_ALL` optimizations; hoist it outside loops and reuse the `OnnxSession` across every image.
2. **Always pair `close()` with `try / finally`**: Close every `OnnxSession` *before* closing its parent `OnnxRuntime` so GPU DirectML command queues and CPU arenas release cleanly in reverse ownership order.
3. **Check `last_output_len()` on dynamic models**: When running variable-count object or face detectors (`scrfd_2_5g`), allocate a safe `max_floats` ceiling in `run_f32(output_name, max_floats)` and read `sess.last_output_len()` to know the exact valid slice returned by ONNX Runtime.
