# How to Handle Dynamic Shapes, Batching, and Multi-I/O Graphs

Bind variable batch sizes and sequence lengths, feed multi-input encoders, fetch multiple outputs in a single forward pass, and avoid per-frame staging allocations.

Many production ONNX models export dynamic axes (such as `[batch, 3, 224, 224]` or `[batch, seq_len]`), accept multiple named inputs (`input_ids`, `attention_mask`), or emit multiple output heads (`score_8`, `bbox_8`, `kps_8`). This guide shows how `OnnxSession` manages shapes, staging buffers, and outputs safely across changing tensor dimensions.

## Variable Batch Sizes (`[N, C, H, W]`)

When a model exports a dynamic batch dimension, pass the current batch size in `bind_f32()` and allocate an output buffer large enough for `batch_size * features_per_item`:

```kirana
# kirana: language=en
from kirana.buffers import alloc, get as buf_get
from kiranaonnx import create_runtime

def embed_batch(sess, batch_tensor, batch_n: int, dim: int = 512):
    # Rebind with the current batch dimension (e.g. N=8 for full batches, N=3 for the tail batch)
    sess.bind_f32("image", [batch_n, 3, 224, 224], batch_tensor)

    # Allocate capacity for the expected batch output and validate actual length
    out_buf = sess.run_f32("image_embeddings", batch_n * dim)
    actual = sess.last_output_len()
    if actual != batch_n * dim:
        raise "Unexpected batch output size: " + str(actual)
    return out_buf
```

### How Staging Buffer Reuse Works Across Batch Changes

Inside `src/runtime.zig`, `Session.bindBytes()` tracks one staging buffer per input name:

- **Same byte length** (for example consecutive `[8, 3, 224, 224]` full batches): Copies directly into the existing allocation with zero `malloc`/`free` calls.
- **Changed byte length** (for example the final `[3, 3, 224, 224]` tail batch): Allocates the new buffer *before* freeing the previous one. If allocation fails under memory pressure, the previous staging buffer remains intact (no dangling pointer or double-free).
- **Avoid ping-pong resizing**: When streaming images into a GPU provider, keep full batches at a constant size (for example `N = 8`) so only the final partial batch triggers a resize, or pad the final batch to `N = 8` and slice the first `actual_items` rows from the output.

## Dynamic Sequence Lengths (`bind_i64`) and Multi-Input Graphs

`OnnxSession` stores bound inputs in a per-session table keyed by input name and **does not clear bound inputs after `run_f32()` or `run_multi_f32()`**.

This gives you two capabilities:

1. **Multi-input binding**: Call `bind_i64()` and/or `bind_f32()` once per graph input before calling `run_f32()` or `run_multi_f32()`.
2. **Updating one dynamic input while keeping static inputs bound**: A constant control tensor or mask bound once remains bound on subsequent runs until overwritten by the same input name.

```kirana
# kirana: language=en
from kirana.buffers import alloc, set as buf_set

def encode_variable_length_text(sess, token_ids: list, hidden_dim: int = 384):
    seq_len = token_ids.length()
    if seq_len == 0:
        raise "Token sequence must be non-empty"

    ids_buf = alloc("i64", seq_len)
    mask_buf = alloc("i64", seq_len)
    i = 0
    while i < seq_len:
        buf_set(ids_buf, i, token_ids[i])
        buf_set(mask_buf, i, 1)
        i = i + 1

    # Bind both graph inputs with the current dynamic sequence length
    sess.bind_i64("input_ids", [1, seq_len], ids_buf)
    sess.bind_i64("attention_mask", [1, seq_len], mask_buf)

    out = sess.run_f32("sentence_embedding", hidden_dim)
    return out
```

> [!WARNING]
> Because previously bound inputs stay attached to the session, if you switch from a model graph path or mistakenly bind a misspelled input name (`"images"` instead of `"image"`), that stray entry remains in `Session.inputs` for the lifetime of the session and will be passed to `OrtApi.Run`. Always match exact ONNX graph input names.

## Handling Dynamic Output Sizes Without Knowing the Upper Bound

`run_f32(output_name, max_floats)` requires you to supply an upper-bound capacity `max_floats` upfront and raises an error if the actual output exceeds `max_floats`.

When an output tensor has a truly dynamic element count (such as post-NMS detection boxes or variable-length token logits):

- **Option 1 — Over-provision `max_floats` and slice by `last_output_len()`**:

```kirana
# Allocate upper-bound capacity (e.g. up to 500 detections x 6 floats)
buf = sess.run_f32("detections", 500 * 6)
valid_floats = sess.last_output_len()
num_boxes = valid_floats // 6
```

- **Option 2 — Use `run_multi_f32(["detections"])` for automatic exact-size allocation**:

`run_multi_f32()` queries `konnx_session_output_len` for each output after `OrtApi.Run` and allocates each returned `f32` buffer to the exact runtime element count (including `0`-length outputs when zero detections occur):

```kirana
from kirana.buffers import length as buf_len

outs = sess.run_multi_f32(["detections"])
det_buf = outs[0]
print("Exact floats produced:", buf_len(det_buf))
```

## Single-Pass Multi-Output Inference (`run_multi_f32`)

For multi-head models such as `scrfd_2_5g` (classification scores, bounding boxes, and 5-point keypoints across strides 8, 16, and 32), request all needed outputs in one `run_multi_f32()` call so ONNX Runtime runs the shared backbone once:

```kirana
# kirana: language=en
from kirana.buffers import length as buf_len

def run_scrfd_all_strides(sess, frame_tensor):
    sess.bind_f32("input.1", [1, 3, 640, 640], frame_tensor)
    names = [
        "score_8", "score_16", "score_32",
        "bbox_8",  "bbox_16",  "bbox_32",
        "kps_8",   "kps_16",   "kps_32"
    ]
    outs = sess.run_multi_f32(names)
    # outs[i] corresponds directly to names[i] and is exact-sized
    i = 0
    while i < names.length():
        print(names[i], "-> floats:", buf_len(outs[i]))
        i = i + 1
    return outs
```

Notes on `run_multi_f32()`:
- All requested outputs must have ONNX dtype `FLOAT` (`1`). If any head emits `INT64` or `FLOAT16`, `run_multi_f32()` raises with the output index, name, and dtype code.
- Individual output names are joined with `,` across the C-ABI (`konnx_session_run_multi`), so output names must not contain literal commas.
- After `run_multi_f32()`, `sess.last_output_len()` and `sess.last_output_dtype()` reflect output index `0` (`names[0]`).

## Shape and Buffer Rules Summary

| Rule | Behavior in KiranaONNX |
| :--- | :--- |
| Rank range | `1` to `8` dimensions inclusive (`MAX_RANK = 8`). Rank `0` or `> 8` raises immediately in `set_shape()`. |
| Dimension values | Non-negative integers only (`>= 0`). Negative dimensions (such as `-1`) are rejected; always substitute the concrete runtime dimension before calling `bind_*`. |
| Zero-element inputs | `set_shape` accepts `0`, but `buildInputTensorsLocked` rejects `required_bytes == 0` with `BufferTooSmall` at inference time. |
| Undersized input buffers | `product(shape) * dtype_bytes` is checked with overflow protection against `data.len`. Undersized buffers fail cleanly instead of reading past memory. |
| Oversized input buffers | Allowed: if a reusable caller buffer is larger than `required_bytes`, native code wraps only the first `required_bytes` bytes when creating the `OrtValue`. |

## Related Guides

- See how input staging and `CreateTensorWithDataAsOrtValue` work internally in [Architecture and ORT Bridge](../topics/architecture-and-ort-bridge.md).
- Check full signatures and error conditions in [Session and Runtime API Reference](../reference/session-and-runtime-api.md).
