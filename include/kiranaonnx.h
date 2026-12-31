#ifndef KIRANAONNX_H
#define KIRANAONNX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* konnx_version(void);

/* Runtime Initialization (auto-loads onnxruntime.dll/.so/.dylib and probes DirectML/CUDA/CoreML/CPU) */
void*       konnx_runtime_create(const char* ort_lib_path, int64_t intra_threads, int64_t flags);
void        konnx_runtime_destroy(void* rt);
int64_t     konnx_runtime_available(void* rt);
const char* konnx_runtime_provider(void* rt);
const char* konnx_runtime_last_error(void* rt);

/* Model Session & Validated Tensor Binding */
void*       konnx_session_load(void* rt, const char* model_path);
void        konnx_session_destroy(void* sess);
int64_t     konnx_session_set_input_shape(void* sess, const char* name, const char* shape_csv);
int64_t     konnx_session_bind_f32(void* sess, const char* name, const uint8_t* f32_bytes, size_t byte_len);
int64_t     konnx_session_bind_i64(void* sess, const char* name, const uint8_t* i64_bytes, size_t byte_len);

/* Single-Output & Multi-Output Inference */
int64_t     konnx_session_run(void* sess, const char* output_name, uint8_t* out_bytes, size_t byte_len);
int64_t     konnx_session_last_output_len(void* sess);
int64_t     konnx_session_last_output_dtype(void* sess);
int64_t     konnx_session_run_multi(void* sess, const char* output_names_csv);
int64_t     konnx_session_output_len(void* sess, int64_t index, int64_t unused);
int64_t     konnx_session_output_dtype(void* sess, int64_t index, int64_t unused);
int64_t     konnx_session_read_output(void* sess, int64_t index, uint8_t* out_bytes, size_t byte_len);

/* Constant-Memory Streaming SHA-256 Digest Helper (writes 64 ASCII lowercase hex chars) */
int64_t     konnx_sha256_file(void* reserved, const char* file_path, uint8_t* out_hex, size_t byte_len);

#ifdef __cplusplus
}
#endif

#endif /* KIRANAONNX_H */
