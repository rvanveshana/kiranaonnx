#ifndef KIRANAONNX_H
#define KIRANAONNX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* konnx_version(void);

/* Runtime Initialization (auto-loads onnxruntime.dll/.so/.dylib and probes DirectML/CUDA/CPU) */
void*       konnx_runtime_create(const char* ort_lib_path, int64_t intra_threads, int64_t flags);
void        konnx_runtime_destroy(void* rt);
int64_t     konnx_runtime_available(void* rt);
const char* konnx_runtime_provider(void* rt);
const char* konnx_runtime_last_error(void* rt);

/* Model Session & Zero-Copy Tensor Binding */
void*       konnx_session_load(void* rt, const char* model_path);
void        konnx_session_destroy(void* sess);
int64_t     konnx_session_set_input_shape(void* sess, const char* name, const char* shape_csv);
int64_t     konnx_session_bind_f32(void* sess, const char* name, const uint8_t* f32_bytes, size_t byte_len);
int64_t     konnx_session_bind_i64(void* sess, const char* name, const uint8_t* i64_bytes, size_t byte_len);
int64_t     konnx_session_run(void* sess, const char* output_name, uint8_t* out_f32_bytes, size_t byte_len);
int64_t     konnx_session_last_output_len(void* sess);

#ifdef __cplusplus
}
#endif

#endif /* KIRANAONNX_H */
