#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef _WIN32
#define ANN_PLUGIN_EXPORT __declspec(dllexport)
#else
#define ANN_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ANN_PLUGIN_ABI_VERSION_V1 1U

typedef void* ann_index_handle_v1;

typedef enum ann_status_code_v1 {
  ANN_STATUS_OK_V1 = 0,
  ANN_STATUS_INVALID_ARGUMENT_V1 = 1,
  ANN_STATUS_NOT_FOUND_V1 = 2,
  ANN_STATUS_ALREADY_EXISTS_V1 = 3,
  ANN_STATUS_UNSUPPORTED_V1 = 4,
  ANN_STATUS_FAILED_PRECONDITION_V1 = 5,
  ANN_STATUS_RESOURCE_EXHAUSTED_V1 = 6,
  ANN_STATUS_IO_ERROR_V1 = 7,
  ANN_STATUS_BACKEND_ERROR_V1 = 8,
  ANN_STATUS_INTERNAL_V1 = 9
} ann_status_code_v1;

typedef enum ann_metric_v1 {
  ANN_METRIC_L2_SQUARED_V1 = 0,
  ANN_METRIC_COSINE_DISTANCE_V1 = 1,
  ANN_METRIC_NEGATIVE_INNER_PRODUCT_V1 = 2
} ann_metric_v1;

typedef enum ann_dtype_v1 { ANN_DTYPE_FLOAT32_V1 = 0 } ann_dtype_v1;

typedef enum ann_device_type_v1 {
  ANN_DEVICE_CPU_V1 = 0,
  ANN_DEVICE_CUDA_V1 = 1
} ann_device_type_v1;

typedef struct ann_param_v1 {
  const char* key;
  const char* value;
} ann_param_v1;

typedef struct ann_index_spec_v1 {
  uint32_t struct_size;
  const char* algorithm;
  const char* implementation;
  uint32_t dimension;
  ann_dtype_v1 dtype;
  ann_metric_v1 metric;
  ann_device_type_v1 device;
  int32_t device_id;
  const ann_param_v1* build_params;
  size_t build_param_count;
} ann_index_spec_v1;

typedef struct ann_matrix_view_v1 {
  uint32_t struct_size;
  const float* data;
  size_t rows;
  size_t dimension;
  // Number of float elements between adjacent rows. Zero means dimension.
  size_t row_stride;
} ann_matrix_view_v1;

typedef struct ann_capabilities_v1 {
  uint32_t struct_size;
  uint64_t features;
  uint64_t metric_mask;
  uint64_t dtype_mask;
} ann_capabilities_v1;

typedef struct ann_search_result_v1 {
  uint32_t struct_size;
  int64_t* ids;
  float* distances;
  uint32_t* counts;
  size_t value_capacity;
  size_t count_capacity;
} ann_search_result_v1;

typedef struct ann_index_stats_v1 {
  uint32_t struct_size;
  uint64_t vector_count;
  uint64_t deleted_count;
  uint64_t resident_bytes;
} ann_index_stats_v1;

typedef struct ann_plugin_api_v1 {
  uint32_t abi_version;
  uint32_t struct_size;
  const char* plugin_name;
  const char* plugin_version;

  ann_status_code_v1 (*get_capabilities)(const char* algorithm,
                                         ann_capabilities_v1* output);
  ann_status_code_v1 (*create)(const ann_index_spec_v1* spec,
                               ann_index_handle_v1* output);
  void (*destroy)(ann_index_handle_v1 handle);
  const char* (*last_error)(ann_index_handle_v1 handle);

  ann_status_code_v1 (*build)(ann_index_handle_v1 handle,
                              const ann_matrix_view_v1* vectors,
                              const int64_t* ids, size_t id_count);
  ann_status_code_v1 (*search)(ann_index_handle_v1 handle,
                               const ann_matrix_view_v1* queries, size_t k,
                               const ann_param_v1* params, size_t param_count,
                               ann_search_result_v1* output);
  ann_status_code_v1 (*add)(ann_index_handle_v1 handle,
                            const ann_matrix_view_v1* vectors,
                            const int64_t* ids, size_t id_count);
  ann_status_code_v1 (*upsert)(ann_index_handle_v1 handle,
                               const ann_matrix_view_v1* vectors,
                               const int64_t* ids, size_t id_count);
  ann_status_code_v1 (*remove)(ann_index_handle_v1 handle, const int64_t* ids,
                               size_t id_count);
  ann_status_code_v1 (*save)(ann_index_handle_v1 handle, const char* path);
  ann_status_code_v1 (*load)(ann_index_handle_v1 handle, const char* path);
  ann_status_code_v1 (*stats)(ann_index_handle_v1 handle,
                              ann_index_stats_v1* output);
} ann_plugin_api_v1;

typedef const ann_plugin_api_v1* (*ann_get_plugin_api_v1_fn)(void);

ANN_PLUGIN_EXPORT const ann_plugin_api_v1* ann_get_plugin_api_v1(void);

#ifdef __cplusplus
}
#endif
