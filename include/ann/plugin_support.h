#pragma once

#include <algorithm>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

#include "ann/index.h"
#include "ann/plugin_abi.h"

namespace ann::plugin {

using Factory = std::function<std::unique_ptr<VectorIndex>(const IndexSpec&, Status*)>;
using CapabilityResolver = std::function<Status(const std::string&, Capabilities*)>;

class Bridge {
 public:
  Bridge(Factory factory, CapabilityResolver capabilities)
      : factory_(std::move(factory)), capabilities_(std::move(capabilities)) {}

  ann_status_code_v1 get_capabilities(const char* algorithm,
                                      ann_capabilities_v1* output) noexcept {
    if (algorithm == nullptr || output == nullptr) {
      return SetGlobal(Status::Invalid("algorithm and output are required"));
    }
    if (output->struct_size < sizeof(*output)) {
      return SetGlobal(Status::Invalid("capabilities struct is too small"));
    }
    try {
      Capabilities capabilities;
      auto status = capabilities_(algorithm, &capabilities);
      if (!status.ok()) return SetGlobal(status);
      output->struct_size = sizeof(*output);
      output->features = capabilities.features;
      output->metric_mask = 0;
      for (const auto metric : capabilities.metrics) {
        output->metric_mask |= 1ULL << static_cast<unsigned>(metric);
      }
      output->dtype_mask = 0;
      for (const auto dtype : capabilities.dtypes) {
        output->dtype_mask |= 1ULL << static_cast<unsigned>(dtype);
      }
      global_error_.clear();
      return ANN_STATUS_OK_V1;
    } catch (const std::exception& error) {
      return SetGlobal(Status::Backend(error.what()));
    } catch (...) {
      return SetGlobal({StatusCode::kInternal, "unknown plugin exception"});
    }
  }

  ann_status_code_v1 create(const ann_index_spec_v1* input,
                            ann_index_handle_v1* output) noexcept {
    if (input == nullptr || output == nullptr || input->algorithm == nullptr ||
        input->implementation == nullptr) {
      return SetGlobal(Status::Invalid("invalid index specification"));
    }
    if (input->struct_size < sizeof(*input)) {
      return SetGlobal(Status::Invalid("index specification struct is too small"));
    }
    try {
      IndexSpec spec;
      spec.algorithm = input->algorithm;
      spec.implementation = input->implementation;
      spec.dimension = input->dimension;
      spec.dtype = static_cast<DataType>(input->dtype);
      spec.metric = static_cast<Metric>(input->metric);
      spec.device = static_cast<DeviceType>(input->device);
      spec.device_id = input->device_id;
      spec.build_params = ConvertParams(input->build_params, input->build_param_count);

      Status status;
      auto index = factory_(spec, &status);
      if (!status.ok()) return SetGlobal(status);
      if (!index) return SetGlobal({StatusCode::kInternal, "factory returned null"});
      *output = new Handle{std::move(index), {}};
      global_error_.clear();
      return ANN_STATUS_OK_V1;
    } catch (const std::exception& error) {
      return SetGlobal(Status::Backend(error.what()));
    } catch (...) {
      return SetGlobal({StatusCode::kInternal, "unknown plugin exception"});
    }
  }

  void destroy(ann_index_handle_v1 handle) noexcept {
    delete static_cast<Handle*>(handle);
  }

  const char* last_error(ann_index_handle_v1 handle) noexcept {
    return handle == nullptr ? global_error_.c_str()
                             : static_cast<Handle*>(handle)->last_error.c_str();
  }

  ann_status_code_v1 build(ann_index_handle_v1 handle,
                           const ann_matrix_view_v1* vectors, const int64_t* ids,
                           size_t id_count) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (id_count > 0 && ids == nullptr) return Status::Invalid("ids are required");
      auto view = ConvertMatrix(vectors);
      return index.build(view, std::span<const std::int64_t>(ids, id_count));
    });
  }

  ann_status_code_v1 search(ann_index_handle_v1 handle,
                            const ann_matrix_view_v1* queries, size_t k,
                            const ann_param_v1* params, size_t param_count,
                            ann_search_result_v1* output) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (queries == nullptr || output == nullptr) {
        return Status::Invalid("queries and output are required");
      }
      if (output->struct_size < sizeof(*output)) {
        return Status::Invalid("search result struct is too small");
      }
      if (k != 0 && queries->rows > std::numeric_limits<size_t>::max() / k) {
        return Status::Invalid("search result size overflows size_t");
      }
      const auto required_value_count = queries->rows * k;
      if (output->value_capacity < required_value_count ||
          output->count_capacity < queries->rows || output->ids == nullptr ||
          output->distances == nullptr || output->counts == nullptr) {
        return Status(StatusCode::kResourceExhausted,
                      "search output buffers are too small");
      }
      SearchOptions options{ConvertParams(params, param_count)};
      SearchResult result;
      auto status = index.search(ConvertMatrix(queries), k, options, &result);
      if (!status.ok()) return status;
      const auto value_count = result.query_count * result.k;
      std::copy_n(result.ids.data(), value_count, output->ids);
      std::copy_n(result.distances.data(), value_count, output->distances);
      std::copy_n(result.counts.data(), result.query_count, output->counts);
      return Status::Ok();
    });
  }

  ann_status_code_v1 add(ann_index_handle_v1 handle,
                         const ann_matrix_view_v1* vectors, const int64_t* ids,
                         size_t id_count) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (id_count > 0 && ids == nullptr) return Status::Invalid("ids are required");
      return index.add(ConvertMatrix(vectors),
                       std::span<const std::int64_t>(ids, id_count));
    });
  }

  ann_status_code_v1 upsert(ann_index_handle_v1 handle,
                            const ann_matrix_view_v1* vectors, const int64_t* ids,
                            size_t id_count) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (id_count > 0 && ids == nullptr) return Status::Invalid("ids are required");
      return index.upsert(ConvertMatrix(vectors),
                          std::span<const std::int64_t>(ids, id_count));
    });
  }

  ann_status_code_v1 remove(ann_index_handle_v1 handle, const int64_t* ids,
                            size_t id_count) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (id_count > 0 && ids == nullptr) return Status::Invalid("ids are required");
      return index.remove(std::span<const std::int64_t>(ids, id_count));
    });
  }

  ann_status_code_v1 save(ann_index_handle_v1 handle, const char* path) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (path == nullptr) return Status::Invalid("path is required");
      return index.save(path);
    });
  }

  ann_status_code_v1 load(ann_index_handle_v1 handle, const char* path) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (path == nullptr) return Status::Invalid("path is required");
      return index.load(path);
    });
  }

  ann_status_code_v1 stats(ann_index_handle_v1 handle,
                           ann_index_stats_v1* output) noexcept {
    return Invoke(handle, [&](VectorIndex& index) {
      if (output == nullptr) return Status::Invalid("stats output is required");
      if (output->struct_size < sizeof(*output)) {
        return Status::Invalid("stats struct is too small");
      }
      const auto stats = index.stats();
      output->struct_size = sizeof(*output);
      output->vector_count = stats.vector_count;
      output->deleted_count = stats.deleted_count;
      output->resident_bytes = stats.resident_bytes;
      return Status::Ok();
    });
  }

 private:
  struct Handle {
    std::unique_ptr<VectorIndex> index;
    std::string last_error;
  };

  template <typename Function>
  ann_status_code_v1 Invoke(ann_index_handle_v1 raw_handle, Function&& function) noexcept {
    if (raw_handle == nullptr) return SetGlobal(Status::Invalid("index handle is null"));
    auto* handle = static_cast<Handle*>(raw_handle);
    try {
      auto status = function(*handle->index);
      handle->last_error = status.message();
      return ConvertStatus(status.code());
    } catch (const std::exception& error) {
      handle->last_error = error.what();
      return ANN_STATUS_BACKEND_ERROR_V1;
    } catch (...) {
      handle->last_error = "unknown plugin exception";
      return ANN_STATUS_INTERNAL_V1;
    }
  }

  static Params ConvertParams(const ann_param_v1* params, std::size_t count) {
    Params result;
    if (count > 0 && params == nullptr) throw std::invalid_argument("params is null");
    for (std::size_t i = 0; i < count; ++i) {
      if (params[i].key == nullptr || params[i].value == nullptr) {
        throw std::invalid_argument("parameter key and value are required");
      }
      result[params[i].key] = params[i].value;
    }
    return result;
  }

  static MatrixView ConvertMatrix(const ann_matrix_view_v1* matrix) {
    if (matrix == nullptr) throw std::invalid_argument("matrix is null");
    if (matrix->struct_size < sizeof(*matrix)) {
      throw std::invalid_argument("matrix struct is too small");
    }
    return {matrix->data, matrix->rows, matrix->dimension, matrix->row_stride};
  }

  static ann_status_code_v1 ConvertStatus(StatusCode code) {
    return static_cast<ann_status_code_v1>(static_cast<int>(code));
  }

  ann_status_code_v1 SetGlobal(const Status& status) {
    global_error_ = status.message();
    return ConvertStatus(status.code());
  }

  Factory factory_;
  CapabilityResolver capabilities_;
  inline static thread_local std::string global_error_;
};

}  // namespace ann::plugin
