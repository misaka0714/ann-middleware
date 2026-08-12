#include "ann/plugin_registry.h"

#include <dlfcn.h>

#include <map>
#include <limits>
#include <mutex>
#include <utility>

#include "ann/plugin_abi.h"

namespace ann {
namespace {

Status FromPluginStatus(ann_status_code_v1 code, const char* message) {
  if (code == ANN_STATUS_OK_V1) return Status::Ok();
  const auto text = message == nullptr ? std::string("plugin operation failed")
                                       : std::string(message);
  const auto value = static_cast<int>(code);
  if (value < static_cast<int>(StatusCode::kOk) ||
      value > static_cast<int>(StatusCode::kInternal)) {
    return {StatusCode::kInternal, text};
  }
  return {static_cast<StatusCode>(value), text};
}

ann_matrix_view_v1 ToAbiMatrix(MatrixView matrix) {
  return {sizeof(ann_matrix_view_v1), matrix.data, matrix.rows, matrix.dimension,
          matrix.row_stride};
}

std::vector<ann_param_v1> ToAbiParams(const Params& params) {
  std::vector<ann_param_v1> output;
  output.reserve(params.size());
  for (const auto& [key, value] : params) {
    output.push_back({key.c_str(), value.c_str()});
  }
  return output;
}

class PluginLibrary {
 public:
  PluginLibrary(void* library, const ann_plugin_api_v1* api)
      : library_(library), api_(api) {}
  ~PluginLibrary() {
    if (library_ != nullptr) dlclose(library_);
  }

  PluginLibrary(const PluginLibrary&) = delete;
  PluginLibrary& operator=(const PluginLibrary&) = delete;

  [[nodiscard]] const ann_plugin_api_v1* api() const { return api_; }

 private:
  void* library_;
  const ann_plugin_api_v1* api_;
};

class DynamicIndex final : public VectorIndex {
 public:
  DynamicIndex(IndexSpec spec, std::shared_ptr<PluginLibrary> library,
               ann_index_handle_v1 handle)
      : spec_(std::move(spec)), library_(std::move(library)), handle_(handle) {}

  ~DynamicIndex() override { library_->api()->destroy(handle_); }

  [[nodiscard]] const IndexSpec& spec() const override { return spec_; }

  [[nodiscard]] Capabilities capabilities() const override {
    ann_capabilities_v1 output{sizeof(output), 0, 0, 0};
    if (library_->api()->get_capabilities(spec_.algorithm.c_str(), &output) !=
        ANN_STATUS_OK_V1) {
      return {};
    }
    Capabilities result;
    result.features = output.features;
    for (unsigned i = 0; i <= static_cast<unsigned>(Metric::kNegativeInnerProduct);
         ++i) {
      if ((output.metric_mask & (1ULL << i)) != 0) {
        result.metrics.push_back(static_cast<Metric>(i));
      }
    }
    if ((output.dtype_mask & 1ULL) != 0) {
      result.dtypes.push_back(DataType::kFloat32);
    }
    return result;
  }

  Status build(MatrixView vectors, std::span<const std::int64_t> ids) override {
    const auto matrix = ToAbiMatrix(vectors);
    const auto code = library_->api()->build(handle_, &matrix, ids.data(), ids.size());
    return Result(code);
  }

  Status search(MatrixView queries, std::size_t k, const SearchOptions& options,
                SearchResult* result) const override {
    if (result == nullptr) return Status::Invalid("search result is required");
    if (k != 0 && queries.rows > std::numeric_limits<std::size_t>::max() / k) {
      return Status::Invalid("search result size overflows size_t");
    }
    result->query_count = queries.rows;
    result->k = k;
    result->ids.assign(queries.rows * k, -1);
    result->distances.assign(queries.rows * k,
                             std::numeric_limits<float>::infinity());
    result->counts.assign(queries.rows, 0);

    const auto matrix = ToAbiMatrix(queries);
    const auto params = ToAbiParams(options.query_params);
    ann_search_result_v1 output{
        sizeof(output), result->ids.data(), result->distances.data(),
        result->counts.data(), result->ids.size(), result->counts.size()};
    const auto code = library_->api()->search(handle_, &matrix, k, params.data(),
                                               params.size(), &output);
    return Result(code);
  }

  Status add(MatrixView vectors, std::span<const std::int64_t> ids) override {
    const auto matrix = ToAbiMatrix(vectors);
    return Result(library_->api()->add(handle_, &matrix, ids.data(), ids.size()));
  }

  Status upsert(MatrixView vectors, std::span<const std::int64_t> ids) override {
    const auto matrix = ToAbiMatrix(vectors);
    return Result(library_->api()->upsert(handle_, &matrix, ids.data(), ids.size()));
  }

  Status remove(std::span<const std::int64_t> ids) override {
    return Result(library_->api()->remove(handle_, ids.data(), ids.size()));
  }

  Status save(const std::string& path) const override {
    return Result(library_->api()->save(handle_, path.c_str()));
  }

  Status load(const std::string& path) override {
    return Result(library_->api()->load(handle_, path.c_str()));
  }

  [[nodiscard]] IndexStats stats() const override {
    ann_index_stats_v1 output{sizeof(output), 0, 0, 0};
    if (library_->api()->stats(handle_, &output) != ANN_STATUS_OK_V1) return {};
    return {output.vector_count, output.deleted_count, output.resident_bytes};
  }

 private:
  Status Result(ann_status_code_v1 code) const {
    return FromPluginStatus(code, library_->api()->last_error(handle_));
  }

  IndexSpec spec_;
  std::shared_ptr<PluginLibrary> library_;
  ann_index_handle_v1 handle_{nullptr};
};

}  // namespace

struct PluginRegistry::Impl {
  mutable std::mutex mutex;
  std::map<std::string, std::shared_ptr<PluginLibrary>> libraries;
};

PluginRegistry::PluginRegistry() : impl_(std::make_unique<Impl>()) {}
PluginRegistry::~PluginRegistry() = default;
PluginRegistry::PluginRegistry(PluginRegistry&&) noexcept = default;
PluginRegistry& PluginRegistry::operator=(PluginRegistry&&) noexcept = default;

Status PluginRegistry::load_plugin(const std::string& path) {
  if (path.empty()) return Status::Invalid("plugin path is required");
  void* raw_library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (raw_library == nullptr) {
    return Status::Backend("failed to load plugin: " + std::string(dlerror()));
  }

  dlerror();
  auto* symbol = dlsym(raw_library, "ann_get_plugin_api_v1");
  if (const char* error = dlerror(); error != nullptr) {
    dlclose(raw_library);
    return Status::Backend("plugin entry point not found: " + std::string(error));
  }
  const auto get_api = reinterpret_cast<ann_get_plugin_api_v1_fn>(symbol);
  const ann_plugin_api_v1* api = get_api();
  if (api == nullptr || api->abi_version != ANN_PLUGIN_ABI_VERSION_V1 ||
      api->struct_size < sizeof(ann_plugin_api_v1) || api->plugin_name == nullptr ||
      api->get_capabilities == nullptr || api->create == nullptr ||
      api->destroy == nullptr || api->last_error == nullptr || api->build == nullptr ||
      api->search == nullptr || api->add == nullptr || api->upsert == nullptr ||
      api->remove == nullptr || api->save == nullptr || api->load == nullptr ||
      api->stats == nullptr) {
    dlclose(raw_library);
    return Status::Invalid("plugin exposes an incompatible ABI");
  }

  auto library = std::make_shared<PluginLibrary>(raw_library, api);
  std::lock_guard lock(impl_->mutex);
  if (impl_->libraries.contains(api->plugin_name)) {
    return {StatusCode::kAlreadyExists,
            "implementation already loaded: " + std::string(api->plugin_name)};
  }
  impl_->libraries.emplace(api->plugin_name, std::move(library));
  return Status::Ok();
}

Status PluginRegistry::create(const IndexSpec& spec,
                              std::unique_ptr<VectorIndex>* output) const {
  if (output == nullptr) return Status::Invalid("output is required");
  std::shared_ptr<PluginLibrary> library;
  {
    std::lock_guard lock(impl_->mutex);
    const auto it = impl_->libraries.find(spec.implementation);
    if (it == impl_->libraries.end()) {
      return {StatusCode::kNotFound,
              "implementation is not loaded: " + spec.implementation};
    }
    library = it->second;
  }

  Capabilities supported;
  auto status = capabilities(spec.implementation, spec.algorithm, &supported);
  if (!status.ok()) return status;
  status = ValidateSpec(spec, supported);
  if (!status.ok()) return status;

  const auto params = ToAbiParams(spec.build_params);
  ann_index_spec_v1 input{
      sizeof(input), spec.algorithm.c_str(), spec.implementation.c_str(),
      spec.dimension, static_cast<ann_dtype_v1>(spec.dtype),
      static_cast<ann_metric_v1>(spec.metric),
      static_cast<ann_device_type_v1>(spec.device), spec.device_id,
      params.data(), params.size()};
  ann_index_handle_v1 handle = nullptr;
  const auto code = library->api()->create(&input, &handle);
  if (code != ANN_STATUS_OK_V1) {
    return FromPluginStatus(code, library->api()->last_error(nullptr));
  }
  *output = std::make_unique<DynamicIndex>(spec, std::move(library), handle);
  return Status::Ok();
}

Status PluginRegistry::capabilities(const std::string& implementation,
                                    const std::string& algorithm,
                                    Capabilities* output) const {
  if (output == nullptr) return Status::Invalid("output is required");
  std::shared_ptr<PluginLibrary> library;
  {
    std::lock_guard lock(impl_->mutex);
    const auto it = impl_->libraries.find(implementation);
    if (it == impl_->libraries.end()) {
      return {StatusCode::kNotFound,
              "implementation is not loaded: " + implementation};
    }
    library = it->second;
  }
  ann_capabilities_v1 result{sizeof(result), 0, 0, 0};
  const auto code = library->api()->get_capabilities(algorithm.c_str(), &result);
  if (code != ANN_STATUS_OK_V1) {
    return FromPluginStatus(code, library->api()->last_error(nullptr));
  }
  output->features = result.features;
  output->metrics.clear();
  output->dtypes.clear();
  for (unsigned i = 0; i <= static_cast<unsigned>(Metric::kNegativeInnerProduct);
       ++i) {
    if ((result.metric_mask & (1ULL << i)) != 0) {
      output->metrics.push_back(static_cast<Metric>(i));
    }
  }
  if ((result.dtype_mask & 1ULL) != 0) output->dtypes.push_back(DataType::kFloat32);
  return Status::Ok();
}

std::vector<std::string> PluginRegistry::implementations() const {
  std::vector<std::string> result;
  std::lock_guard lock(impl_->mutex);
  result.reserve(impl_->libraries.size());
  for (const auto& [name, unused] : impl_->libraries) result.push_back(name);
  return result;
}

}  // namespace ann
