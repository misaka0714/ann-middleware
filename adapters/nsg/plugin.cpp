#include "ann/plugin_support.h"
#include "ann/version.h"
#include "nsg_index.h"

namespace {

ann::plugin::Bridge kBridge{
    [](const ann::IndexSpec& spec, ann::Status* status) {
      *status = ann::ValidateSpec(spec, ann::nsg_adapter::GetCapabilities());
      if (!status->ok()) return std::unique_ptr<ann::VectorIndex>{};
      if (spec.algorithm != "NSG") {
        *status = ann::Status::Unsupported("NSG plugin supports only NSG");
        return std::unique_ptr<ann::VectorIndex>{};
      }
      *status = ann::nsg_adapter::CheckRuntimeRequirements();
      if (!status->ok()) return std::unique_ptr<ann::VectorIndex>{};
      return std::unique_ptr<ann::VectorIndex>(
          std::make_unique<ann::nsg_adapter::NsgIndex>(spec));
    },
    [](const std::string& algorithm, ann::Capabilities* output) {
      if (algorithm != "NSG") {
        return ann::Status::Unsupported("NSG plugin supports only NSG");
      }
      *output = ann::nsg_adapter::GetCapabilities();
      return ann::Status::Ok();
    }};

ann_status_code_v1 Capabilities(const char* algorithm,
                                ann_capabilities_v1* output) {
  return kBridge.get_capabilities(algorithm, output);
}
ann_status_code_v1 Create(const ann_index_spec_v1* spec,
                          ann_index_handle_v1* output) {
  return kBridge.create(spec, output);
}
void Destroy(ann_index_handle_v1 handle) { kBridge.destroy(handle); }
const char* LastError(ann_index_handle_v1 handle) {
  return kBridge.last_error(handle);
}
ann_status_code_v1 Build(ann_index_handle_v1 handle,
                         const ann_matrix_view_v1* vectors, const int64_t* ids,
                         size_t count) {
  return kBridge.build(handle, vectors, ids, count);
}
ann_status_code_v1 Search(ann_index_handle_v1 handle,
                          const ann_matrix_view_v1* queries, size_t k,
                          const ann_param_v1* params, size_t param_count,
                          ann_search_result_v1* output) {
  return kBridge.search(handle, queries, k, params, param_count, output);
}
ann_status_code_v1 Add(ann_index_handle_v1 handle,
                       const ann_matrix_view_v1* vectors, const int64_t* ids,
                       size_t count) {
  return kBridge.add(handle, vectors, ids, count);
}
ann_status_code_v1 Upsert(ann_index_handle_v1 handle,
                          const ann_matrix_view_v1* vectors, const int64_t* ids,
                          size_t count) {
  return kBridge.upsert(handle, vectors, ids, count);
}
ann_status_code_v1 Remove(ann_index_handle_v1 handle, const int64_t* ids,
                          size_t count) {
  return kBridge.remove(handle, ids, count);
}
ann_status_code_v1 Save(ann_index_handle_v1 handle, const char* path) {
  return kBridge.save(handle, path);
}
ann_status_code_v1 Load(ann_index_handle_v1 handle, const char* path) {
  return kBridge.load(handle, path);
}
ann_status_code_v1 Stats(ann_index_handle_v1 handle,
                         ann_index_stats_v1* output) {
  return kBridge.stats(handle, output);
}

const ann_plugin_api_v1 kApi{
    ANN_PLUGIN_ABI_VERSION_V1, sizeof(ann_plugin_api_v1), "nsg",
    ANN_MIDDLEWARE_VERSION_STRING, Capabilities, Create, Destroy, LastError,
    Build, Search, Add, Upsert, Remove, Save, Load, Stats};

}  // namespace

extern "C" ANN_PLUGIN_EXPORT const ann_plugin_api_v1* ann_get_plugin_api_v1() {
  return &kApi;
}
