#include "ann/plugin_support.h"
#include "ann/version.h"
#include "cuvs_rabitq_index.h"

namespace {

ann::plugin::Bridge kBridge{
    [](const ann::IndexSpec& spec, ann::Status* status) {
      *status =
          ann::ValidateSpec(spec, ann::cuvs_rabitq_adapter::GetCapabilities());
      if (!status->ok()) return std::unique_ptr<ann::VectorIndex>{};
      if (spec.algorithm != "IVF_RABITQ") {
        *status = ann::Status::Unsupported(
            "cuVS RaBitQ plugin supports only IVF_RABITQ");
        return std::unique_ptr<ann::VectorIndex>{};
      }
      if (spec.device != ann::DeviceType::kCuda || spec.device_id < 0) {
        *status = ann::Status::Invalid(
            "cuVS RaBitQ requires a CUDA device and non-negative device_id");
        return std::unique_ptr<ann::VectorIndex>{};
      }
      auto index =
          std::make_unique<ann::cuvs_rabitq_adapter::CuvsRaBitQIndex>(spec);
      *status = index->initialize();
      if (!status->ok()) return std::unique_ptr<ann::VectorIndex>{};
      return std::unique_ptr<ann::VectorIndex>(std::move(index));
    },
    [](const std::string& algorithm, ann::Capabilities* output) {
      if (algorithm != "IVF_RABITQ") {
        return ann::Status::Unsupported(
            "cuVS RaBitQ plugin supports only IVF_RABITQ");
      }
      *output = ann::cuvs_rabitq_adapter::GetCapabilities();
      return ann::Status::Ok();
    }};

ann_status_code_v1 Capabilities(const char* a, ann_capabilities_v1* o) {
  return kBridge.get_capabilities(a, o);
}
ann_status_code_v1 Create(const ann_index_spec_v1* s,
                          ann_index_handle_v1* o) {
  return kBridge.create(s, o);
}
void Destroy(ann_index_handle_v1 h) { kBridge.destroy(h); }
const char* Error(ann_index_handle_v1 h) { return kBridge.last_error(h); }
ann_status_code_v1 Build(ann_index_handle_v1 h,
                         const ann_matrix_view_v1* v, const int64_t* i,
                         size_t n) {
  return kBridge.build(h, v, i, n);
}
ann_status_code_v1 Search(ann_index_handle_v1 h,
                          const ann_matrix_view_v1* q, size_t k,
                          const ann_param_v1* p, size_t n,
                          ann_search_result_v1* o) {
  return kBridge.search(h, q, k, p, n, o);
}
ann_status_code_v1 Add(ann_index_handle_v1 h,
                       const ann_matrix_view_v1* v, const int64_t* i,
                       size_t n) {
  return kBridge.add(h, v, i, n);
}
ann_status_code_v1 Upsert(ann_index_handle_v1 h,
                          const ann_matrix_view_v1* v, const int64_t* i,
                          size_t n) {
  return kBridge.upsert(h, v, i, n);
}
ann_status_code_v1 Remove(ann_index_handle_v1 h, const int64_t* i, size_t n) {
  return kBridge.remove(h, i, n);
}
ann_status_code_v1 Save(ann_index_handle_v1 h, const char* p) {
  return kBridge.save(h, p);
}
ann_status_code_v1 Load(ann_index_handle_v1 h, const char* p) {
  return kBridge.load(h, p);
}
ann_status_code_v1 Stats(ann_index_handle_v1 h, ann_index_stats_v1* o) {
  return kBridge.stats(h, o);
}

const ann_plugin_api_v1 kApi{
    ANN_PLUGIN_ABI_VERSION_V1, sizeof(ann_plugin_api_v1), "cuvs_rabitq",
    ANN_MIDDLEWARE_VERSION_STRING, Capabilities, Create, Destroy, Error, Build,
    Search, Add, Upsert, Remove, Save, Load, Stats};

}  // namespace

extern "C" ANN_PLUGIN_EXPORT const ann_plugin_api_v1* ann_get_plugin_api_v1() {
  return &kApi;
}
