#include "ann/plugin_support.h"
#include "ann/version.h"
#include "hnswlib_index.h"

namespace {
ann::plugin::Bridge kBridge{
    [](const ann::IndexSpec& spec, ann::Status* status) {
      *status = ann::ValidateSpec(spec, ann::hnsw::GetCapabilities());
      if (!status->ok()) return std::unique_ptr<ann::VectorIndex>{};
      if (spec.algorithm != "HNSW") {
        *status = ann::Status::Unsupported("hnswlib plugin supports only HNSW");
        return std::unique_ptr<ann::VectorIndex>{};
      }
      return std::unique_ptr<ann::VectorIndex>(
          std::make_unique<ann::hnsw::HnswlibIndex>(spec));
    },
    [](const std::string& algorithm, ann::Capabilities* output) {
      if (algorithm != "HNSW") {
        return ann::Status::Unsupported("hnswlib plugin supports only HNSW");
      }
      *output = ann::hnsw::GetCapabilities();
      return ann::Status::Ok();
    }};

ann_status_code_v1 Cap(const char* a, ann_capabilities_v1* o) { return kBridge.get_capabilities(a, o); }
ann_status_code_v1 Create(const ann_index_spec_v1* s, ann_index_handle_v1* o) { return kBridge.create(s, o); }
void Destroy(ann_index_handle_v1 h) { kBridge.destroy(h); }
const char* Error(ann_index_handle_v1 h) { return kBridge.last_error(h); }
ann_status_code_v1 Build(ann_index_handle_v1 h, const ann_matrix_view_v1* v, const int64_t* i, size_t n) { return kBridge.build(h, v, i, n); }
ann_status_code_v1 Search(ann_index_handle_v1 h, const ann_matrix_view_v1* q, size_t k, const ann_param_v1* p, size_t n, ann_search_result_v1* o) { return kBridge.search(h, q, k, p, n, o); }
ann_status_code_v1 Add(ann_index_handle_v1 h, const ann_matrix_view_v1* v, const int64_t* i, size_t n) { return kBridge.add(h, v, i, n); }
ann_status_code_v1 Upsert(ann_index_handle_v1 h, const ann_matrix_view_v1* v, const int64_t* i, size_t n) { return kBridge.upsert(h, v, i, n); }
ann_status_code_v1 Remove(ann_index_handle_v1 h, const int64_t* i, size_t n) { return kBridge.remove(h, i, n); }
ann_status_code_v1 Save(ann_index_handle_v1 h, const char* p) { return kBridge.save(h, p); }
ann_status_code_v1 Load(ann_index_handle_v1 h, const char* p) { return kBridge.load(h, p); }
ann_status_code_v1 Stats(ann_index_handle_v1 h, ann_index_stats_v1* o) { return kBridge.stats(h, o); }
const ann_plugin_api_v1 kApi{ANN_PLUGIN_ABI_VERSION_V1, sizeof(ann_plugin_api_v1), "hnswlib", ANN_MIDDLEWARE_VERSION_STRING, Cap, Create, Destroy, Error, Build, Search, Add, Upsert, Remove, Save, Load, Stats};
}  // namespace

extern "C" ANN_PLUGIN_EXPORT const ann_plugin_api_v1* ann_get_plugin_api_v1() { return &kApi; }
