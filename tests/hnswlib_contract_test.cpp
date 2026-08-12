#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ann/plugin_registry.h"

namespace {
void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "hnswlib contract failure: " << message << '\n';
    std::exit(1);
  }
}
void RequireOk(const ann::Status& status) { Require(status.ok(), status.message()); }
}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  ann::Capabilities capabilities;
  RequireOk(registry.capabilities("hnswlib", "HNSW", &capabilities));
  Require(capabilities.has(ann::Feature::kUpdate), "update capability");

  ann::IndexSpec spec;
  spec.algorithm = "HNSW";
  spec.implementation = "hnswlib";
  spec.dimension = 2;
  spec.metric = ann::Metric::kL2Squared;
  spec.build_params = {{"M", "4"},
                       {"ef_construction", "32"},
                       {"ef_search", "16"},
                       {"max_elements", "16"}};
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));

  const std::vector<float> data{0, 0, 1, 0, 0, 2, 0, 3};
  const std::vector<std::int64_t> ids{10, 20, 30, 40};
  RequireOk(index->build({data.data(), ids.size(), 2, 0}, ids));

  const std::vector<float> query{0.9F, 0.0F};
  ann::SearchResult result;
  RequireOk(index->search({query.data(), 1, 2, 0}, 2, {}, &result));
  Require(result.ids[0] == 20, "nearest id before mutation");
  Require(std::fabs(result.distances[0] - 0.01F) < 1e-4F,
          "canonical squared L2 distance");

  const std::vector<float> added{9, 9};
  const std::vector<std::int64_t> added_id{50};
  RequireOk(index->add({added.data(), 1, 2, 0}, added_id));
  RequireOk(index->remove(std::span<const std::int64_t>(ids.data() + 1, 1)));
  const std::vector<float> updated{8.9F, 9.1F};
  const std::vector<std::int64_t> updated_id{20};
  RequireOk(index->upsert({updated.data(), 1, 2, 0}, updated_id));

  const auto path = std::filesystem::temp_directory_path() / "ann_hnsw_contract.index";
  RequireOk(index->save(path.string()));
  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == 5, "persistence vector count");

  ann::SearchResult reloaded;
  RequireOk(loaded->search({updated.data(), 1, 2, 0}, 1,
                           {{{"ef_search", "24"}}}, &reloaded));
  Require(reloaded.ids[0] == 20, "nearest id after reload");
  std::filesystem::remove(path);
  std::filesystem::remove(path.string() + ".annmeta");
  std::cout << "hnswlib plugin contract checks passed\n";
  return 0;
}
