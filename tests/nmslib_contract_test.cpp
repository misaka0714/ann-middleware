#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ann/plugin_registry.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "NMSLIB contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

void ExerciseMetric(ann::PluginRegistry& registry, ann::Metric metric,
                    const std::vector<float>& data,
                    const std::vector<float>& query,
                    std::int64_t expected_id, float expected_distance) {
  ann::IndexSpec spec;
  spec.algorithm = "NSW";
  spec.implementation = "nmslib";
  spec.dimension = 2;
  spec.metric = metric;
  spec.build_params = {{"NN", "2"},
                       {"efConstruction", "8"},
                       {"indexThreadQty", "1"},
                       {"efSearch", "8"},
                       {"algoType", "v1merge"}};
  const std::vector<std::int64_t> ids{101, 102, 103, 104};
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), ids.size(), 2, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({query.data(), 1, 2, 0}, 1, {}, &result));
  Require(result.ids[0] == expected_id, "metric nearest id");
  Require(std::fabs(result.distances[0] - expected_distance) < 1e-4F,
          "canonical metric distance");
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  ann::Capabilities capabilities;
  RequireOk(registry.capabilities("nmslib", "NSW", &capabilities));
  Require(capabilities.has(ann::Feature::kBuild), "build capability");
  Require(capabilities.has(ann::Feature::kSave), "save capability");
  Require(!capabilities.has(ann::Feature::kUpdate),
          "static NSW must not advertise updates");

  ann::IndexSpec spec;
  spec.algorithm = "NSW";
  spec.implementation = "nmslib";
  spec.dimension = 3;
  spec.metric = ann::Metric::kL2Squared;
  spec.build_params = {{"NN", "3"},
                       {"efConstruction", "12"},
                       {"indexThreadQty", "1"},
                       {"efSearch", "16"},
                       {"algoType", "v1merge"}};

  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  const std::vector<float> data{
      0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3,
      2, 2, 0, 3, 3, 0, 4, 4, 0, 5, 5, 0,
  };
  const std::vector<std::int64_t> ids{
      5'000'000'000LL, 5'000'000'010LL, 5'000'000'020LL, 5'000'000'030LL,
      5'000'000'040LL, 5'000'000'050LL, 5'000'000'060LL, 5'000'000'070LL,
  };
  RequireOk(index->build({data.data(), ids.size(), 3, 0}, ids));

  const std::vector<float> query{0.9F, 0.0F, 0.0F};
  ann::SearchResult result;
  RequireOk(index->search({query.data(), 1, 3, 0}, 3,
                          {{{"efSearch", "20"}, {"algoType", "old"}}},
                          &result));
  Require(result.ids[0] == ids[1], "64-bit external id mapping");
  Require(std::fabs(result.distances[0] - 0.01F) < 1e-4F,
          "canonical squared L2 distance");

  const std::vector<float> extra{9, 9, 9};
  const std::vector<std::int64_t> extra_id{123};
  Require(index->add({extra.data(), 1, 3, 0}, extra_id).code() ==
              ann::StatusCode::kUnsupported,
          "static NSW add must be unsupported");

  const auto path =
      std::filesystem::temp_directory_path() / "ann_nmslib_contract.index";
  RequireOk(index->save(path.string()));
  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == ids.size(),
          "persistence vector count");

  ann::SearchResult reloaded;
  RequireOk(loaded->search({query.data(), 1, 3, 0}, 20, {}, &reloaded));
  Require(reloaded.ids[0] == ids[1], "nearest id after reload");
  Require(reloaded.counts[0] == ids.size() && reloaded.ids[ids.size()] == -1 &&
              std::isinf(reloaded.distances[ids.size()]),
          "k larger than collection is padded");

  auto wrong_spec = spec;
  wrong_spec.dimension = 4;
  std::unique_ptr<ann::VectorIndex> wrong_dimension;
  RequireOk(registry.create(wrong_spec, &wrong_dimension));
  Require(wrong_dimension->load(path.string()).code() ==
              ann::StatusCode::kFailedPrecondition,
          "persistence rejects a dimension mismatch");

  ExerciseMetric(registry, ann::Metric::kCosineDistance,
                 {1, 0, 0, 1, -1, 0, 0.8F, 0.2F}, {1, 0}, 101, 0.0F);
  ExerciseMetric(registry, ann::Metric::kNegativeInnerProduct,
                 {1, 0, 2, 0, -3, 0, 0, 1}, {1, 0}, 102, -2.0F);

  {
    std::fstream native(path, std::ios::binary | std::ios::in | std::ios::out);
    char first = 0;
    native.read(&first, 1);
    Require(native.good(), "open native index for fingerprint test");
    first ^= 1;
    native.seekp(0);
    native.write(&first, 1);
    Require(native.good(), "modify native index for fingerprint test");
  }
  std::unique_ptr<ann::VectorIndex> mismatched_artifact;
  RequireOk(registry.create(spec, &mismatched_artifact));
  Require(mismatched_artifact->load(path.string()).code() ==
              ann::StatusCode::kIoError,
          "persistence rejects a native/sidecar mismatch");

  std::filesystem::remove(path);
  std::filesystem::remove(path.string() + ".annmeta");
  std::cout << "NMSLIB plugin contract checks passed\n";
  return 0;
}
