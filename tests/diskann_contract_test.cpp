#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include <unistd.h>

#include "ann/plugin_registry.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "DiskANN3 contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

ann::IndexSpec MakeSpec(std::uint32_t dimension = 3) {
  ann::IndexSpec spec;
  spec.algorithm = "DISKANN";
  spec.implementation = "diskann3";
  spec.dimension = dimension;
  spec.metric = ann::Metric::kL2Squared;
  spec.build_params = {{"R", "8"},
                       {"max_degree", "12"},
                       {"L_build", "32"},
                       {"L_search", "32"},
                       {"beam_width", "1"},
                       {"alpha", "1.2"},
                       {"max_vectors", "64"},
                       {"delete_search_l", "32"},
                       {"delete_search_k", "8"}};
  return spec;
}

void ExerciseMetric(ann::PluginRegistry& registry, ann::Metric metric) {
  auto spec = MakeSpec(4);
  spec.metric = metric;
  constexpr std::size_t kCount = 24;
  std::vector<float> data(kCount * spec.dimension);
  std::vector<std::int64_t> ids(kCount);
  for (std::size_t row = 0; row < kCount; ++row) {
    const auto angle = static_cast<float>(
        2.0 * std::numbers::pi * static_cast<double>(row) / kCount);
    data[row * 4] = std::cos(angle);
    data[row * 4 + 1] = std::sin(angle);
    data[row * 4 + 2] = 0.0F;
    data[row * 4 + 3] = 0.0F;
    ids[row] = 5'000'000'000LL + static_cast<std::int64_t>(row * 13);
  }
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, spec.dimension, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({data.data() + 7 * 4, 1, 4, 0}, 1,
                          {{{"L_search", "24"}}}, &result));
  Require(result.ids[0] == ids[7], "metric-specific nearest id");
  const auto expected =
      metric == ann::Metric::kNegativeInnerProduct ? -1.0F : 0.0F;
  Require(std::fabs(result.distances[0] - expected) < 1e-5F,
          "canonical metric distance");
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  ann::Capabilities capabilities;
  RequireOk(registry.capabilities("diskann3", "DISKANN", &capabilities));
  Require(capabilities.has(ann::Feature::kBuild), "build capability");
  Require(capabilities.has(ann::Feature::kAdd), "add capability");
  Require(capabilities.has(ann::Feature::kUpdate), "update capability");
  Require(capabilities.has(ann::Feature::kDelete), "delete capability");
  Require(capabilities.has(ann::Feature::kSave), "save capability");
  Require(!capabilities.has(ann::Feature::kConcurrentSearch),
          "single worker stream must not advertise concurrent search");
  Require(capabilities.metrics.size() == 3, "all canonical metrics advertised");

  auto spec = MakeSpec();
  constexpr std::size_t kCount = 36;
  std::vector<float> data(kCount * spec.dimension);
  std::vector<std::int64_t> ids(kCount);
  for (std::size_t row = 0; row < kCount; ++row) {
    data[row * 3] = static_cast<float>(row) * 0.5F;
    data[row * 3 + 1] = static_cast<float>((row * 7) % 17) * 0.1F;
    data[row * 3 + 2] = static_cast<float>((row * 11) % 23) * 0.05F;
    ids[row] = 8'000'000'000LL + static_cast<std::int64_t>(row * 17);
  }

  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, spec.dimension, 0}, ids));
  Require(index->stats().vector_count == kCount, "worker vector count");

  auto duplicate_ids = ids;
  duplicate_ids[1] = duplicate_ids[0];
  Require(index->build({data.data(), kCount, spec.dimension, 0}, duplicate_ids)
              .code() == ann::StatusCode::kInvalidArgument,
          "duplicate ids are rejected without replacing the index");
  Require(index->stats().vector_count == kCount,
          "failed build preserves the existing index");

  std::vector<float> strided_query{data[12 * 3], data[12 * 3 + 1],
                                   data[12 * 3 + 2], 99.0F, 100.0F};
  ann::SearchResult result;
  RequireOk(index->search({strided_query.data(), 1, 3, 5}, 4,
                          {{{"L_search", "32"}, {"beam_width", "1"}}},
                          &result));
  Require(result.ids[0] == ids[12], "64-bit id mapping and strided query");
  Require(std::fabs(result.distances[0]) < 1e-6F,
          "canonical squared L2 distance");
  Require(result.counts[0] == 4,
          "neighbor count: " + std::to_string(result.counts[0]));
  Require(index->search({strided_query.data(), 1, 3, 5}, 4,
                        {{{"L_search", "3"}}}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "L_search smaller than k is rejected");
  Require(index->search({strided_query.data(), 1, 3, 5}, 1,
                        {{{"unknown", "1"}}}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "unknown query parameter is rejected");

  const std::vector<float> added_vector{-10.0F, 3.0F, 7.0F};
  const std::vector<std::int64_t> added_id{9'000'000'001LL};
  RequireOk(index->add({added_vector.data(), 1, 3, 0}, added_id));
  Require(index->stats().vector_count == kCount + 1, "add updates stats");
  Require(index->add({added_vector.data(), 1, 3, 0}, added_id).code() ==
              ann::StatusCode::kAlreadyExists,
          "add rejects an existing id");
  RequireOk(index->search({added_vector.data(), 1, 3, 0}, 1,
                          {{{"L_search", "32"}}}, &result));
  Require(result.ids[0] == added_id[0], "added vector is searchable");

  const std::vector<float> updated_vector{200.0F, -50.0F, 19.0F};
  RequireOk(index->upsert({updated_vector.data(), 1, 3, 0}, added_id));
  RequireOk(index->search({updated_vector.data(), 1, 3, 0}, 1,
                          {{{"L_search", "32"}}}, &result));
  Require(result.ids[0] == added_id[0] &&
              std::fabs(result.distances[0]) < 1e-5F,
          "upsert replaces the vector");

  RequireOk(index->remove(added_id));
  Require(index->stats().vector_count == kCount &&
              index->stats().deleted_count == 1,
          "delete updates stats");
  Require(index->remove(added_id).code() == ann::StatusCode::kNotFound,
          "delete rejects a missing id");
  RequireOk(index->search({updated_vector.data(), 1, 3, 0}, kCount + 3, {},
                          &result));
  Require(std::find(result.ids.begin(), result.ids.end(), added_id[0]) ==
              result.ids.end(),
          "deleted id is absent from search");
  Require(result.counts[0] == kCount && result.ids[kCount] == -1 &&
              std::isinf(result.distances[kCount]),
          "k larger than the collection is padded");

  const auto path = std::filesystem::temp_directory_path() /
                    ("ann_diskann_contract_" + std::to_string(::getpid()) +
                     ".index");
  RequireOk(index->save(path.string()));
  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == kCount &&
              loaded->stats().deleted_count == 1,
          "artifact restores index statistics");
  ann::SearchResult reloaded;
  RequireOk(loaded->search({strided_query.data(), 1, 3, 5}, 1, {},
                           &reloaded));
  Require(reloaded.ids[0] == ids[12], "nearest id after rebuild-on-load");

  auto wrong_spec = MakeSpec(4);
  std::unique_ptr<ann::VectorIndex> wrong_dimension;
  RequireOk(registry.create(wrong_spec, &wrong_dimension));
  Require(wrong_dimension->load(path.string()).code() ==
              ann::StatusCode::kFailedPrecondition,
          "artifact rejects a dimension mismatch");

  ExerciseMetric(registry, ann::Metric::kCosineDistance);
  ExerciseMetric(registry, ann::Metric::kNegativeInnerProduct);

  {
    std::fstream artifact(path,
                          std::ios::binary | std::ios::in | std::ios::out);
    artifact.seekg(-1, std::ios::end);
    char byte = 0;
    artifact.read(&byte, 1);
    Require(artifact.good(), "open artifact for corruption test");
    byte ^= 1;
    artifact.seekp(-1, std::ios::end);
    artifact.write(&byte, 1);
    Require(artifact.good(), "corrupt artifact payload");
  }
  std::unique_ptr<ann::VectorIndex> corrupted;
  RequireOk(registry.create(spec, &corrupted));
  Require(corrupted->load(path.string()).code() == ann::StatusCode::kIoError,
          "artifact rejects corrupted payload");

  auto invalid_params = MakeSpec();
  invalid_params.build_params["max_degree"] = "4";
  std::unique_ptr<ann::VectorIndex> invalid_index;
  RequireOk(registry.create(invalid_params, &invalid_index));
  Require(invalid_index->build({data.data(), kCount, 3, 0}, ids).code() ==
              ann::StatusCode::kInvalidArgument,
          "max_degree smaller than R is rejected");

  std::filesystem::remove(path);
  std::cout << "DiskANN3 worker contract checks passed\n";
  return 0;
}
