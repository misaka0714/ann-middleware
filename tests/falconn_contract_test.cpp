#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "ann/plugin_registry.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FALCONN contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

ann::IndexSpec MakeHyperplaneSpec(ann::Metric metric, std::uint32_t dimension) {
  ann::IndexSpec spec;
  spec.algorithm = "LSH";
  spec.implementation = "falconn";
  spec.dimension = dimension;
  spec.metric = metric;
  spec.build_params = {{"lsh_family", "hyperplane"},
                       {"k", "1"},
                       {"l", "16"},
                       {"num_probes", "32"},
                       {"num_setup_threads", "1"},
                       {"seed", "123456"},
                       {"storage_hash_table", "bit_packed_flat"}};
  return spec;
}

void ExerciseMetric(ann::PluginRegistry& registry, ann::Metric metric,
                    const std::vector<float>& data,
                    const std::vector<float>& query,
                    std::int64_t expected_id, float expected_distance) {
  auto spec = MakeHyperplaneSpec(metric, 2);
  const std::vector<std::int64_t> ids{101, 102, 103, 104, 105, 106};
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), ids.size(), 2, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({query.data(), 1, 2, 0}, 1, {}, &result));
  Require(result.ids[0] == expected_id, "metric nearest id");
  Require(std::fabs(result.distances[0] - expected_distance) < 1e-4F,
          "canonical metric distance");
}

void ExerciseCrossPolytope(ann::PluginRegistry& registry) {
  ann::IndexSpec spec;
  spec.algorithm = "LSH";
  spec.implementation = "falconn";
  spec.dimension = 4;
  spec.metric = ann::Metric::kCosineDistance;
  spec.build_params = {{"lsh_family", "cross_polytope"},
                       {"k", "1"},
                       {"l", "8"},
                       {"last_cp_dimension", "4"},
                       {"num_rotations", "1"},
                       {"num_probes", "64"},
                       {"num_setup_threads", "1"},
                       {"seed", "789"}};
  constexpr std::size_t kCount = 16;
  std::vector<float> data(kCount * 4);
  std::vector<std::int64_t> ids(kCount);
  for (std::size_t row = 0; row < kCount; ++row) {
    const auto angle = static_cast<float>(row) * 0.17F;
    data[row * 4] = std::cos(angle);
    data[row * 4 + 1] = std::sin(angle);
    data[row * 4 + 2] = 0.2F;
    data[row * 4 + 3] = -0.1F;
    ids[row] = 9'000'000'000LL + static_cast<std::int64_t>(row);
  }
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, 4, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({data.data() + 7 * 4, 1, 4, 0}, 1, {}, &result));
  Require(result.ids[0] == ids[7], "cross-polytope nearest id");
  Require(std::fabs(result.distances[0]) < 1e-5F,
          "cross-polytope cosine distance");
}

void ExerciseDefaults(ann::PluginRegistry& registry) {
  ann::IndexSpec spec;
  spec.algorithm = "LSH";
  spec.implementation = "falconn";
  spec.dimension = 5;
  spec.metric = ann::Metric::kL2Squared;
  constexpr std::size_t kCount = 16;
  std::vector<float> data(kCount * spec.dimension);
  std::vector<std::int64_t> ids(kCount);
  for (std::size_t row = 0; row < kCount; ++row) {
    for (std::size_t column = 0; column < spec.dimension; ++column) {
      data[row * spec.dimension + column] =
          static_cast<float>((row * 11 + column * 7) % 29) * 0.1F;
    }
    ids[row] = 5'000 + static_cast<std::int64_t>(row);
  }
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, spec.dimension, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search(
      {data.data() + 6 * spec.dimension, 1, spec.dimension, 0}, 1, {},
      &result));
  Require(result.ids[0] == ids[6], "default parameter nearest id");
}

void ExerciseStorageTables(ann::PluginRegistry& registry) {
  const std::vector<float> data{0, 0, 1, 0, 0, 1, 2, 2};
  const std::vector<std::int64_t> ids{10, 20, 30, 40};
  for (const std::string storage : {"flat", "stl", "linear_probing"}) {
    ann::IndexSpec spec;
    spec.algorithm = "LSH";
    spec.implementation = "falconn";
    spec.dimension = 2;
    spec.metric = ann::Metric::kL2Squared;
    spec.build_params = {{"lsh_family", "hyperplane"},
                         {"storage_hash_table", storage},
                         {"k", "1"},
                         {"l", "2"},
                         {"num_probes", "4"},
                         {"num_setup_threads", "1"},
                         {"seed", "42"}};
    std::unique_ptr<ann::VectorIndex> index;
    RequireOk(registry.create(spec, &index));
    RequireOk(index->build({data.data(), ids.size(), 2, 0}, ids));
    ann::SearchResult result;
    RequireOk(index->search({data.data() + 4, 1, 2, 0}, 1, {}, &result));
    Require(result.ids[0] == ids[2], storage + " storage nearest id");
  }
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  ann::Capabilities capabilities;
  RequireOk(registry.capabilities("falconn", "LSH", &capabilities));
  Require(capabilities.has(ann::Feature::kBuild), "build capability");
  Require(capabilities.has(ann::Feature::kSave), "save capability");
  Require(capabilities.has(ann::Feature::kConcurrentSearch),
          "independent query objects allow concurrent search");
  Require(!capabilities.has(ann::Feature::kUpdate),
          "static LSH must not advertise updates");

  auto spec = MakeHyperplaneSpec(ann::Metric::kL2Squared, 3);
  constexpr std::size_t kCount = 24;
  std::vector<float> data(kCount * 3);
  std::vector<std::int64_t> ids(kCount);
  for (std::size_t row = 0; row < kCount; ++row) {
    data[row * 3] = static_cast<float>(row);
    data[row * 3 + 1] = static_cast<float>((row * 5) % 13) * 0.2F;
    data[row * 3 + 2] = static_cast<float>((row * 7) % 17) * 0.1F;
    ids[row] = 8'000'000'000LL + static_cast<std::int64_t>(row * 19);
  }
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, 3, 0}, ids));

  std::vector<float> query(data.begin() + 11 * 3, data.begin() + 12 * 3);
  query[0] += 0.1F;
  ann::SearchResult result;
  RequireOk(index->search({query.data(), 1, 3, 0}, 3, {}, &result));
  Require(result.ids[0] == ids[11], "64-bit external id mapping");
  Require(std::fabs(result.distances[0] - 0.01F) < 1e-4F,
          "canonical squared L2 distance");

  ann::SearchResult limited;
  RequireOk(index->search({query.data(), 1, 3, 0}, 3,
                          {{{"max_num_candidates", "1"},
                            {"num_probes", "32"}}},
                          &limited));
  Require(limited.counts[0] <= 1, "query candidate limit");
  Require(index->search({query.data(), 1, 3, 0}, 1,
                        {{{"num_probes", "15"}}}, &limited)
              .code() == ann::StatusCode::kInvalidArgument,
          "num_probes smaller than table count is rejected");

  auto invalid_spec = spec;
  invalid_spec.build_params["num_rotations"] = "1";
  std::unique_ptr<ann::VectorIndex> invalid_index;
  RequireOk(registry.create(invalid_spec, &invalid_index));
  Require(invalid_index->build({data.data(), kCount, 3, 0}, ids).code() ==
              ann::StatusCode::kInvalidArgument,
          "cross-polytope parameters are rejected for hyperplane LSH");

  const std::vector<float> extra{9, 9, 9};
  const std::vector<std::int64_t> extra_id{123};
  Require(index->add({extra.data(), 1, 3, 0}, extra_id).code() ==
              ann::StatusCode::kUnsupported,
          "static LSH add must be unsupported");

  std::atomic<bool> concurrent_ok{true};
  std::vector<std::thread> threads;
  for (int worker = 0; worker < 8; ++worker) {
    threads.emplace_back([&] {
      for (int iteration = 0; iteration < 25; ++iteration) {
        ann::SearchResult concurrent;
        const auto status =
            index->search({query.data(), 1, 3, 0}, 1, {}, &concurrent);
        if (!status.ok() || concurrent.ids[0] != ids[11]) {
          concurrent_ok = false;
        }
      }
    });
  }
  for (auto& thread : threads) thread.join();
  Require(concurrent_ok, "concurrent query objects return stable results");

  const auto path =
      std::filesystem::temp_directory_path() / "ann_falconn_contract.index";
  RequireOk(index->save(path.string()));
  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == kCount,
          "persistence vector count");
  ann::SearchResult reloaded;
  RequireOk(loaded->search({query.data(), 1, 3, 0}, kCount + 4, {},
                           &reloaded));
  Require(reloaded.ids[0] == ids[11], "nearest id after rebuild-on-load");
  Require(reloaded.counts[0] == kCount && reloaded.ids[kCount] == -1 &&
              std::isinf(reloaded.distances[kCount]),
          "k larger than collection is padded");

  auto wrong_spec = spec;
  wrong_spec.dimension = 4;
  std::unique_ptr<ann::VectorIndex> wrong_dimension;
  RequireOk(registry.create(wrong_spec, &wrong_dimension));
  Require(wrong_dimension->load(path.string()).code() ==
              ann::StatusCode::kFailedPrecondition,
          "persistence rejects a dimension mismatch");

  auto wrong_metric_spec = spec;
  wrong_metric_spec.metric = ann::Metric::kCosineDistance;
  std::unique_ptr<ann::VectorIndex> wrong_metric;
  RequireOk(registry.create(wrong_metric_spec, &wrong_metric));
  Require(wrong_metric->load(path.string()).code() ==
              ann::StatusCode::kFailedPrecondition,
          "persistence rejects a metric mismatch");

  ExerciseMetric(registry, ann::Metric::kCosineDistance,
                 {1, 0, 0, 1, -1, 0, 0.8F, 0.2F, 0.2F, 0.8F, -0.5F, -0.5F},
                 {1, 0}, 101, 0.0F);
  ExerciseMetric(registry, ann::Metric::kNegativeInnerProduct,
                 {1, 0, 2, 0, -3, 0, 0, 1, 1, 1, -1, -1}, {1, 0}, 102,
                 -2.0F);
  ExerciseCrossPolytope(registry);
  ExerciseDefaults(registry);
  ExerciseStorageTables(registry);

  {
    std::fstream artifact(path, std::ios::binary | std::ios::in |
                                    std::ios::out);
    artifact.seekg(-1, std::ios::end);
    char byte = 0;
    artifact.read(&byte, 1);
    Require(artifact.good(), "open FALCONN artifact for checksum test");
    byte ^= 1;
    artifact.seekp(-1, std::ios::end);
    artifact.write(&byte, 1);
    Require(artifact.good(), "modify FALCONN artifact payload");
  }
  std::unique_ptr<ann::VectorIndex> corrupted;
  RequireOk(registry.create(spec, &corrupted));
  Require(corrupted->load(path.string()).code() == ann::StatusCode::kIoError,
          "persistence rejects a payload checksum mismatch");

  std::filesystem::remove(path);
  std::cout << "FALCONN plugin contract checks passed\n";
  return 0;
}
