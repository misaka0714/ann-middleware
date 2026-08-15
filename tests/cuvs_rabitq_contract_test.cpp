#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include "ann/plugin_registry.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "cuVS RaBitQ contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

ann::IndexSpec MakeSpec(std::uint32_t dimension = 32) {
  ann::IndexSpec spec;
  spec.algorithm = "IVF_RABITQ";
  spec.implementation = "cuvs_rabitq";
  spec.dimension = dimension;
  spec.metric = ann::Metric::kL2Squared;
  spec.device = ann::DeviceType::kCuda;
  spec.device_id = 0;
  spec.build_params = {{"n_lists", "8"},
                       {"bits_per_dim", "5"},
                       {"kmeans_n_iters", "6"},
                       {"max_train_points_per_cluster", "64"},
                       {"fast_quantize", "true"},
                       {"streaming_batch_size", "64"},
                       {"force_streaming", "true"}};
  return spec;
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  ann::Capabilities capabilities;
  RequireOk(registry.capabilities("cuvs_rabitq", "IVF_RABITQ",
                                  &capabilities));
  Require(capabilities.has(ann::Feature::kBuild), "build capability");
  Require(capabilities.has(ann::Feature::kSearch), "search capability");
  Require(capabilities.has(ann::Feature::kSave), "save capability");
  Require(capabilities.has(ann::Feature::kLoad), "load capability");
  Require(capabilities.has(ann::Feature::kTrainRequired),
          "training capability");
  Require(capabilities.has(ann::Feature::kGpu), "GPU capability");
  Require(!capabilities.has(ann::Feature::kConcurrentSearch),
          "single CUDA worker stream must not advertise concurrent search");
  Require(capabilities.metrics ==
              std::vector<ann::Metric>{ann::Metric::kL2Squared},
          "only the verified L2 metric is advertised");

  auto cpu_spec = MakeSpec();
  cpu_spec.device = ann::DeviceType::kCpu;
  std::unique_ptr<ann::VectorIndex> cpu_index;
  Require(registry.create(cpu_spec, &cpu_index).code() ==
              ann::StatusCode::kInvalidArgument,
          "CPU placement is rejected");

  auto spec = MakeSpec();
  constexpr std::size_t kCount = 256;
  std::vector<float> data(kCount * spec.dimension);
  std::vector<std::int64_t> ids(kCount);
  std::uint32_t random = 0x12345678U;
  for (std::size_t row = 0; row < kCount; ++row) {
    for (std::size_t column = 0; column < spec.dimension; ++column) {
      random = random * 1664525U + 1013904223U;
      data[row * spec.dimension + column] =
          static_cast<float>(static_cast<std::int32_t>(random >> 8)) /
          static_cast<float>(1U << 23);
    }
    ids[row] = 7'000'000'000LL + static_cast<std::int64_t>(row * 37);
  }

  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, spec.dimension, 0}, ids));
  Require(index->stats().vector_count == kCount &&
              index->stats().deleted_count == 0,
          "worker index statistics");

  auto duplicate_ids = ids;
  duplicate_ids[1] = duplicate_ids[0];
  Require(index->build({data.data(), kCount, spec.dimension, 0},
                       duplicate_ids)
              .code() == ann::StatusCode::kInvalidArgument,
          "duplicate external ids are rejected");
  Require(index->stats().vector_count == kCount,
          "failed build preserves the prior index");

  constexpr std::size_t kQueryRow = 91;
  std::vector<float> strided_query(spec.dimension + 3, 123.0F);
  std::copy_n(data.data() + kQueryRow * spec.dimension, spec.dimension,
              strided_query.data());
  ann::SearchResult result;
  RequireOk(index->search(
      {strided_query.data(), 1, spec.dimension, spec.dimension + 3}, 10,
      {{{"n_probes", "8"}, {"mode", "lut32"}}}, &result));
  Require(result.query_count == 1 && result.k == 10 &&
              result.counts == std::vector<std::uint32_t>{10},
          "search result shape and count");
  Require(std::find(result.ids.begin(), result.ids.end(), ids[kQueryRow]) !=
              result.ids.end(),
          "self neighbor retains the caller's 64-bit id");
  Require(std::is_sorted(result.distances.begin(), result.distances.end()),
          "neighbors are distance sorted");
  for (const std::string mode : {"lut16", "quant4", "quant8"}) {
    ann::SearchResult mode_result;
    RequireOk(index->search(
        {strided_query.data(), 1, spec.dimension, spec.dimension + 3}, 3,
        {{{"n_probes", "8"}, {"mode", mode}}}, &mode_result));
    Require(mode_result.counts == std::vector<std::uint32_t>{3} &&
                std::is_sorted(mode_result.distances.begin(),
                               mode_result.distances.end()),
            mode + " search mode returns a valid result");
  }
  ann::SearchResult padded_result;
  RequireOk(index->search(
      {strided_query.data(), 1, spec.dimension, spec.dimension + 3},
      kCount + 4, {{{"n_probes", "8"}, {"mode", "lut32"}}},
      &padded_result));
  Require(padded_result.counts ==
              std::vector<std::uint32_t>{static_cast<std::uint32_t>(kCount)} &&
              std::all_of(padded_result.ids.end() - 4,
                          padded_result.ids.end(),
                          [](std::int64_t id) { return id == -1; }) &&
              std::all_of(padded_result.distances.end() - 4,
                          padded_result.distances.end(),
                          [](float distance) {
                            return std::isinf(distance) && distance > 0;
                          }),
          "k larger than the collection is padded");
  Require(index->search({strided_query.data(), 1, spec.dimension, 0}, 1,
                        {{{"n_probes", "9"}}}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "n_probes larger than n_lists is rejected");
  Require(index->search({strided_query.data(), 1, spec.dimension, 0}, 1,
                        {{{"mode", "unknown"}}}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "unknown search mode is rejected");
  auto non_finite_query = strided_query;
  non_finite_query[0] = std::numeric_limits<float>::quiet_NaN();
  Require(index->search({non_finite_query.data(), 1, spec.dimension, 0}, 1,
                        {}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "non-finite queries are rejected before entering CUDA");

  const auto path = std::filesystem::temp_directory_path() /
                    ("ann_cuvs_rabitq_contract_" +
                     std::to_string(::getpid()) + ".index");
  const auto sidecar = std::filesystem::path(path.string() + ".annmeta");
  RequireOk(index->save(path.string()));
  Require(std::filesystem::exists(path) && std::filesystem::exists(sidecar),
          "native index and checked metadata sidecar are published");

  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == kCount,
          "load restores vector count");
  ann::SearchResult loaded_result;
  RequireOk(loaded->search(
      {strided_query.data(), 1, spec.dimension, spec.dimension + 3}, 10,
      {{{"n_probes", "8"}, {"mode", "lut32"}}}, &loaded_result));
  Require(std::find(loaded_result.ids.begin(), loaded_result.ids.end(),
                    ids[kQueryRow]) != loaded_result.ids.end(),
          "external id map survives persistence");

  const auto resaved_path = std::filesystem::path(path.string() + ".resaved");
  const auto resaved_sidecar =
      std::filesystem::path(resaved_path.string() + ".annmeta");
  RequireOk(loaded->save(resaved_path.string()));
  std::unique_ptr<ann::VectorIndex> reloaded;
  RequireOk(registry.create(spec, &reloaded));
  RequireOk(reloaded->load(resaved_path.string()));
  ann::SearchResult reloaded_result;
  RequireOk(reloaded->search(
      {strided_query.data(), 1, spec.dimension, spec.dimension + 3}, 10,
      {{{"n_probes", "8"}, {"mode", "lut32"}}}, &reloaded_result));
  Require(std::find(reloaded_result.ids.begin(), reloaded_result.ids.end(),
                    ids[kQueryRow]) != reloaded_result.ids.end(),
          "a loaded index can be saved and loaded again");

  auto wrong_spec = MakeSpec(64);
  std::unique_ptr<ann::VectorIndex> wrong_dimension;
  RequireOk(registry.create(wrong_spec, &wrong_dimension));
  Require(wrong_dimension->load(path.string()).code() ==
              ann::StatusCode::kFailedPrecondition,
          "artifact rejects a dimension mismatch");

  {
    std::fstream artifact(sidecar,
                          std::ios::binary | std::ios::in | std::ios::out);
    artifact.seekg(-1, std::ios::end);
    char byte = 0;
    artifact.read(&byte, 1);
    Require(artifact.good(), "open metadata for corruption test");
    byte ^= 1;
    artifact.seekp(-1, std::ios::end);
    artifact.write(&byte, 1);
    Require(artifact.good(), "corrupt metadata checksum");
  }
  std::unique_ptr<ann::VectorIndex> corrupted;
  RequireOk(registry.create(spec, &corrupted));
  Require(corrupted->load(path.string()).code() == ann::StatusCode::kIoError,
          "artifact rejects a corrupted metadata sidecar");

  std::filesystem::remove(path);
  std::filesystem::remove(sidecar);
  std::filesystem::remove(resaved_path);
  std::filesystem::remove(resaved_sidecar);
  std::cout << "cuVS IVF-RaBitQ CUDA worker contract checks passed\n";
  return 0;
}
