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
    std::cerr << "NSG contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

ann::IndexSpec MakeSpec(ann::Metric metric) {
  ann::IndexSpec spec;
  spec.algorithm = "NSG";
  spec.implementation = "nsg";
  spec.dimension = 3;
  spec.metric = metric;
  spec.build_params = {{"L", "16"},
                       {"R", "8"},
                       {"C", "32"},
                       {"L_search", "32"},
                       {"knn_k", "16"}};
  return spec;
}

std::vector<float> MakeData(std::size_t count) {
  std::vector<float> data(count * 3);
  for (std::size_t row = 0; row < count; ++row) {
    const auto value = static_cast<float>(row);
    data[row * 3] = value;
    data[row * 3 + 1] = value * 0.25F + 1.0F;
    data[row * 3 + 2] = static_cast<float>((row * 7) % 11) * 0.1F;
  }
  return data;
}

std::vector<std::int64_t> MakeIds(std::size_t count) {
  std::vector<std::int64_t> ids(count);
  for (std::size_t row = 0; row < count; ++row) {
    ids[row] = 7'000'000'000LL + static_cast<std::int64_t>(row * 17);
  }
  return ids;
}

void WriteCompleteKnnGraph(const std::filesystem::path& path,
                           std::uint32_t count) {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  const auto degree = count - 1;
  for (std::uint32_t row = 0; row < count; ++row) {
    stream.write(reinterpret_cast<const char*>(&degree), sizeof(degree));
    for (std::uint32_t other = 0; other < count; ++other) {
      if (other != row) {
        stream.write(reinterpret_cast<const char*>(&other), sizeof(other));
      }
    }
  }
  Require(stream.good(), "write external fixed-degree kNN graph");
}

void ExerciseExternalKnnGraph(ann::PluginRegistry& registry) {
  constexpr std::size_t kCount = 8;
  const auto graph_path =
      std::filesystem::temp_directory_path() / "ann_nsg_contract.knng";
  WriteCompleteKnnGraph(graph_path, kCount);
  auto spec = MakeSpec(ann::Metric::kL2Squared);
  spec.build_params = {{"L", "8"},
                       {"R", "4"},
                       {"C", "8"},
                       {"L_search", "8"},
                       {"knn_graph_path", graph_path.string()}};
  const auto data = MakeData(kCount);
  const auto ids = MakeIds(kCount);
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, 3, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({data.data() + 4 * 3, 1, 3, 0}, 1, {}, &result));
  Require(result.ids[0] == ids[4], "external kNN graph build path");
  std::filesystem::remove(graph_path);
}

void ExerciseCosine(ann::PluginRegistry& registry) {
  auto spec = MakeSpec(ann::Metric::kCosineDistance);
  constexpr std::size_t kCount = 32;
  std::vector<float> data(kCount * 3);
  for (std::size_t row = 0; row < kCount; ++row) {
    const auto angle = static_cast<float>(row) * 0.08F;
    data[row * 3] = std::cos(angle);
    data[row * 3 + 1] = std::sin(angle);
    data[row * 3 + 2] = 0.25F;
  }
  const auto ids = MakeIds(kCount);
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, 3, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({data.data() + 9 * 3, 1, 3, 0}, 1, {}, &result));
  Require(result.ids[0] == ids[9], "cosine nearest id");
  Require(std::fabs(result.distances[0]) < 1e-5F,
          "canonical cosine distance");
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  std::srand(12345);
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  ann::Capabilities capabilities;
  RequireOk(registry.capabilities("nsg", "NSG", &capabilities));
  Require(capabilities.has(ann::Feature::kBuild), "build capability");
  Require(capabilities.has(ann::Feature::kSave), "save capability");
  Require(!capabilities.has(ann::Feature::kUpdate),
          "static NSG must not advertise updates");
  Require(!capabilities.has(ann::Feature::kConcurrentSearch),
          "upstream rand-based search must be serialized");
  Require(capabilities.metrics.size() == 2,
          "NSG must expose only L2 and normalized cosine");
  auto unsupported_spec = MakeSpec(ann::Metric::kNegativeInnerProduct);
  std::unique_ptr<ann::VectorIndex> unsupported;
  Require(registry.create(unsupported_spec, &unsupported).code() ==
              ann::StatusCode::kUnsupported,
          "negative inner product must not be advertised");

  constexpr std::size_t kCount = 32;
  auto spec = MakeSpec(ann::Metric::kL2Squared);
  const auto data = MakeData(kCount);
  const auto ids = MakeIds(kCount);
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, 3, 0}, ids));

  std::vector<float> query(data.begin() + 13 * 3, data.begin() + 14 * 3);
  query[0] += 0.1F;
  ann::SearchResult result;
  RequireOk(index->search({query.data(), 1, 3, 0}, 3,
                          {{{"L_search", "32"}}}, &result));
  Require(result.ids[0] == ids[13], "64-bit external id mapping");
  Require(std::fabs(result.distances[0] - 0.01F) < 1e-4F,
          "canonical squared L2 distance with padded dimension");
  Require(index->search({query.data(), 1, 3, 0}, 3,
                        {{{"L_search", "2"}}}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "L_search smaller than k is rejected");

  const std::vector<float> extra{9, 9, 9};
  const std::vector<std::int64_t> extra_id{123};
  Require(index->add({extra.data(), 1, 3, 0}, extra_id).code() ==
              ann::StatusCode::kUnsupported,
          "static NSG add must be unsupported");

  const auto path =
      std::filesystem::temp_directory_path() / "ann_nsg_contract.index";
  RequireOk(index->save(path.string()));
  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == kCount,
          "persistence vector count");

  ann::SearchResult reloaded;
  RequireOk(loaded->search({query.data(), 1, 3, 0}, kCount + 5, {},
                           &reloaded));
  Require(reloaded.ids[0] == ids[13], "nearest id after reload");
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

  ExerciseCosine(registry);
  ExerciseExternalKnnGraph(registry);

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

  auto invalid_spec = spec;
  invalid_spec.build_params["exact_knn_max_rows"] = "8";
  std::unique_ptr<ann::VectorIndex> limited;
  RequireOk(registry.create(invalid_spec, &limited));
  Require(limited->build({data.data(), kCount, 3, 0}, ids).code() ==
              ann::StatusCode::kInvalidArgument,
          "exact kNN fallback has an explicit safety limit");

  std::filesystem::remove(path);
  std::filesystem::remove(path.string() + ".annmeta");
  std::cout << "NSG plugin contract checks passed\n";
  return 0;
}
