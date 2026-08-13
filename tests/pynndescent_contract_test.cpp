#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include "ann/plugin_registry.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "PyNNDescent contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

ann::IndexSpec MakeSpec(std::uint32_t dimension = 3) {
  ann::IndexSpec spec;
  spec.algorithm = "NN_DESCENT";
  spec.implementation = "pynndescent";
  spec.dimension = dimension;
  spec.metric = ann::Metric::kL2Squared;
  spec.build_params = {{"n_neighbors", "10"},
                       {"n_trees", "3"},
                       {"n_iters", "5"},
                       {"n_jobs", "1"},
                       {"random_state", "123456"},
                       {"low_memory", "true"}};
  return spec;
}

void ExerciseCosine(ann::PluginRegistry& registry) {
  auto spec = MakeSpec(4);
  spec.metric = ann::Metric::kCosineDistance;
  spec.build_params["n_neighbors"] = "6";
  spec.build_params["n_trees"] = "2";
  constexpr std::size_t kCount = 20;
  std::vector<float> data(kCount * spec.dimension);
  std::vector<std::int64_t> ids(kCount);
  for (std::size_t row = 0; row < kCount; ++row) {
    data[row * 4] = 1.0F + static_cast<float>(row) * 0.1F;
    data[row * 4 + 1] = static_cast<float>((row * 3) % 11) * 0.2F;
    data[row * 4 + 2] = 0.5F;
    data[row * 4 + 3] = -0.25F;
    ids[row] = 4'000'000'000LL + static_cast<std::int64_t>(row);
  }
  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kCount, spec.dimension, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({data.data() + 9 * 4, 1, 4, 0}, 1, {}, &result));
  Require(result.ids[0] == ids[9], "cosine nearest id");
  Require(std::fabs(result.distances[0]) < 1e-5F,
          "canonical cosine distance");
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  ann::Capabilities capabilities;
  RequireOk(
      registry.capabilities("pynndescent", "NN_DESCENT", &capabilities));
  Require(capabilities.has(ann::Feature::kBuild), "build capability");
  Require(capabilities.has(ann::Feature::kSave), "save capability");
  Require(!capabilities.has(ann::Feature::kUpdate),
          "static worker must not advertise updates");
  Require(!capabilities.has(ann::Feature::kConcurrentSearch),
          "single worker request stream serializes search");
  Require(capabilities.metrics.size() == 2,
          "only squared L2 and cosine are advertised");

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

  std::vector<float> strided_query{data[12 * 3], data[12 * 3 + 1],
                                   data[12 * 3 + 2], 99.0F, 100.0F};
  ann::SearchResult result;
  RequireOk(index->search({strided_query.data(), 1, 3, 5}, 4,
                          {{{"epsilon", "0.3"}}}, &result));
  Require(result.ids[0] == ids[12], "64-bit id mapping and strided query");
  Require(std::fabs(result.distances[0]) < 1e-6F,
          "canonical squared L2 distance");
  Require(result.counts[0] == 4, "neighbor count");
  Require(index->search({strided_query.data(), 1, 3, 5}, 1,
                        {{{"epsilon", "0.7"}}}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "epsilon outside [0, 0.5] is rejected");
  Require(index->search({strided_query.data(), 1, 3, 5}, 1,
                        {{{"unknown", "1"}}}, &result)
              .code() == ann::StatusCode::kInvalidArgument,
          "unknown query parameter is rejected");

  const std::vector<float> extra{1, 2, 3};
  const std::vector<std::int64_t> extra_id{42};
  Require(index->add({extra.data(), 1, 3, 0}, extra_id).code() ==
              ann::StatusCode::kUnsupported,
          "static worker add is unsupported");

  const auto path =
      std::filesystem::temp_directory_path() /
      ("ann_pynndescent_contract_" + std::to_string(::getpid()) + ".index");
  RequireOk(index->save(path.string()));
  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  ann::SearchResult reloaded;
  RequireOk(loaded->search({strided_query.data(), 1, 3, 5}, kCount + 3, {},
                           &reloaded));
  Require(reloaded.ids[0] == ids[12], "nearest id after rebuild-on-load");
  Require(reloaded.counts[0] == kCount && reloaded.ids[kCount] == -1 &&
              std::isinf(reloaded.distances[kCount]),
          "k larger than the collection is padded");

  auto wrong_spec = MakeSpec(4);
  std::unique_ptr<ann::VectorIndex> wrong_dimension;
  RequireOk(registry.create(wrong_spec, &wrong_dimension));
  Require(wrong_dimension->load(path.string()).code() ==
              ann::StatusCode::kFailedPrecondition,
          "artifact rejects a dimension mismatch");

  auto inner_product_spec = spec;
  inner_product_spec.metric = ann::Metric::kNegativeInnerProduct;
  std::unique_ptr<ann::VectorIndex> unsupported_metric;
  Require(registry.create(inner_product_spec, &unsupported_metric).code() ==
              ann::StatusCode::kUnsupported,
          "inner product is not misrepresented as angular dot search");

  ExerciseCosine(registry);

  {
    std::fstream artifact(path, std::ios::binary | std::ios::in |
                                    std::ios::out);
    // ZIP local header (30 bytes) + "metadata.json" (13 bytes).
    artifact.seekg(43, std::ios::beg);
    char byte = 0;
    artifact.read(&byte, 1);
    Require(artifact.good(), "open artifact for corruption test");
    byte ^= 1;
    artifact.seekp(43, std::ios::beg);
    artifact.write(&byte, 1);
    Require(artifact.good(), "corrupt artifact payload");
  }
  std::unique_ptr<ann::VectorIndex> corrupted;
  RequireOk(registry.create(spec, &corrupted));
  Require(corrupted->load(path.string()).code() == ann::StatusCode::kIoError,
          "artifact rejects corrupted payload");

  std::filesystem::remove(path);
  std::cout << "PyNNDescent worker contract checks passed\n";
  return 0;
}
