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
    std::cerr << "Faiss contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

void ExerciseTrainedFactory(ann::PluginRegistry& registry,
                            const std::string& algorithm) {
  ann::IndexSpec spec;
  spec.algorithm = algorithm;
  spec.implementation = "faiss";
  spec.dimension = 4;
  spec.metric = ann::Metric::kL2Squared;
  spec.build_params = {{"nlist", "4"}, {"nprobe", "4"},
                       {"pq_m", "2"}, {"nbits", "4"}};
  if (algorithm == "OPQ_IVF_PQ") spec.build_params["opq_m"] = "2";

  constexpr std::size_t kTrainingRows = 1024;
  std::vector<float> data(kTrainingRows * spec.dimension);
  std::vector<std::int64_t> ids(kTrainingRows);
  for (std::size_t row = 0; row < kTrainingRows; ++row) {
    ids[row] = static_cast<std::int64_t>(1000 + row);
    for (std::size_t column = 0; column < spec.dimension; ++column) {
      const auto phase = static_cast<float>((row + 1) * (column + 3));
      data[row * spec.dimension + column] =
          std::sin(phase * 0.017F) + std::cos(phase * 0.031F);
    }
  }

  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  RequireOk(index->build({data.data(), kTrainingRows, spec.dimension, 0}, ids));
  ann::SearchResult result;
  RequireOk(index->search({data.data(), 1, spec.dimension, 0}, 1, {}, &result));
  Require(result.counts[0] == 1 && result.ids[0] >= 0 &&
              std::isfinite(result.distances[0]),
          algorithm + " build/search smoke test");
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  ann::PluginRegistry registry;
  RequireOk(registry.load_plugin(argv[1]));

  for (const auto* algorithm : {"IVF_FLAT", "IVF_PQ", "OPQ_IVF_PQ"}) {
    ann::Capabilities capabilities;
    RequireOk(registry.capabilities("faiss", algorithm, &capabilities));
    Require(capabilities.has(ann::Feature::kTrainRequired),
            std::string(algorithm) + " training capability");
  }

  ann::IndexSpec spec;
  spec.algorithm = "IVF_FLAT";
  spec.implementation = "faiss";
  spec.dimension = 4;
  spec.metric = ann::Metric::kL2Squared;
  spec.build_params = {{"nlist", "2"}, {"nprobe", "1"}};

  std::unique_ptr<ann::VectorIndex> index;
  RequireOk(registry.create(spec, &index));
  const std::vector<float> data{
      0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0,
      0, 0, 0, 1, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0,
  };
  const std::vector<std::int64_t> ids{10, 20, 30, 40, 50, 60, 70, 80};
  RequireOk(index->build({data.data(), ids.size(), 4, 0}, ids));

  const std::vector<float> query{0.9F, 0.0F, 0.0F, 0.0F};
  ann::SearchResult result;
  RequireOk(index->search({query.data(), 1, 4, 0}, 2,
                          {{{"nprobe", "2"}}}, &result));
  Require(result.ids[0] == 20, "nearest id before mutation");
  Require(std::fabs(result.distances[0] - 0.01F) < 1e-4F,
          "canonical squared L2 distance");

  const std::vector<float> added{8, 8, 8, 8};
  const std::vector<std::int64_t> added_id{90};
  RequireOk(index->add({added.data(), 1, 4, 0}, added_id));
  RequireOk(index->remove(std::span<const std::int64_t>(ids.data() + 1, 1)));
  const std::vector<float> updated{9, 9, 9, 9};
  const std::vector<std::int64_t> updated_id{20};
  RequireOk(index->upsert({updated.data(), 1, 4, 0}, updated_id));
  Require(index->stats().vector_count == 9, "vector count after mutation");

  const auto path = std::filesystem::temp_directory_path() / "ann_faiss_contract.index";
  RequireOk(index->save(path.string()));
  std::unique_ptr<ann::VectorIndex> loaded;
  RequireOk(registry.create(spec, &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == 9, "persistence vector count");

  ann::SearchResult reloaded;
  RequireOk(loaded->search({updated.data(), 1, 4, 0}, 1,
                           {{{"nprobe", "2"}}}, &reloaded));
  Require(reloaded.ids[0] == 20, "nearest id after reload");

  auto wrong_spec = spec;
  wrong_spec.algorithm = "IVF_PQ";
  wrong_spec.build_params = {{"nlist", "2"}, {"pq_m", "2"}, {"nbits", "4"}};
  std::unique_ptr<ann::VectorIndex> wrong_algorithm;
  RequireOk(registry.create(wrong_spec, &wrong_algorithm));
  Require(wrong_algorithm->load(path.string()).code() ==
              ann::StatusCode::kFailedPrecondition,
          "persistence rejects an algorithm mismatch");
  std::filesystem::remove(path);
  std::filesystem::remove(path.string() + ".annmeta");

  ExerciseTrainedFactory(registry, "IVF_PQ");
  ExerciseTrainedFactory(registry, "OPQ_IVF_PQ");

  std::cout << "Faiss plugin contract checks passed\n";
  return 0;
}
