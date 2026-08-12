#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ann/index_manager.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "contract failure: " << message << '\n';
    std::exit(1);
  }
}
void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 2, "plugin path argument is required");
  auto registry = std::make_shared<ann::PluginRegistry>();
  RequireOk(registry->load_plugin(argv[1]));
  Require(registry->implementations() == std::vector<std::string>{"exact"},
          "plugin registration");

  ann::Capabilities capabilities;
  RequireOk(registry->capabilities("exact", "EXACT_FLAT", &capabilities));
  Require(capabilities.has(ann::Feature::kBuild), "build capability");
  Require(capabilities.has(ann::Feature::kDelete), "delete capability");

  ann::IndexSpec spec;
  spec.algorithm = "EXACT_FLAT";
  spec.implementation = "exact";
  spec.dimension = 3;
  spec.metric = ann::Metric::kL2Squared;

  ann::IndexManager manager(registry);
  RequireOk(manager.create("contract", spec));
  Require(manager.create("contract", spec).code() == ann::StatusCode::kAlreadyExists,
          "duplicate index id must fail");

  std::vector<float> data{
      0.0F, 0.0F, 0.0F,
      1.0F, 0.0F, 0.0F,
      0.0F, 2.0F, 0.0F,
      0.0F, 0.0F, 3.0F,
  };
  std::vector<std::int64_t> ids{100, 200, 300, 400};
  RequireOk(manager.build("contract", {data.data(), 4, 3, 0}, ids));

  std::vector<float> queries{0.9F, 0.0F, 0.0F, 0.0F, 1.8F, 0.0F};
  ann::SearchResult result;
  RequireOk(manager.search("contract", {queries.data(), 2, 3, 0}, 3, {}, &result));
  Require(result.ids[0] == 200 && result.ids[3] == 300, "nearest ids");
  Require(std::fabs(result.distances[0] - 0.01F) < 1e-5F, "squared L2 semantics");

  std::shared_ptr<ann::VectorIndex> index;
  RequireOk(manager.get("contract", &index));
  const std::vector<float> added{1.0F, 1.0F, 1.0F};
  const std::vector<std::int64_t> added_id{500};
  RequireOk(index->add({added.data(), 1, 3, 0}, added_id));
  RequireOk(index->remove(std::span<const std::int64_t>(ids.data() + 1, 1)));
  Require(index->stats().vector_count == 4 && index->stats().deleted_count == 1,
          "stats after add/delete");

  const std::vector<float> replacement{9.0F, 9.0F, 9.0F};
  const std::vector<std::int64_t> replacement_id{200};
  RequireOk(index->upsert({replacement.data(), 1, 3, 0}, replacement_id));
  Require(index->stats().vector_count == 5 && index->stats().deleted_count == 0,
          "upsert resurrects a deleted id");

  const auto path = std::filesystem::temp_directory_path() / "ann_exact_contract.index";
  RequireOk(index->save(path.string()));

  RequireOk(manager.create("loaded", spec));
  std::shared_ptr<ann::VectorIndex> loaded;
  RequireOk(manager.get("loaded", &loaded));
  RequireOk(loaded->load(path.string()));
  Require(loaded->stats().vector_count == 5, "persistence vector count");
  std::filesystem::remove(path);

  ann::SearchResult padded;
  RequireOk(loaded->search({queries.data(), 1, 3, 0}, 10, {}, &padded));
  Require(padded.counts[0] == 5 && padded.ids[5] == -1 &&
              std::isinf(padded.distances[5]),
          "k larger than collection must be padded");

  ann::IndexSpec invalid = spec;
  invalid.dimension = 0;
  std::unique_ptr<ann::VectorIndex> ignored;
  Require(registry->create(invalid, &ignored).code() ==
              ann::StatusCode::kInvalidArgument,
          "invalid spec validation");

  std::cout << "all plugin contract checks passed\n";
  return 0;
}
