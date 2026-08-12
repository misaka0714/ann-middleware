#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "ann/index_manager.h"

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: ann_quickstart /path/to/libann_exact.so\n";
    return 2;
  }

  auto registry = std::make_shared<ann::PluginRegistry>();
  if (const auto status = registry->load_plugin(argv[1]); !status.ok()) {
    std::cerr << status.message() << '\n';
    return 1;
  }

  ann::IndexSpec spec;
  spec.algorithm = "EXACT_FLAT";
  spec.implementation = "exact";
  spec.dimension = 2;
  spec.metric = ann::Metric::kL2Squared;

  ann::IndexManager manager(registry);
  if (const auto status = manager.create("demo", spec); !status.ok()) {
    std::cerr << status.message() << '\n';
    return 1;
  }

  const std::vector<float> vectors{0.0F, 0.0F, 1.0F, 1.0F, 4.0F, 4.0F};
  const std::vector<std::int64_t> ids{10, 20, 30};
  if (const auto status = manager.build(
          "demo", {vectors.data(), ids.size(), spec.dimension, 0}, ids);
      !status.ok()) {
    std::cerr << status.message() << '\n';
    return 1;
  }

  const std::vector<float> query{0.9F, 1.1F};
  ann::SearchResult result;
  if (const auto status = manager.search(
          "demo", {query.data(), 1, spec.dimension, 0}, 2, {}, &result);
      !status.ok()) {
    std::cerr << status.message() << '\n';
    return 1;
  }

  for (std::size_t i = 0; i < result.counts[0]; ++i) {
    std::cout << "id=" << result.ids[i]
              << " distance=" << result.distances[i] << '\n';
  }
  return 0;
}
