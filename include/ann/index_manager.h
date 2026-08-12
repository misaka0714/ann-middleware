#pragma once

#include <memory>
#include <shared_mutex>
#include <string>
#include <unordered_map>

#include "ann/plugin_registry.h"

namespace ann {

class IndexManager {
 public:
  explicit IndexManager(std::shared_ptr<PluginRegistry> registry);

  Status create(const std::string& index_id, const IndexSpec& spec);
  Status close(const std::string& index_id);
  Status get(const std::string& index_id, std::shared_ptr<VectorIndex>* output) const;

  Status build(const std::string& index_id, MatrixView vectors,
               std::span<const std::int64_t> ids);
  Status search(const std::string& index_id, MatrixView queries, std::size_t k,
                const SearchOptions& options, SearchResult* result) const;

 private:
  std::shared_ptr<PluginRegistry> registry_;
  mutable std::shared_mutex mutex_;
  std::unordered_map<std::string, std::shared_ptr<VectorIndex>> indexes_;
};

}  // namespace ann
