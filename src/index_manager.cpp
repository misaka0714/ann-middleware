#include "ann/index_manager.h"

#include <mutex>

namespace ann {

IndexManager::IndexManager(std::shared_ptr<PluginRegistry> registry)
    : registry_(std::move(registry)) {}

Status IndexManager::create(const std::string& index_id, const IndexSpec& spec) {
  if (index_id.empty()) return Status::Invalid("index_id is required");
  std::unique_ptr<VectorIndex> index;
  auto status = registry_->create(spec, &index);
  if (!status.ok()) return status;
  std::unique_lock lock(mutex_);
  if (indexes_.contains(index_id)) {
    return {StatusCode::kAlreadyExists, "index already exists: " + index_id};
  }
  indexes_.emplace(index_id, std::shared_ptr<VectorIndex>(std::move(index)));
  return Status::Ok();
}

Status IndexManager::close(const std::string& index_id) {
  std::unique_lock lock(mutex_);
  if (indexes_.erase(index_id) == 0) {
    return {StatusCode::kNotFound, "index not found: " + index_id};
  }
  return Status::Ok();
}

Status IndexManager::get(const std::string& index_id,
                         std::shared_ptr<VectorIndex>* output) const {
  if (output == nullptr) return Status::Invalid("output is required");
  std::shared_lock lock(mutex_);
  const auto it = indexes_.find(index_id);
  if (it == indexes_.end()) {
    return {StatusCode::kNotFound, "index not found: " + index_id};
  }
  *output = it->second;
  return Status::Ok();
}

Status IndexManager::build(const std::string& index_id, MatrixView vectors,
                           std::span<const std::int64_t> ids) {
  std::shared_ptr<VectorIndex> index;
  auto status = get(index_id, &index);
  return status.ok() ? index->build(vectors, ids) : status;
}

Status IndexManager::search(const std::string& index_id, MatrixView queries,
                            std::size_t k, const SearchOptions& options,
                            SearchResult* result) const {
  std::shared_ptr<VectorIndex> index;
  auto status = get(index_id, &index);
  return status.ok() ? index->search(queries, k, options, result) : status;
}

}  // namespace ann
