#pragma once

#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>

#include <hnswlib/hnswlib.h>

#include "ann/index.h"

namespace ann::hnsw {

Capabilities GetCapabilities();

class HnswlibIndex final : public VectorIndex {
 public:
  explicit HnswlibIndex(IndexSpec spec);

  [[nodiscard]] const IndexSpec& spec() const override { return spec_; }
  [[nodiscard]] Capabilities capabilities() const override;
  Status build(MatrixView vectors, std::span<const std::int64_t> ids) override;
  Status search(MatrixView queries, std::size_t k, const SearchOptions& options,
                SearchResult* result) const override;
  Status add(MatrixView vectors, std::span<const std::int64_t> ids) override;
  Status upsert(MatrixView vectors, std::span<const std::int64_t> ids) override;
  Status remove(std::span<const std::int64_t> ids) override;
  Status save(const std::string& path) const override;
  Status load(const std::string& path) override;
  [[nodiscard]] IndexStats stats() const override;

 private:
  Status ValidateInput(MatrixView vectors, std::span<const std::int64_t> ids,
                       bool allow_existing) const;
  std::vector<float> PrepareVector(const float* vector) const;
  Status AddUnlocked(MatrixView vectors, std::span<const std::int64_t> ids,
                     bool upsert);
  Status SaveMetadata(const std::string& path) const;
  Status LoadMetadata(const std::string& path);

  IndexSpec spec_;
  std::unique_ptr<hnswlib::SpaceInterface<float>> space_;
  std::unique_ptr<hnswlib::HierarchicalNSW<float>> index_;
  std::size_t max_elements_{0};
  std::size_t ef_search_{64};
  bool allow_replace_deleted_{true};
  std::unordered_set<std::int64_t> labels_;
  std::unordered_set<std::int64_t> deleted_;
  mutable std::shared_mutex mutex_;
};

}  // namespace ann::hnsw
