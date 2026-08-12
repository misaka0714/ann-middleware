#pragma once

#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "ann/index.h"

namespace ann::exact {

Capabilities GetCapabilities();

class ExactIndex final : public VectorIndex {
 public:
  explicit ExactIndex(IndexSpec spec) : spec_(std::move(spec)) {}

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
  float Distance(const float* lhs, const float* rhs) const;

  IndexSpec spec_;
  mutable std::shared_mutex mutex_;
  std::vector<float> vectors_;
  std::vector<std::int64_t> ids_;
  std::vector<std::uint8_t> active_;
  std::unordered_map<std::int64_t, std::size_t> positions_;
};

}  // namespace ann::exact
