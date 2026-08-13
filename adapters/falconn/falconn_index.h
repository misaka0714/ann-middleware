#pragma once

#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

#include "ann/index.h"

namespace ann::falconn_adapter {

Capabilities GetCapabilities();

class FalconnIndex final : public VectorIndex {
 public:
  explicit FalconnIndex(IndexSpec spec);
  ~FalconnIndex() override;

  [[nodiscard]] const IndexSpec& spec() const override { return spec_; }
  [[nodiscard]] Capabilities capabilities() const override;
  Status build(MatrixView vectors, std::span<const std::int64_t> ids) override;
  Status search(MatrixView queries, std::size_t k, const SearchOptions& options,
                SearchResult* result) const override;
  Status save(const std::string& path) const override;
  Status load(const std::string& path) override;
  [[nodiscard]] IndexStats stats() const override;

 private:
  struct BuildSettings;
  struct Impl;

  Status ValidateInput(MatrixView vectors,
                       std::span<const std::int64_t> ids) const;
  Status MakeSettings(std::size_t count, BuildSettings* output) const;
  Status ParseQuerySettings(const SearchOptions& options,
                            std::size_t* num_probes,
                            std::size_t* max_num_candidates) const;
  std::vector<float> PrepareMatrix(MatrixView matrix) const;
  Status ConstructImpl(const std::vector<float>& vectors, std::size_t count,
                       const BuildSettings& settings,
                       std::unique_ptr<Impl>* output) const;
  float Distance(const float* query, std::size_t internal_id) const;

  IndexSpec spec_;
  std::vector<float> vectors_;
  std::vector<std::int64_t> external_ids_;
  std::unique_ptr<Impl> impl_;
  std::size_t num_probes_{0};
  std::size_t max_num_candidates_{0};
  mutable std::shared_mutex mutex_;
};

}  // namespace ann::falconn_adapter
