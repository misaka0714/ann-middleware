#pragma once

#include <memory>
#include <shared_mutex>
#include <unordered_set>

#include <faiss/Index.h>

#include "ann/index.h"

namespace ann::faiss_adapter {

Status GetCapabilities(const std::string& algorithm, Capabilities* output);

class FaissIndex final : public VectorIndex {
 public:
  explicit FaissIndex(IndexSpec spec);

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
  Status MakeIndex();
  Status ValidateInput(MatrixView vectors, std::span<const std::int64_t> ids,
                       bool allow_existing) const;
  std::vector<float> PrepareMatrix(MatrixView matrix) const;
  Status AddUnlocked(MatrixView vectors, std::span<const std::int64_t> ids,
                     bool upsert);
  Status SaveMetadata(const std::string& path) const;
  Status LoadMetadata(const std::string& path);
  Status SetNProbe(std::size_t value) const;

  IndexSpec spec_;
  std::unique_ptr<faiss::Index> index_;
  std::unordered_set<std::int64_t> labels_;
  std::size_t nprobe_{16};
  mutable std::shared_mutex mutex_;
};

}  // namespace ann::faiss_adapter
