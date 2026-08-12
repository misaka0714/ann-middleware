#pragma once

#include <memory>
#include <shared_mutex>
#include <string>
#include <vector>

#include "ann/index.h"

namespace similarity {
class Object;
template <typename>
class Index;
template <typename>
class Space;
}  // namespace similarity

namespace ann::nmslib_adapter {

Capabilities GetCapabilities();

class NswIndex final : public VectorIndex {
 public:
  explicit NswIndex(IndexSpec spec);
  ~NswIndex() override;

  [[nodiscard]] const IndexSpec& spec() const override { return spec_; }
  [[nodiscard]] Capabilities capabilities() const override;
  Status build(MatrixView vectors, std::span<const std::int64_t> ids) override;
  Status search(MatrixView queries, std::size_t k, const SearchOptions& options,
                SearchResult* result) const override;
  Status save(const std::string& path) const override;
  Status load(const std::string& path) override;
  [[nodiscard]] IndexStats stats() const override;

 private:
  Status ValidateInput(MatrixView vectors,
                       std::span<const std::int64_t> ids) const;
  Status ParseBuildParams(std::size_t* neighbors,
                          std::size_t* ef_construction,
                          std::size_t* thread_count,
                          std::size_t* ef_search,
                          std::string* algorithm_type) const;
  Status ParseQueryParams(const SearchOptions& options, std::size_t k,
                          std::size_t* ef_search,
                          std::string* algorithm_type) const;
  void ReplaceObjects(MatrixView vectors, std::span<const std::int64_t> ids);
  void ApplyQueryParams(std::size_t ef_search,
                        const std::string& algorithm_type) const;
  Status SaveMetadata(const std::string& path) const;
  Status LoadMetadata(const std::string& path);
  [[nodiscard]] std::string SpaceName() const;

  IndexSpec spec_;
  std::unique_ptr<similarity::Space<float>> space_;
  std::vector<std::unique_ptr<similarity::Object>> owned_objects_;
  std::vector<const similarity::Object*> data_;
  std::vector<std::int64_t> external_ids_;
  std::unique_ptr<similarity::Index<float>> index_;
  std::size_t ef_search_{10};
  std::string algorithm_type_{"old"};
  mutable std::shared_mutex mutex_;
};

}  // namespace ann::nmslib_adapter
