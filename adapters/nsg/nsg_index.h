#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "ann/index.h"

namespace efanna2e {
class IndexNSG;
}

namespace ann::nsg_adapter {

Capabilities GetCapabilities();
Status CheckRuntimeRequirements();

class NsgIndex final : public VectorIndex {
 public:
  explicit NsgIndex(IndexSpec spec);
  ~NsgIndex() override;

  [[nodiscard]] const IndexSpec& spec() const override { return spec_; }
  [[nodiscard]] Capabilities capabilities() const override;
  Status build(MatrixView vectors, std::span<const std::int64_t> ids) override;
  Status search(MatrixView queries, std::size_t k, const SearchOptions& options,
                SearchResult* result) const override;
  Status save(const std::string& path) const override;
  Status load(const std::string& path) override;
  [[nodiscard]] IndexStats stats() const override;

 private:
  struct BuildSettings {
    std::size_t l{0};
    std::size_t r{0};
    std::size_t c{0};
    std::size_t l_search{0};
    std::size_t knn_k{0};
    std::size_t exact_knn_max_rows{0};
    std::string knn_graph_path;
  };

  Status ValidateInput(MatrixView vectors,
                       std::span<const std::int64_t> ids) const;
  Status ParseBuildSettings(std::size_t count, BuildSettings* output) const;
  Status ParseSearchL(const SearchOptions& options, std::size_t actual_k,
                      std::size_t* output) const;
  std::vector<float> PrepareMatrix(MatrixView matrix) const;
  Status WriteExactKnnGraph(const std::vector<float>& vectors,
                            std::size_t count, std::size_t degree,
                            const std::string& path) const;
  Status SaveMetadata(const std::string& path) const;

  IndexSpec spec_;
  std::size_t padded_dimension_{0};
  std::vector<float> vectors_;
  std::vector<std::int64_t> external_ids_;
  std::unique_ptr<efanna2e::IndexNSG> index_;
  std::size_t l_search_{0};
  mutable std::mutex mutex_;
};

}  // namespace ann::nsg_adapter
