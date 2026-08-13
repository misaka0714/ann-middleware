#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "ann/index.h"
#include "ann/worker_process.h"

namespace ann::pynndescent_adapter {

Capabilities GetCapabilities();

class PyNNDescentIndex final : public VectorIndex {
 public:
  explicit PyNNDescentIndex(IndexSpec spec);
  ~PyNNDescentIndex() override = default;

  Status initialize();
  [[nodiscard]] const IndexSpec& spec() const override { return spec_; }
  [[nodiscard]] Capabilities capabilities() const override;
  Status build(MatrixView vectors, std::span<const std::int64_t> ids) override;
  Status search(MatrixView queries, std::size_t k, const SearchOptions& options,
                SearchResult* result) const override;
  Status save(const std::string& path) const override;
  Status load(const std::string& path) override;
  [[nodiscard]] IndexStats stats() const override;

 private:
  struct Response;

  Status validate_data(MatrixView vectors,
                       std::span<const std::int64_t> ids) const;
  Status send_request(std::uint32_t command,
                      std::span<const std::byte> metadata,
                      std::uint64_t data_bytes) const;
  Status receive_response(std::uint32_t command, std::size_t maximum_data,
                          Response* response) const;
  Status write_matrix(MatrixView matrix) const;
  Status update_stats(const Response& response,
                      std::uint64_t expected_count = 0);

  IndexSpec spec_;
  mutable worker::Process process_;
  mutable std::mutex mutex_;
  std::uint64_t vector_count_{0};
  std::uint64_t resident_bytes_{0};
  bool built_{false};
};

}  // namespace ann::pynndescent_adapter
