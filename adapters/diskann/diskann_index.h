#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>

#include "ann/index.h"
#include "ann/worker_process.h"

namespace ann::diskann_adapter {

Capabilities GetCapabilities();

class DiskAnnIndex final : public VectorIndex {
 public:
  explicit DiskAnnIndex(IndexSpec spec);
  ~DiskAnnIndex() override = default;

  Status initialize();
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
  struct Response;

  Status validate_data(MatrixView vectors,
                       std::span<const std::int64_t> ids,
                       std::size_t minimum_rows) const;
  Status send_request(std::uint32_t command,
                      std::span<const std::byte> metadata,
                      std::uint64_t data_bytes) const;
  Status receive_response(std::uint32_t command, std::size_t maximum_data,
                          Response* response) const;
  Status write_matrix(MatrixView matrix) const;
  Status mutate(std::uint32_t command, MatrixView vectors,
                std::span<const std::int64_t> ids);
  Status update_stats(const Response& response,
                      std::uint64_t expected_count = 0);

  IndexSpec spec_;
  mutable worker::Process process_;
  mutable std::mutex mutex_;
  IndexStats stats_;
  bool built_{false};
};

}  // namespace ann::diskann_adapter
