#pragma once

#include <span>
#include <string>

#include "ann/status.h"
#include "ann/types.h"

namespace ann {

class VectorIndex {
 public:
  virtual ~VectorIndex() = default;

  [[nodiscard]] virtual const IndexSpec& spec() const = 0;
  [[nodiscard]] virtual Capabilities capabilities() const = 0;

  virtual Status build(MatrixView vectors, std::span<const std::int64_t> ids) = 0;
  virtual Status search(MatrixView queries, std::size_t k,
                        const SearchOptions& options, SearchResult* result) const = 0;

  virtual Status add(MatrixView, std::span<const std::int64_t>) {
    return Status::Unsupported("add is not supported by this backend");
  }
  virtual Status upsert(MatrixView, std::span<const std::int64_t>) {
    return Status::Unsupported("upsert is not supported by this backend");
  }
  virtual Status remove(std::span<const std::int64_t>) {
    return Status::Unsupported("remove is not supported by this backend");
  }
  virtual Status save(const std::string&) const {
    return Status::Unsupported("save is not supported by this backend");
  }
  virtual Status load(const std::string&) {
    return Status::Unsupported("load is not supported by this backend");
  }
  [[nodiscard]] virtual IndexStats stats() const = 0;
};

Status ValidateSpec(const IndexSpec& spec, const Capabilities& capabilities);
Status ValidateMatrix(MatrixView matrix, std::uint32_t expected_dimension);

}  // namespace ann
