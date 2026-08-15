#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "ann/status.h"
#include "ann/types.h"

namespace ann {

enum class VectorFileFormat {
  kAuto,
  kFvecs,
  kBvecs,
};

struct DatasetLoadOptions {
  // Zero loads every row in the file.
  std::size_t max_rows{0};
};

struct DenseDataset {
  std::size_t rows{0};
  std::size_t dimension{0};
  std::vector<float> values;

  [[nodiscard]] MatrixView view() const {
    return {values.data(), rows, dimension, 0};
  }
};

struct NeighborGroundTruth {
  std::size_t rows{0};
  std::size_t neighbors_per_query{0};
  std::vector<std::int64_t> ids;

  [[nodiscard]] std::span<const std::int64_t> row(std::size_t index) const {
    return {ids.data() + index * neighbors_per_query, neighbors_per_query};
  }
};

// Reads the conventional little-endian ANN benchmark formats. In fvecs and
// bvecs every row starts with an int32 dimension. The returned matrix always
// owns contiguous float32 values suitable for MatrixView.
Status LoadVectorDataset(const std::string& path,
                         VectorFileFormat format,
                         const DatasetLoadOptions& options,
                         DenseDataset* output);

// Reads an ivecs file. Every row starts with an int32 neighbor count followed
// by that many int32 vector IDs.
Status LoadIvecsGroundTruth(const std::string& path,
                            const DatasetLoadOptions& options,
                            NeighborGroundTruth* output);

Status ParseVectorFileFormat(const std::string& value,
                             VectorFileFormat* output);

}  // namespace ann
