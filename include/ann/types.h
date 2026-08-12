#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

namespace ann {

enum class DataType { kFloat32 };

// All public metrics use "smaller is closer" semantics.
enum class Metric {
  kL2Squared,
  kCosineDistance,
  kNegativeInnerProduct,
};

enum class DeviceType { kCpu, kCuda };

using Params = std::map<std::string, std::string>;

struct IndexSpec {
  std::string algorithm;
  std::string implementation;
  std::uint32_t dimension{0};
  DataType dtype{DataType::kFloat32};
  Metric metric{Metric::kL2Squared};
  DeviceType device{DeviceType::kCpu};
  std::int32_t device_id{0};
  Params build_params;
};

struct MatrixView {
  const float* data{nullptr};
  std::size_t rows{0};
  std::size_t dimension{0};
  // Number of float elements between adjacent rows. Zero means dimension.
  std::size_t row_stride{0};

  [[nodiscard]] const float* row(std::size_t index) const {
    const auto stride = row_stride == 0 ? dimension : row_stride;
    return data + index * stride;
  }
};

struct SearchOptions {
  Params query_params;
};

struct SearchResult {
  std::size_t query_count{0};
  std::size_t k{0};
  std::vector<std::int64_t> ids;
  std::vector<float> distances;
  std::vector<std::uint32_t> counts;
};

struct IndexStats {
  std::uint64_t vector_count{0};
  std::uint64_t deleted_count{0};
  std::uint64_t resident_bytes{0};
};

enum class Feature : std::uint64_t {
  kBuild = 1ULL << 0,
  kSearch = 1ULL << 1,
  kAdd = 1ULL << 2,
  kUpdate = 1ULL << 3,
  kDelete = 1ULL << 4,
  kSave = 1ULL << 5,
  kLoad = 1ULL << 6,
  kTrainRequired = 1ULL << 7,
  kNativeFilter = 1ULL << 8,
  kSparse = 1ULL << 9,
  kRangeSearch = 1ULL << 10,
  kGpu = 1ULL << 11,
  kConcurrentSearch = 1ULL << 12,
  kConcurrentSearchWrite = 1ULL << 13,
};

struct Capabilities {
  std::uint64_t features{0};
  std::vector<Metric> metrics;
  std::vector<DataType> dtypes;

  [[nodiscard]] bool has(Feature feature) const {
    return (features & static_cast<std::uint64_t>(feature)) != 0;
  }
};

constexpr std::uint64_t operator|(Feature lhs, Feature rhs) {
  return static_cast<std::uint64_t>(lhs) | static_cast<std::uint64_t>(rhs);
}

}  // namespace ann
