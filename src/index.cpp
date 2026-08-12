#include "ann/index.h"

#include <algorithm>
#include <limits>

namespace ann {

Status ValidateSpec(const IndexSpec& spec, const Capabilities& capabilities) {
  if (spec.algorithm.empty()) return Status::Invalid("algorithm is required");
  if (spec.implementation.empty()) return Status::Invalid("implementation is required");
  if (spec.dimension == 0) return Status::Invalid("dimension must be greater than zero");
  if (spec.device != DeviceType::kCpu && spec.device != DeviceType::kCuda) {
    return Status::Invalid("device type is invalid");
  }
  if (std::find(capabilities.metrics.begin(), capabilities.metrics.end(), spec.metric) ==
      capabilities.metrics.end()) {
    return Status::Unsupported("metric is not supported by this backend");
  }
  if (std::find(capabilities.dtypes.begin(), capabilities.dtypes.end(), spec.dtype) ==
      capabilities.dtypes.end()) {
    return Status::Unsupported("dtype is not supported by this backend");
  }
  if (spec.device == DeviceType::kCuda && !capabilities.has(Feature::kGpu)) {
    return Status::Unsupported("CUDA device is not supported by this backend");
  }
  return Status::Ok();
}

Status ValidateMatrix(MatrixView matrix, std::uint32_t expected_dimension) {
  if (matrix.rows > 0 && matrix.data == nullptr) {
    return Status::Invalid("matrix data is null");
  }
  if (matrix.dimension != expected_dimension) {
    return Status::Invalid("matrix dimension does not match index dimension");
  }
  if (matrix.row_stride != 0 && matrix.row_stride < matrix.dimension) {
    return Status::Invalid("matrix row stride is smaller than its dimension");
  }
  const auto stride = matrix.row_stride == 0 ? matrix.dimension : matrix.row_stride;
  if (matrix.rows > 1 && stride > std::numeric_limits<std::size_t>::max() /
                                     (matrix.rows - 1)) {
    return Status::Invalid("matrix row addressing overflows size_t");
  }
  return Status::Ok();
}

}  // namespace ann
