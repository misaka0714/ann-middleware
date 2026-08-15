#include "cuvs_rabitq_index.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ann/params.h"

namespace ann::cuvs_rabitq_adapter {
namespace {

static_assert(std::endian::native == std::endian::little,
              "worker protocol currently requires a little-endian host");

constexpr std::array<char, 8> kRequestMagic{'A', 'N', 'N', 'W', 'R', 'Q', '0',
                                             '1'};
constexpr std::array<char, 8> kResponseMagic{'A', 'N', 'N', 'W', 'R', 'S', '0',
                                              '1'};
constexpr std::string_view kWorkerIdentity =
    "cuvs-rabitq/26.08.00@90eaea0c7991f31b6130e28fe824e78b410e44fc";
constexpr std::uint32_t kProtocolVersion = 1;
constexpr std::uint32_t kHello = 1;
constexpr std::uint32_t kBuild = 2;
constexpr std::uint32_t kSearch = 3;
constexpr std::uint32_t kSave = 4;
constexpr std::uint32_t kLoad = 5;
constexpr std::size_t kMaximumMetadataBytes = 1U << 20;
constexpr std::uint64_t kMaximumFrameBytes = 1ULL << 40;
constexpr std::uint32_t kMaximumIvfLists = 1U << 24;
constexpr std::uint32_t kMaximumKmeansIterations = 1'000'000;
constexpr std::uint32_t kMaximumTrainPointsPerCluster = 10'000'000;

template <typename T>
void Append(std::vector<std::byte>* output, T value) {
  static_assert(std::is_integral_v<T> || std::is_floating_point_v<T>);
  const auto* bytes = reinterpret_cast<const std::byte*>(&value);
  output->insert(output->end(), bytes, bytes + sizeof(value));
}

template <typename T>
bool Read(std::span<const std::byte> input, std::size_t* offset, T* output) {
  static_assert(std::is_integral_v<T> || std::is_floating_point_v<T>);
  if (*offset > input.size() || input.size() - *offset < sizeof(T)) return false;
  std::memcpy(output, input.data() + *offset, sizeof(T));
  *offset += sizeof(T);
  return true;
}

Status ValidateParamNames(const Params& params,
                          std::initializer_list<std::string_view> allowed) {
  for (const auto& [key, value] : params) {
    (void)value;
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      return Status::Invalid("unknown cuVS RaBitQ parameter: " + key);
    }
  }
  return Status::Ok();
}

Status ParseMode(const Params& params, std::uint32_t* mode) {
  const auto value = GetParam(params, "mode", "quant4");
  if (value == "lut16") {
    *mode = 0;
  } else if (value == "lut32") {
    *mode = 1;
  } else if (value == "quant4") {
    *mode = 2;
  } else if (value == "quant8") {
    *mode = 3;
  } else {
    return Status::Invalid(
        "mode must be one of lut16, lut32, quant4, or quant8");
  }
  return Status::Ok();
}

std::span<const std::byte> AsBytes(std::string_view value) {
  return {reinterpret_cast<const std::byte*>(value.data()), value.size()};
}

}  // namespace

struct CuvsRaBitQIndex::Response {
  std::string metadata;
  std::vector<std::byte> data;
};

Capabilities GetCapabilities() {
  Capabilities result;
  result.features = static_cast<std::uint64_t>(Feature::kBuild) |
                    static_cast<std::uint64_t>(Feature::kSearch) |
                    static_cast<std::uint64_t>(Feature::kSave) |
                    static_cast<std::uint64_t>(Feature::kLoad) |
                    static_cast<std::uint64_t>(Feature::kTrainRequired) |
                    static_cast<std::uint64_t>(Feature::kGpu);
  result.metrics = {Metric::kL2Squared};
  result.dtypes = {DataType::kFloat32};
  return result;
}

CuvsRaBitQIndex::CuvsRaBitQIndex(IndexSpec spec) : spec_(std::move(spec)) {}

Capabilities CuvsRaBitQIndex::capabilities() const { return GetCapabilities(); }

Status CuvsRaBitQIndex::initialize() {
  std::lock_guard lock(mutex_);
  auto status = process_.start(
      ANN_CUVS_RABITQ_WORKER_EXECUTABLE,
      {"--device-id", std::to_string(spec_.device_id)});
  if (!status.ok()) return status;
  std::vector<std::byte> metadata;
  Append(&metadata, spec_.dimension);
  Append(&metadata, static_cast<std::uint32_t>(spec_.metric));
  status = send_request(kHello, metadata, 0);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kHello, 0, &response);
  if (!status.ok()) return status;
  return response.metadata == kWorkerIdentity
             ? Status::Ok()
             : Status::Backend("worker returned an incompatible identity");
}

Status CuvsRaBitQIndex::validate_data(
    MatrixView vectors, std::span<const std::int64_t> ids) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (vectors.rows == 0 || vectors.rows != ids.size()) {
    return Status::Invalid(
        "cuVS RaBitQ requires at least one vector and one id per vector");
  }
  if (vectors.rows > std::numeric_limits<std::uint32_t>::max() ||
      vectors.rows > std::numeric_limits<std::size_t>::max() /
                         spec_.dimension / sizeof(float)) {
    return Status::Invalid(
        "cuVS RaBitQ matrix dimensions exceed implementation limits");
  }
  std::unordered_set<std::int64_t> unique_ids;
  unique_ids.reserve(ids.size());
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0 || !unique_ids.insert(ids[row]).second) {
      return Status::Invalid(
          "cuVS RaBitQ ids must be unique and non-negative");
    }
    for (std::size_t column = 0; column < vectors.dimension; ++column) {
      if (!std::isfinite(vectors.row(row)[column])) {
        return Status::Invalid("vectors contain NaN or Inf");
      }
    }
  }
  return Status::Ok();
}

Status CuvsRaBitQIndex::send_request(
    std::uint32_t command, std::span<const std::byte> metadata,
    std::uint64_t data_bytes) const {
  if (metadata.size() > kMaximumMetadataBytes ||
      data_bytes > kMaximumFrameBytes) {
    return {StatusCode::kResourceExhausted,
            "worker request exceeds the configured frame limit"};
  }
  std::vector<std::byte> header;
  header.reserve(32);
  header.insert(header.end(),
                reinterpret_cast<const std::byte*>(kRequestMagic.data()),
                reinterpret_cast<const std::byte*>(kRequestMagic.data()) +
                    kRequestMagic.size());
  Append(&header, kProtocolVersion);
  Append(&header, command);
  Append(&header, static_cast<std::uint64_t>(metadata.size()));
  Append(&header, data_bytes);
  auto status = process_.write_all(header);
  if (!status.ok()) return status;
  return process_.write_all(metadata);
}

Status CuvsRaBitQIndex::receive_response(std::uint32_t command,
                                         std::size_t maximum_data,
                                         Response* response) const {
  if (response == nullptr) return Status::Invalid("response is required");
  std::array<std::byte, 36> header{};
  auto status = process_.read_all(header);
  if (!status.ok()) return status;
  if (std::memcmp(header.data(), kResponseMagic.data(),
                  kResponseMagic.size()) != 0) {
    process_.stop();
    return Status::Backend("worker returned an invalid response magic");
  }
  std::size_t offset = kResponseMagic.size();
  std::uint32_t version = 0;
  std::uint32_t response_command = 0;
  std::uint32_t status_code = 0;
  std::uint64_t metadata_bytes = 0;
  std::uint64_t data_bytes = 0;
  if (!Read(header, &offset, &version) ||
      !Read(header, &offset, &response_command) ||
      !Read(header, &offset, &status_code) ||
      !Read(header, &offset, &metadata_bytes) ||
      !Read(header, &offset, &data_bytes) || offset != header.size() ||
      version != kProtocolVersion || response_command != command) {
    process_.stop();
    return Status::Backend("worker returned an invalid response header");
  }
  if (metadata_bytes > kMaximumMetadataBytes || data_bytes > maximum_data ||
      metadata_bytes > std::numeric_limits<std::size_t>::max() ||
      data_bytes > std::numeric_limits<std::size_t>::max()) {
    process_.stop();
    return {StatusCode::kResourceExhausted,
            "worker response exceeds its operation limit"};
  }
  response->metadata.resize(static_cast<std::size_t>(metadata_bytes));
  status = process_.read_all(
      {reinterpret_cast<std::byte*>(response->metadata.data()),
       response->metadata.size()});
  if (!status.ok()) return status;
  response->data.resize(static_cast<std::size_t>(data_bytes));
  status = process_.read_all(response->data);
  if (!status.ok()) return status;
  if (status_code != static_cast<std::uint32_t>(StatusCode::kOk)) {
    if (status_code > static_cast<std::uint32_t>(StatusCode::kInternal)) {
      return {StatusCode::kInternal, "worker returned an unknown status code"};
    }
    return {static_cast<StatusCode>(status_code), response->metadata};
  }
  return Status::Ok();
}

Status CuvsRaBitQIndex::write_matrix(MatrixView matrix) const {
  if (matrix.rows == 0) return Status::Ok();
  const auto stride =
      matrix.row_stride == 0 ? matrix.dimension : matrix.row_stride;
  if (stride == matrix.dimension) {
    return process_.write_all(std::as_bytes(std::span<const float>(
        matrix.data, matrix.rows * matrix.dimension)));
  }
  for (std::size_t row = 0; row < matrix.rows; ++row) {
    auto status = process_.write_all(std::as_bytes(
        std::span<const float>(matrix.row(row), matrix.dimension)));
    if (!status.ok()) return status;
  }
  return Status::Ok();
}

Status CuvsRaBitQIndex::update_stats(const Response& response,
                                     std::uint64_t expected_count) {
  std::size_t offset = 0;
  IndexStats next;
  if (!Read(response.data, &offset, &next.vector_count) ||
      !Read(response.data, &offset, &next.deleted_count) ||
      !Read(response.data, &offset, &next.resident_bytes) ||
      offset != response.data.size() || next.vector_count == 0 ||
      next.deleted_count != 0 ||
      (expected_count != 0 && next.vector_count != expected_count)) {
    return Status::Backend("worker returned invalid index statistics");
  }
  stats_ = next;
  built_ = true;
  return Status::Ok();
}

Status CuvsRaBitQIndex::build(MatrixView vectors,
                              std::span<const std::int64_t> ids) {
  auto status = validate_data(vectors, ids);
  if (!status.ok()) return status;
  status = ValidateParamNames(
      spec_.build_params,
      {"n_lists", "bits_per_dim", "kmeans_n_iters",
       "max_train_points_per_cluster", "fast_quantize",
       "streaming_batch_size", "force_streaming"});
  if (!status.ok()) return status;

  const auto default_lists = static_cast<std::uint32_t>(std::min<std::size_t>(
      1024, std::max<std::size_t>(1, vectors.rows / 128)));
  std::uint32_t n_lists = default_lists;
  std::uint32_t bits_per_dim = 3;
  std::uint32_t kmeans_n_iters = 20;
  std::uint32_t max_train_points_per_cluster = 256;
  std::uint64_t streaming_batch_size = 100'000;
  bool fast_quantize = true;
  bool force_streaming = false;
  if (!(status = GetIntegerParam(spec_.build_params, "n_lists", n_lists,
                                 std::uint32_t{1}, &n_lists))
           .ok() ||
      !(status = GetIntegerParam(spec_.build_params, "bits_per_dim",
                                 bits_per_dim, std::uint32_t{1},
                                 &bits_per_dim))
           .ok() ||
      !(status = GetIntegerParam(spec_.build_params, "kmeans_n_iters",
                                 kmeans_n_iters, std::uint32_t{1},
                                 &kmeans_n_iters))
           .ok() ||
      !(status = GetIntegerParam(spec_.build_params,
                                 "max_train_points_per_cluster",
                                 max_train_points_per_cluster,
                                 std::uint32_t{1},
                                 &max_train_points_per_cluster))
           .ok() ||
      !(status = GetIntegerParam(spec_.build_params, "streaming_batch_size",
                                 streaming_batch_size, std::uint64_t{1},
                                 &streaming_batch_size))
           .ok() ||
      !(status = GetBoolParam(spec_.build_params, "fast_quantize", true,
                              &fast_quantize))
           .ok() ||
      !(status = GetBoolParam(spec_.build_params, "force_streaming", false,
                              &force_streaming))
           .ok()) {
    return status;
  }
  if (n_lists > vectors.rows || n_lists > kMaximumIvfLists ||
      bits_per_dim > 9 ||
      kmeans_n_iters > kMaximumKmeansIterations ||
      max_train_points_per_cluster > kMaximumTrainPointsPerCluster ||
      streaming_batch_size > std::numeric_limits<std::size_t>::max()) {
    return Status::Invalid(
        "cuVS RaBitQ requires n_lists <= vector count, bits_per_dim in "
        "[1,9], and build parameters within adapter resource limits");
  }

  const auto id_bytes = ids.size_bytes();
  const auto vector_bytes = vectors.rows * vectors.dimension * sizeof(float);
  if (id_bytes > std::numeric_limits<std::uint64_t>::max() - vector_bytes) {
    return Status::Invalid("build request size overflows uint64");
  }
  std::vector<std::byte> metadata;
  metadata.reserve(44);
  Append(&metadata, static_cast<std::uint64_t>(vectors.rows));
  Append(&metadata, n_lists);
  Append(&metadata, bits_per_dim);
  Append(&metadata, kmeans_n_iters);
  Append(&metadata, max_train_points_per_cluster);
  Append(&metadata, static_cast<std::uint32_t>(fast_quantize));
  Append(&metadata, streaming_batch_size);
  Append(&metadata, static_cast<std::uint32_t>(force_streaming));

  std::lock_guard lock(mutex_);
  status = send_request(kBuild, metadata, id_bytes + vector_bytes);
  if (!status.ok()) return status;
  status = process_.write_all(std::as_bytes(ids));
  if (!status.ok()) return status;
  status = write_matrix(vectors);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kBuild, 24, &response);
  if (!status.ok()) return status;
  return update_stats(response, vectors.rows);
}

Status CuvsRaBitQIndex::search(MatrixView queries, std::size_t k,
                               const SearchOptions& options,
                               SearchResult* result) const {
  if (result == nullptr) return Status::Invalid("search result is required");
  auto status = ValidateMatrix(queries, spec_.dimension);
  if (!status.ok()) return status;
  if (k == 0) return Status::Invalid("k must be greater than zero");
  if (queries.rows > static_cast<std::size_t>(
                         std::numeric_limits<std::int64_t>::max()) ||
      k > std::numeric_limits<std::uint32_t>::max() ||
      queries.rows > std::numeric_limits<std::size_t>::max() / k ||
      queries.rows > std::numeric_limits<std::size_t>::max() /
                         spec_.dimension / sizeof(float) ||
      queries.rows > std::numeric_limits<std::size_t>::max() /
                         sizeof(std::uint32_t)) {
    return Status::Invalid(
        "search result dimensions exceed implementation limits");
  }
  status = ValidateParamNames(options.query_params, {"n_probes", "mode"});
  if (!status.ok()) return status;
  std::uint32_t n_probes = 0;
  if (options.query_params.contains("n_probes") &&
      !(status = GetIntegerParam(options.query_params, "n_probes",
                                 std::uint32_t{1}, std::uint32_t{1},
                                 &n_probes))
           .ok()) {
    return status;
  }
  std::uint32_t mode = 0;
  status = ParseMode(options.query_params, &mode);
  if (!status.ok()) return status;
  for (std::size_t row = 0; row < queries.rows; ++row) {
    for (std::size_t column = 0; column < queries.dimension; ++column) {
      if (!std::isfinite(queries.row(row)[column])) {
        return Status::Invalid("queries contain NaN or Inf");
      }
    }
  }

  const auto value_count = queries.rows * k;
  if (value_count >
      (std::numeric_limits<std::size_t>::max() -
       queries.rows * sizeof(std::uint32_t)) /
          (sizeof(std::int64_t) + sizeof(float))) {
    return Status::Invalid("search response size overflows size_t");
  }
  const auto response_bytes = queries.rows * sizeof(std::uint32_t) +
                              value_count * sizeof(std::int64_t) +
                              value_count * sizeof(float);
  if (response_bytes > kMaximumFrameBytes) {
    return {StatusCode::kResourceExhausted,
            "search response exceeds the worker frame limit"};
  }

  result->query_count = queries.rows;
  result->k = k;
  result->ids.assign(value_count, -1);
  result->distances.assign(value_count,
                           std::numeric_limits<float>::infinity());
  result->counts.assign(queries.rows, 0);
  std::lock_guard lock(mutex_);
  if (!built_) {
    return {StatusCode::kFailedPrecondition, "index is not built"};
  }
  if (queries.rows == 0) return Status::Ok();
  std::vector<std::byte> metadata;
  Append(&metadata, static_cast<std::uint64_t>(queries.rows));
  Append(&metadata, static_cast<std::uint32_t>(k));
  Append(&metadata, n_probes);
  Append(&metadata, mode);
  const auto query_bytes = queries.rows * queries.dimension * sizeof(float);
  status = send_request(kSearch, metadata, query_bytes);
  if (!status.ok()) return status;
  status = write_matrix(queries);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kSearch, response_bytes, &response);
  if (!status.ok()) return status;
  if (response.data.size() != response_bytes) {
    return Status::Backend("worker returned an invalid search result size");
  }
  std::size_t offset = 0;
  const auto expected_count = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(k, stats_.vector_count));
  for (auto& count : result->counts) {
    if (!Read(response.data, &offset, &count) || count != expected_count) {
      return Status::Backend("worker returned an invalid neighbor count");
    }
  }
  for (auto& id : result->ids) {
    if (!Read(response.data, &offset, &id)) {
      return Status::Backend("worker returned truncated neighbor ids");
    }
  }
  for (auto& distance : result->distances) {
    if (!Read(response.data, &offset, &distance)) {
      return Status::Backend("worker returned truncated neighbor distances");
    }
  }
  for (std::size_t row = 0; row < queries.rows; ++row) {
    std::unordered_set<std::int64_t> unique;
    for (std::size_t rank = 0; rank < k; ++rank) {
      const auto value_offset = row * k + rank;
      if (rank < result->counts[row]) {
        if (result->ids[value_offset] < 0 ||
            !std::isfinite(result->distances[value_offset]) ||
            !unique.insert(result->ids[value_offset]).second ||
            (rank != 0 && result->distances[value_offset] <
                              result->distances[value_offset - 1])) {
          return Status::Backend("worker returned invalid neighbors");
        }
      } else if (result->ids[value_offset] != -1 ||
                 !std::isinf(result->distances[value_offset]) ||
                 result->distances[value_offset] < 0) {
        return Status::Backend("worker returned invalid result padding");
      }
    }
  }
  return offset == response.data.size()
             ? Status::Ok()
             : Status::Backend("worker returned trailing search data");
}

Status CuvsRaBitQIndex::save(const std::string& path) const {
  if (path.empty()) return Status::Invalid("path is required");
  std::lock_guard lock(mutex_);
  if (!built_) {
    return {StatusCode::kFailedPrecondition, "index is not built"};
  }
  auto status = send_request(kSave, AsBytes(path), 0);
  if (!status.ok()) return status;
  Response response;
  return receive_response(kSave, 0, &response);
}

Status CuvsRaBitQIndex::load(const std::string& path) {
  if (path.empty()) return Status::Invalid("path is required");
  std::lock_guard lock(mutex_);
  auto status = send_request(kLoad, AsBytes(path), 0);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kLoad, 24, &response);
  if (!status.ok()) return status;
  return update_stats(response);
}

IndexStats CuvsRaBitQIndex::stats() const {
  std::lock_guard lock(mutex_);
  return stats_;
}

}  // namespace ann::cuvs_rabitq_adapter
