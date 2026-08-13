#include "pynndescent_index.h"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <utility>

#include "ann/params.h"

namespace ann::pynndescent_adapter {
namespace {

static_assert(std::endian::native == std::endian::little,
              "worker protocol currently requires a little-endian host");

constexpr std::array<char, 8> kRequestMagic{'A', 'N', 'N', 'W', 'R', 'Q', '0',
                                             '1'};
constexpr std::array<char, 8> kResponseMagic{'A', 'N', 'N', 'W', 'R', 'S', '0',
                                              '1'};
constexpr std::uint32_t kProtocolVersion = 1;
constexpr std::uint32_t kHello = 1;
constexpr std::uint32_t kBuild = 2;
constexpr std::uint32_t kSearch = 3;
constexpr std::uint32_t kSave = 4;
constexpr std::uint32_t kLoad = 5;
constexpr std::size_t kMaximumMetadataBytes = 1U << 20;
constexpr std::uint64_t kMaximumRequestBytes = 1ULL << 40;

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
      return Status::Invalid("unknown PyNNDescent parameter: " + key);
    }
  }
  return Status::Ok();
}

Status GetDoubleParam(const Params& params, std::string_view key,
                      double default_value, double minimum, double maximum,
                      double* output) {
  const auto it = params.find(std::string(key));
  if (it == params.end()) {
    *output = default_value;
    return Status::Ok();
  }
  double value = 0.0;
  const auto* begin = it->second.data();
  const auto* end = begin + it->second.size();
  const auto parsed = std::from_chars(begin, end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(value) ||
      value < minimum || value > maximum) {
    return Status::Invalid("invalid floating-point parameter: " +
                           std::string(key));
  }
  *output = value;
  return Status::Ok();
}

std::span<const std::byte> AsBytes(std::string_view value) {
  return {reinterpret_cast<const std::byte*>(value.data()), value.size()};
}

}  // namespace

struct PyNNDescentIndex::Response {
  std::string metadata;
  std::vector<std::byte> data;
};

Capabilities GetCapabilities() {
  Capabilities result;
  result.features = static_cast<std::uint64_t>(Feature::kBuild) |
                    static_cast<std::uint64_t>(Feature::kSearch) |
                    static_cast<std::uint64_t>(Feature::kSave) |
                    static_cast<std::uint64_t>(Feature::kLoad);
  result.metrics = {Metric::kL2Squared, Metric::kCosineDistance};
  result.dtypes = {DataType::kFloat32};
  return result;
}

PyNNDescentIndex::PyNNDescentIndex(IndexSpec spec) : spec_(std::move(spec)) {}

Capabilities PyNNDescentIndex::capabilities() const { return GetCapabilities(); }

Status PyNNDescentIndex::initialize() {
  std::lock_guard lock(mutex_);
  auto status = process_.start(ANN_PYNNDESCENT_PYTHON_EXECUTABLE,
                               {"-u", ANN_PYNNDESCENT_WORKER_SCRIPT});
  if (!status.ok()) return status;
  std::vector<std::byte> metadata;
  Append(&metadata, spec_.dimension);
  Append(&metadata, static_cast<std::uint32_t>(spec_.metric));
  status = send_request(kHello, metadata, 0);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kHello, 0, &response);
  if (!status.ok()) return status;
  return response.metadata == "pynndescent/0.5.13"
             ? Status::Ok()
             : Status::Backend("worker returned an incompatible identity");
}

Status PyNNDescentIndex::validate_data(
    MatrixView vectors, std::span<const std::int64_t> ids) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (vectors.rows < 3 || vectors.rows != ids.size()) {
    return Status::Invalid(
        "PyNNDescent requires at least three vectors and one id per vector");
  }
  if (vectors.rows > std::numeric_limits<std::uint32_t>::max() ||
      vectors.rows > std::numeric_limits<std::size_t>::max() /
                         spec_.dimension) {
    return Status::Invalid(
        "PyNNDescent matrix dimensions exceed implementation limits");
  }
  std::unordered_set<std::int64_t> unique_ids;
  unique_ids.reserve(ids.size());
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0 || !unique_ids.insert(ids[row]).second) {
      return Status::Invalid(
          "PyNNDescent ids must be unique and non-negative");
    }
    double norm = 0.0;
    for (std::size_t column = 0; column < vectors.dimension; ++column) {
      const auto value = vectors.row(row)[column];
      if (!std::isfinite(value)) {
        return Status::Invalid("vectors contain NaN or Inf");
      }
      norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance && norm == 0.0) {
      return Status::Invalid("zero vectors are not allowed for cosine distance");
    }
  }
  return Status::Ok();
}

Status PyNNDescentIndex::send_request(
    std::uint32_t command, std::span<const std::byte> metadata,
    std::uint64_t data_bytes) const {
  if (metadata.size() > kMaximumMetadataBytes ||
      data_bytes > kMaximumRequestBytes) {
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

Status PyNNDescentIndex::receive_response(std::uint32_t command,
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

Status PyNNDescentIndex::write_matrix(MatrixView matrix) const {
  if (matrix.rows == 0) return Status::Ok();
  const auto stride = matrix.row_stride == 0 ? matrix.dimension
                                              : matrix.row_stride;
  if (stride == matrix.dimension) {
    const auto values = std::span<const float>(
        matrix.data, matrix.rows * matrix.dimension);
    return process_.write_all(std::as_bytes(values));
  }
  for (std::size_t row = 0; row < matrix.rows; ++row) {
    auto status = process_.write_all(std::as_bytes(
        std::span<const float>(matrix.row(row), matrix.dimension)));
    if (!status.ok()) return status;
  }
  return Status::Ok();
}

Status PyNNDescentIndex::update_stats(const Response& response,
                                      std::uint64_t expected_count) {
  std::size_t offset = 0;
  std::uint64_t count = 0;
  std::uint64_t resident = 0;
  if (!Read(response.data, &offset, &count) ||
      !Read(response.data, &offset, &resident) ||
      offset != response.data.size() || count < 3 ||
      (expected_count != 0 && count != expected_count)) {
    return Status::Backend("worker returned invalid index statistics");
  }
  vector_count_ = count;
  resident_bytes_ = resident;
  built_ = true;
  return Status::Ok();
}

Status PyNNDescentIndex::build(MatrixView vectors,
                               std::span<const std::int64_t> ids) {
  auto status = validate_data(vectors, ids);
  if (!status.ok()) return status;
  status = ValidateParamNames(
      spec_.build_params,
      {"n_neighbors", "n_trees", "leaf_size", "pruning_degree_multiplier",
       "diversify_probability", "max_candidates", "n_iters", "delta",
       "n_jobs", "max_rptree_depth", "random_state", "low_memory",
       "tree_init", "compressed"});
  if (!status.ok()) return status;

  const auto default_neighbors = static_cast<std::uint32_t>(
      std::min<std::size_t>(30, vectors.rows - 1));
  std::uint32_t neighbors = 0;
  std::int32_t n_trees = -1;
  std::int32_t leaf_size = -1;
  std::int32_t max_candidates = -1;
  std::int32_t n_iters = -1;
  std::int32_t n_jobs = 1;
  std::uint32_t max_depth = 200;
  std::int64_t random_state = 42;
  double pruning = 1.5;
  double diversify = 1.0;
  double delta = 0.001;
  bool low_memory = true;
  bool tree_init = true;
  bool compressed = false;
  if (!(status = GetIntegerParam(spec_.build_params, "n_neighbors",
                                 default_neighbors, std::uint32_t{2},
                                 &neighbors)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "n_jobs", n_jobs,
                                 std::int32_t{-1}, &n_jobs)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "max_rptree_depth",
                                 max_depth, std::uint32_t{1}, &max_depth)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "random_state",
                                 random_state, std::int64_t{0},
                                 &random_state)).ok() ||
      !(status = GetDoubleParam(spec_.build_params,
                                "pruning_degree_multiplier", pruning, 1.0,
                                100.0, &pruning)).ok() ||
      !(status = GetDoubleParam(spec_.build_params,
                                "diversify_probability", diversify, 0.0, 1.0,
                                &diversify)).ok() ||
      !(status = GetDoubleParam(spec_.build_params, "delta", delta, 0.0, 1.0,
                                &delta)).ok() ||
      !(status = GetBoolParam(spec_.build_params, "low_memory", low_memory,
                              &low_memory)).ok() ||
      !(status = GetBoolParam(spec_.build_params, "tree_init", tree_init,
                              &tree_init)).ok() ||
      !(status = GetBoolParam(spec_.build_params, "compressed", compressed,
                              &compressed)).ok()) {
    return status;
  }
  const auto parse_optional = [&](std::string_view key,
                                  std::int32_t* output) -> Status {
    if (!spec_.build_params.contains(std::string(key))) return Status::Ok();
    return GetIntegerParam(spec_.build_params, key, std::int32_t{1},
                           std::int32_t{1}, output);
  };
  if (!(status = parse_optional("n_trees", &n_trees)).ok() ||
      !(status = parse_optional("leaf_size", &leaf_size)).ok() ||
      !(status = parse_optional("max_candidates", &max_candidates)).ok() ||
      !(status = parse_optional("n_iters", &n_iters)).ok()) {
    return status;
  }
  if (neighbors >= vectors.rows) {
    return Status::Invalid("n_neighbors must be smaller than the vector count");
  }
  if (n_jobs == 0 || random_state > std::numeric_limits<std::int32_t>::max()) {
    return Status::Invalid("invalid PyNNDescent worker or random-state setting");
  }

  std::vector<std::byte> metadata;
  metadata.reserve(72);
  Append(&metadata, static_cast<std::uint64_t>(vectors.rows));
  Append(&metadata, neighbors);
  Append(&metadata, n_trees);
  Append(&metadata, leaf_size);
  Append(&metadata, max_candidates);
  Append(&metadata, n_iters);
  Append(&metadata, n_jobs);
  Append(&metadata, max_depth);
  Append(&metadata, random_state);
  Append(&metadata, pruning);
  Append(&metadata, diversify);
  Append(&metadata, delta);
  const std::uint32_t flags = (low_memory ? 1U : 0U) |
                              (tree_init ? 2U : 0U) |
                              (compressed ? 4U : 0U);
  Append(&metadata, flags);
  const auto id_bytes = ids.size_bytes();
  const auto vector_bytes = vectors.rows * vectors.dimension * sizeof(float);
  if (id_bytes > std::numeric_limits<std::uint64_t>::max() - vector_bytes) {
    return Status::Invalid("build request size overflows uint64");
  }

  std::lock_guard lock(mutex_);
  status = send_request(kBuild, metadata, id_bytes + vector_bytes);
  if (!status.ok()) return status;
  status = process_.write_all(std::as_bytes(ids));
  if (!status.ok()) return status;
  status = write_matrix(vectors);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kBuild, 16, &response);
  if (!status.ok()) return status;
  return update_stats(response, vectors.rows);
}

Status PyNNDescentIndex::search(MatrixView queries, std::size_t k,
                                const SearchOptions& options,
                                SearchResult* result) const {
  if (result == nullptr) return Status::Invalid("search result is required");
  auto status = ValidateMatrix(queries, spec_.dimension);
  if (!status.ok()) return status;
  if (k == 0) return Status::Invalid("k must be greater than zero");
  if (queries.rows > std::numeric_limits<std::uint32_t>::max() ||
      k > std::numeric_limits<std::uint32_t>::max() ||
      queries.rows > std::numeric_limits<std::size_t>::max() / k ||
      queries.rows > std::numeric_limits<std::size_t>::max() /
                         spec_.dimension) {
    return Status::Invalid("search result dimensions exceed implementation limits");
  }
  status = ValidateParamNames(options.query_params, {"epsilon"});
  if (!status.ok()) return status;
  double epsilon = 0.1;
  status = GetDoubleParam(options.query_params, "epsilon", epsilon, 0.0, 0.5,
                          &epsilon);
  if (!status.ok()) return status;
  for (std::size_t row = 0; row < queries.rows; ++row) {
    double norm = 0.0;
    for (std::size_t column = 0; column < queries.dimension; ++column) {
      const auto value = queries.row(row)[column];
      if (!std::isfinite(value)) {
        return Status::Invalid("queries contain NaN or Inf");
      }
      norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance && norm == 0.0) {
      return Status::Invalid("zero queries are not allowed for cosine distance");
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
  if (response_bytes > kMaximumRequestBytes) {
    return {StatusCode::kResourceExhausted,
            "search response exceeds the worker frame limit"};
  }

  result->query_count = queries.rows;
  result->k = k;
  result->ids.assign(queries.rows * k, -1);
  result->distances.assign(queries.rows * k,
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
  Append(&metadata, epsilon);
  const auto query_bytes =
      queries.rows * queries.dimension * sizeof(float);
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
  for (auto& count : result->counts) {
    if (!Read(response.data, &offset, &count) || count > k) {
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
    for (std::size_t rank = 0; rank < result->counts[row]; ++rank) {
      const auto value_offset = row * k + rank;
      if (result->ids[value_offset] < 0 ||
          !std::isfinite(result->distances[value_offset]) ||
          !unique.insert(result->ids[value_offset]).second) {
        return Status::Backend("worker returned invalid neighbors");
      }
    }
  }
  return offset == response.data.size()
             ? Status::Ok()
             : Status::Backend("worker returned trailing search data");
}

Status PyNNDescentIndex::save(const std::string& path) const {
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

Status PyNNDescentIndex::load(const std::string& path) {
  if (path.empty()) return Status::Invalid("path is required");
  std::lock_guard lock(mutex_);
  auto status = send_request(kLoad, AsBytes(path), 0);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kLoad, 16, &response);
  if (!status.ok()) return status;
  return update_stats(response);
}

IndexStats PyNNDescentIndex::stats() const {
  std::lock_guard lock(mutex_);
  return {vector_count_, 0, resident_bytes_};
}

}  // namespace ann::pynndescent_adapter
