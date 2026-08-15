#include "diskann_index.h"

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
#include <vector>

#include "ann/params.h"

namespace ann::diskann_adapter {
namespace {

static_assert(std::endian::native == std::endian::little,
              "worker protocol currently requires a little-endian host");

constexpr std::array<char, 8> kRequestMagic{'A', 'N', 'N', 'W', 'R', 'Q', '0',
                                             '1'};
constexpr std::array<char, 8> kResponseMagic{'A', 'N', 'N', 'W', 'R', 'S', '0',
                                              '1'};
constexpr std::string_view kWorkerIdentity =
    "diskann3/0.55.0@2bb3a533e41e409c23694502b8d7198e58d088ed";
constexpr std::uint32_t kProtocolVersion = 1;
constexpr std::uint32_t kHello = 1;
constexpr std::uint32_t kBuild = 2;
constexpr std::uint32_t kSearch = 3;
constexpr std::uint32_t kSave = 4;
constexpr std::uint32_t kLoad = 5;
constexpr std::uint32_t kAdd = 6;
constexpr std::uint32_t kUpsert = 7;
constexpr std::uint32_t kRemove = 8;
constexpr std::size_t kMaximumMetadataBytes = 1U << 20;
constexpr std::uint64_t kMaximumFrameBytes = 1ULL << 40;
constexpr std::uint32_t kMaximumGraphDegree = 1'000'000;
constexpr std::uint32_t kMaximumSearchList = 10'000'000;
constexpr std::uint32_t kMaximumBeamWidth = 1'000'000;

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
      return Status::Invalid("unknown DiskANN3 parameter: " + key);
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

struct DiskAnnIndex::Response {
  std::string metadata;
  std::vector<std::byte> data;
};

Capabilities GetCapabilities() {
  Capabilities result;
  result.features = static_cast<std::uint64_t>(Feature::kBuild) |
                    static_cast<std::uint64_t>(Feature::kSearch) |
                    static_cast<std::uint64_t>(Feature::kAdd) |
                    static_cast<std::uint64_t>(Feature::kUpdate) |
                    static_cast<std::uint64_t>(Feature::kDelete) |
                    static_cast<std::uint64_t>(Feature::kSave) |
                    static_cast<std::uint64_t>(Feature::kLoad);
  result.metrics = {Metric::kL2Squared, Metric::kCosineDistance,
                    Metric::kNegativeInnerProduct};
  result.dtypes = {DataType::kFloat32};
  return result;
}

DiskAnnIndex::DiskAnnIndex(IndexSpec spec) : spec_(std::move(spec)) {}

Capabilities DiskAnnIndex::capabilities() const { return GetCapabilities(); }

Status DiskAnnIndex::initialize() {
  std::lock_guard lock(mutex_);
  auto status = process_.start(ANN_DISKANN_WORKER_EXECUTABLE, {});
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

Status DiskAnnIndex::validate_data(
    MatrixView vectors, std::span<const std::int64_t> ids,
    std::size_t minimum_rows) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (vectors.rows < minimum_rows || vectors.rows != ids.size()) {
    return Status::Invalid("DiskANN3 requires one explicit id per vector");
  }
  if (vectors.rows > std::numeric_limits<std::uint32_t>::max() ||
      vectors.rows > std::numeric_limits<std::size_t>::max() /
                         spec_.dimension) {
    return Status::Invalid("DiskANN3 matrix exceeds implementation limits");
  }
  std::unordered_set<std::int64_t> unique_ids;
  unique_ids.reserve(ids.size());
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0 || !unique_ids.insert(ids[row]).second) {
      return Status::Invalid("DiskANN3 ids must be unique and non-negative");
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

Status DiskAnnIndex::send_request(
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

Status DiskAnnIndex::receive_response(std::uint32_t command,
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

Status DiskAnnIndex::write_matrix(MatrixView matrix) const {
  if (matrix.rows == 0) return Status::Ok();
  const auto stride = matrix.row_stride == 0 ? matrix.dimension
                                              : matrix.row_stride;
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

Status DiskAnnIndex::update_stats(const Response& response,
                                  std::uint64_t expected_count) {
  std::size_t offset = 0;
  IndexStats next;
  if (!Read(response.data, &offset, &next.vector_count) ||
      !Read(response.data, &offset, &next.deleted_count) ||
      !Read(response.data, &offset, &next.resident_bytes) ||
      offset != response.data.size() ||
      (expected_count != 0 && next.vector_count != expected_count)) {
    return Status::Backend("worker returned invalid index statistics");
  }
  stats_ = next;
  built_ = true;
  return Status::Ok();
}

Status DiskAnnIndex::build(MatrixView vectors,
                           std::span<const std::int64_t> ids) {
  auto status = validate_data(vectors, ids, 2);
  if (!status.ok()) return status;
  status = ValidateParamNames(
      spec_.build_params,
      {"R", "max_degree", "L_build", "L_search", "beam_width", "alpha",
       "max_vectors", "delete_search_l", "delete_search_k"});
  if (!status.ok()) return status;

  const auto default_r = static_cast<std::uint32_t>(
      std::min<std::size_t>(32, vectors.rows - 1));
  std::uint32_t r = default_r;
  status = GetIntegerParam(spec_.build_params, "R", r, std::uint32_t{1}, &r);
  if (!status.ok()) return status;
  if (r > kMaximumGraphDegree) {
    return Status::Invalid("R exceeds the DiskANN3 adapter limit");
  }
  std::uint32_t max_degree = static_cast<std::uint32_t>(
      std::ceil(static_cast<double>(r) * 1.3));
  std::uint32_t l_build = std::max<std::uint32_t>(50, r);
  std::uint32_t l_search = std::max<std::uint32_t>(50, r);
  std::uint32_t beam_width = 1;
  std::uint32_t delete_search_l = std::max<std::uint32_t>(50, r * 2);
  std::uint32_t delete_search_k = r;
  std::uint64_t max_vectors = vectors.rows;
  double alpha = 1.2;
  if (!(status = GetIntegerParam(spec_.build_params, "max_degree", max_degree,
                                 std::uint32_t{1}, &max_degree)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "L_build", l_build,
                                 std::uint32_t{1}, &l_build)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "L_search", l_search,
                                 std::uint32_t{1}, &l_search)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "beam_width", beam_width,
                                 std::uint32_t{1}, &beam_width)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "delete_search_l",
                                 delete_search_l, std::uint32_t{1},
                                 &delete_search_l)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "delete_search_k",
                                 delete_search_k, std::uint32_t{1},
                                 &delete_search_k)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "max_vectors",
                                 max_vectors, std::uint64_t{1},
                                 &max_vectors)).ok() ||
      !(status = GetDoubleParam(spec_.build_params, "alpha", alpha, 1.0,
                                2.0, &alpha)).ok()) {
    return status;
  }
  if (max_degree < r || max_vectors < vectors.rows ||
      max_vectors > std::numeric_limits<std::uint32_t>::max() ||
      delete_search_l < delete_search_k ||
      max_degree > kMaximumGraphDegree || l_build > kMaximumSearchList ||
      l_search > kMaximumSearchList ||
      delete_search_l > kMaximumSearchList ||
      delete_search_k > kMaximumSearchList ||
      beam_width > kMaximumBeamWidth) {
    return Status::Invalid(
        "DiskANN3 requires max_degree >= R, max_vectors >= vector count, "
        "delete_search_l >= delete_search_k, and parameters within adapter "
        "resource limits");
  }

  std::vector<std::byte> metadata;
  metadata.reserve(52);
  Append(&metadata, static_cast<std::uint64_t>(vectors.rows));
  Append(&metadata, r);
  Append(&metadata, max_degree);
  Append(&metadata, l_build);
  Append(&metadata, l_search);
  Append(&metadata, beam_width);
  Append(&metadata, delete_search_l);
  Append(&metadata, delete_search_k);
  Append(&metadata, max_vectors);
  Append(&metadata, alpha);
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
  status = receive_response(kBuild, 24, &response);
  if (!status.ok()) return status;
  return update_stats(response, vectors.rows);
}

Status DiskAnnIndex::search(MatrixView queries, std::size_t k,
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
  status =
      ValidateParamNames(options.query_params, {"L_search", "beam_width"});
  if (!status.ok()) return status;
  std::uint32_t l_search = 0;
  std::uint32_t beam_width = 0;
  if (options.query_params.contains("L_search") &&
      !(status = GetIntegerParam(options.query_params, "L_search",
                                 std::uint32_t{1}, std::uint32_t{1},
                                 &l_search)).ok()) {
    return status;
  }
  if (options.query_params.contains("beam_width") &&
      !(status = GetIntegerParam(options.query_params, "beam_width",
                                 std::uint32_t{1}, std::uint32_t{1},
                                 &beam_width)).ok()) {
    return status;
  }
  if (l_search != 0 && l_search < k) {
    return Status::Invalid("L_search must be greater than or equal to k");
  }
  if (l_search > kMaximumSearchList || beam_width > kMaximumBeamWidth) {
    return Status::Invalid("query parameters exceed DiskANN3 adapter limits");
  }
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
  Append(&metadata, l_search);
  Append(&metadata, beam_width);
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
                 !std::isinf(result->distances[value_offset])) {
        return Status::Backend("worker returned invalid result padding");
      }
    }
  }
  return offset == response.data.size()
             ? Status::Ok()
             : Status::Backend("worker returned trailing search data");
}

Status DiskAnnIndex::mutate(std::uint32_t command, MatrixView vectors,
                            std::span<const std::int64_t> ids) {
  auto status = validate_data(vectors, ids, 1);
  if (!status.ok()) return status;
  const auto id_bytes = ids.size_bytes();
  const auto vector_bytes = vectors.rows * vectors.dimension * sizeof(float);
  if (id_bytes > std::numeric_limits<std::uint64_t>::max() - vector_bytes) {
    return Status::Invalid("mutation request size overflows uint64");
  }
  std::vector<std::byte> metadata;
  Append(&metadata, static_cast<std::uint64_t>(vectors.rows));
  std::lock_guard lock(mutex_);
  if (!built_) {
    return {StatusCode::kFailedPrecondition, "index is not built"};
  }
  status = send_request(command, metadata, id_bytes + vector_bytes);
  if (!status.ok()) return status;
  status = process_.write_all(std::as_bytes(ids));
  if (!status.ok()) return status;
  status = write_matrix(vectors);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(command, 24, &response);
  if (!status.ok()) return status;
  return update_stats(response);
}

Status DiskAnnIndex::add(MatrixView vectors,
                         std::span<const std::int64_t> ids) {
  return mutate(kAdd, vectors, ids);
}

Status DiskAnnIndex::upsert(MatrixView vectors,
                            std::span<const std::int64_t> ids) {
  return mutate(kUpsert, vectors, ids);
}

Status DiskAnnIndex::remove(std::span<const std::int64_t> ids) {
  if (ids.empty()) return Status::Ok();
  if (ids.size() > std::numeric_limits<std::uint32_t>::max()) {
    return Status::Invalid("remove request exceeds implementation limits");
  }
  std::unordered_set<std::int64_t> unique;
  unique.reserve(ids.size());
  for (const auto id : ids) {
    if (id < 0 || !unique.insert(id).second) {
      return Status::Invalid("remove ids must be unique and non-negative");
    }
  }
  std::vector<std::byte> metadata;
  Append(&metadata, static_cast<std::uint64_t>(ids.size()));
  std::lock_guard lock(mutex_);
  if (!built_) {
    return {StatusCode::kFailedPrecondition, "index is not built"};
  }
  auto status = send_request(kRemove, metadata, ids.size_bytes());
  if (!status.ok()) return status;
  status = process_.write_all(std::as_bytes(ids));
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kRemove, 24, &response);
  if (!status.ok()) return status;
  return update_stats(response);
}

Status DiskAnnIndex::save(const std::string& path) const {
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

Status DiskAnnIndex::load(const std::string& path) {
  if (path.empty()) return Status::Invalid("path is required");
  std::lock_guard lock(mutex_);
  auto status = send_request(kLoad, AsBytes(path), 0);
  if (!status.ok()) return status;
  Response response;
  status = receive_response(kLoad, 24, &response);
  if (!status.ok()) return status;
  return update_stats(response);
}

IndexStats DiskAnnIndex::stats() const {
  std::lock_guard lock(mutex_);
  return stats_;
}

}  // namespace ann::diskann_adapter
