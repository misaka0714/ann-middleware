#include "nsg_index.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <unordered_set>
#include <utility>

#include <unistd.h>

#include <efanna2e/index_nsg.h>
#include <efanna2e/parameters.h>

#include "ann/params.h"

namespace ann::nsg_adapter {
namespace {

constexpr char kMetadataMagic[8] = {'A', 'N', 'N', 'N', 'S', 'G', '0', '1'};
constexpr std::uint32_t kMetadataVersion = 1;
constexpr std::size_t kAlignmentFloats = 8;
static_assert(sizeof(unsigned) == sizeof(std::uint32_t));

template <typename T>
bool Write(std::ofstream& stream, const T& value) {
  stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
  return stream.good();
}

template <typename T>
bool Read(std::ifstream& stream, T* value) {
  stream.read(reinterpret_cast<char*>(value), sizeof(*value));
  return stream.good();
}

Status ValidateParamNames(const Params& params,
                          std::initializer_list<std::string_view> allowed) {
  for (const auto& [key, value] : params) {
    (void)value;
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      return Status::Invalid("unknown NSG parameter: " + key);
    }
  }
  return Status::Ok();
}

Status HashFile(const std::string& path, std::uint64_t* output) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return {StatusCode::kIoError, "cannot read native NSG index"};
  constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::uint64_t hash = kFnvOffset;
  std::array<char, 64 * 1024> buffer{};
  while (stream) {
    stream.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const auto bytes = stream.gcount();
    for (std::streamsize i = 0; i < bytes; ++i) {
      hash ^= static_cast<unsigned char>(buffer[static_cast<std::size_t>(i)]);
      hash *= kFnvPrime;
    }
  }
  if (!stream.eof()) return {StatusCode::kIoError, "failed to hash NSG index"};
  *output = hash;
  return Status::Ok();
}

Status ValidateFixedKnnGraph(const std::string& path, std::size_t count) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return {StatusCode::kIoError, "cannot read NSG kNN graph"};
  std::uint32_t expected_degree = 0;
  for (std::size_t row = 0; row < count; ++row) {
    std::uint32_t degree = 0;
    if (!Read(stream, &degree)) {
      return {StatusCode::kIoError, "truncated NSG kNN graph"};
    }
    if (row == 0) expected_degree = degree;
    if (degree == 0 || degree >= count || degree != expected_degree) {
      return {StatusCode::kIoError,
              "NSG kNN graph must have one fixed, valid degree"};
    }
    std::unordered_set<std::uint32_t> neighbors;
    neighbors.reserve(degree);
    for (std::uint32_t rank = 0; rank < degree; ++rank) {
      std::uint32_t id = 0;
      if (!Read(stream, &id)) {
        return {StatusCode::kIoError, "truncated NSG kNN graph"};
      }
      if (id >= count || id == row || !neighbors.insert(id).second) {
        return {StatusCode::kIoError, "invalid node id in NSG kNN graph"};
      }
    }
  }
  char trailing = 0;
  stream.read(&trailing, 1);
  return stream.eof()
             ? Status::Ok()
             : Status(StatusCode::kIoError, "NSG kNN graph has trailing data");
}

Status ValidateNativeGraph(const std::string& path, std::size_t count) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return {StatusCode::kIoError, "cannot read native NSG index"};
  std::uint32_t width = 0;
  std::uint32_t entry_point = 0;
  if (!Read(stream, &width) || !Read(stream, &entry_point) || width == 0 ||
      width >= count || entry_point >= count) {
    return {StatusCode::kIoError, "invalid native NSG header"};
  }
  for (std::size_t row = 0; row < count; ++row) {
    std::uint32_t degree = 0;
    if (!Read(stream, &degree) || degree == 0 || degree > width ||
        degree >= count) {
      return {StatusCode::kIoError, "invalid native NSG adjacency list"};
    }
    std::unordered_set<std::uint32_t> neighbors;
    neighbors.reserve(degree);
    for (std::uint32_t rank = 0; rank < degree; ++rank) {
      std::uint32_t id = 0;
      if (!Read(stream, &id) || id >= count || id == row ||
          !neighbors.insert(id).second) {
        return {StatusCode::kIoError,
                "invalid node id in native NSG index"};
      }
    }
  }
  char trailing = 0;
  stream.read(&trailing, 1);
  return stream.eof()
             ? Status::Ok()
             : Status(StatusCode::kIoError, "native NSG index has trailing data");
}

class TemporaryFile {
 public:
  Status Create() {
    std::error_code error;
    const auto directory = std::filesystem::temp_directory_path(error);
    if (error) {
      return {StatusCode::kIoError, "cannot resolve temporary directory"};
    }
    auto pattern = (directory / "ann_nsg_knn_XXXXXX").string();
    std::vector<char> writable(pattern.begin(), pattern.end());
    writable.push_back('\0');
    const int descriptor = ::mkstemp(writable.data());
    if (descriptor < 0) {
      return {StatusCode::kIoError, "cannot create temporary NSG kNN graph"};
    }
    ::close(descriptor);
    path_ = writable.data();
    return Status::Ok();
  }

  ~TemporaryFile() {
    if (!path_.empty()) {
      std::error_code ignored;
      std::filesystem::remove(path_, ignored);
    }
  }

  [[nodiscard]] const std::string& path() const { return path_; }

 private:
  std::string path_;
};

float SquaredL2(const float* lhs, const float* rhs, std::size_t dimension) {
  double distance = 0.0;
  for (std::size_t column = 0; column < dimension; ++column) {
    const double difference = static_cast<double>(lhs[column]) - rhs[column];
    distance += difference * difference;
  }
  return static_cast<float>(distance);
}

}  // namespace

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

Status CheckRuntimeRequirements() {
#if (defined(__x86_64__) || defined(__i386__)) && \
    (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  if (!__builtin_cpu_supports("avx2")) {
    return Status::Unsupported("ZJULearning NSG requires an AVX2-capable CPU");
  }
  return Status::Ok();
#else
  return Status::Unsupported(
      "ZJULearning NSG is supported only on AVX2-capable x86 targets");
#endif
}

NsgIndex::NsgIndex(IndexSpec spec)
    : spec_(std::move(spec)),
      padded_dimension_((static_cast<std::size_t>(spec_.dimension) +
                         kAlignmentFloats - 1) /
                        kAlignmentFloats * kAlignmentFloats) {}

NsgIndex::~NsgIndex() = default;

Capabilities NsgIndex::capabilities() const { return GetCapabilities(); }

Status NsgIndex::ValidateInput(MatrixView vectors,
                               std::span<const std::int64_t> ids) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (vectors.rows < 2 || ids.size() != vectors.rows) {
    return Status::Invalid("NSG requires at least two vectors and one id per vector");
  }
  if (vectors.rows > std::numeric_limits<std::uint32_t>::max()) {
    return Status::Invalid("NSG supports at most UINT32_MAX vectors");
  }
  if (padded_dimension_ > std::numeric_limits<unsigned>::max()) {
    return Status::Invalid("NSG padded dimension exceeds the upstream limit");
  }
  if (vectors.rows > std::numeric_limits<std::size_t>::max() /
                         padded_dimension_) {
    return Status::Invalid("prepared NSG matrix size overflows size_t");
  }
  std::unordered_set<std::int64_t> unique_ids;
  unique_ids.reserve(ids.size());
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0 || !unique_ids.insert(ids[row]).second) {
      return Status::Invalid("NSG ids must be unique and non-negative");
    }
    double squared_norm = 0.0;
    for (std::size_t column = 0; column < vectors.dimension; ++column) {
      const auto value = vectors.row(row)[column];
      if (!std::isfinite(value)) {
        return Status::Invalid("vectors contain NaN or Inf");
      }
      squared_norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance && squared_norm == 0.0) {
      return Status::Invalid("zero vectors are not allowed for cosine distance");
    }
  }
  return Status::Ok();
}

Status NsgIndex::ParseBuildSettings(std::size_t count,
                                    BuildSettings* output) const {
  auto status = ValidateParamNames(
      spec_.build_params,
      {"L", "R", "C", "L_search", "knn_graph_path", "knn_k",
       "exact_knn_max_rows"});
  if (!status.ok()) return status;
  const auto default_l = std::min<std::size_t>(40, count);
  const auto default_r = std::min<std::size_t>(32, count - 1);
  if (!(status = GetIntegerParam(spec_.build_params, "L", default_l,
                                 std::size_t{1}, &output->l)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "R", default_r,
                                 std::size_t{1}, &output->r)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "C",
                                 std::max<std::size_t>(500, output->r),
                                 std::size_t{1}, &output->c)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "L_search", output->l,
                                 std::size_t{1}, &output->l_search)).ok() ||
      !(status = GetIntegerParam(
            spec_.build_params, "exact_knn_max_rows", std::size_t{10'000},
            std::size_t{2}, &output->exact_knn_max_rows)).ok()) {
    return status;
  }
  if (output->l > count || output->r >= count) {
    return Status::Invalid("NSG requires L <= vector count and R < vector count");
  }
  if (output->c < output->r) {
    return Status::Invalid("NSG requires C >= R");
  }
  if (output->c > std::numeric_limits<unsigned>::max()) {
    return Status::Invalid("NSG C exceeds the upstream UINT32 limit");
  }
  output->l_search = std::min(output->l_search, count);
  output->knn_graph_path = GetParam(spec_.build_params, "knn_graph_path", "");
  const auto default_knn_k =
      std::min(count - 1, std::max(output->l, output->r));
  status = GetIntegerParam(spec_.build_params, "knn_k", default_knn_k,
                           std::size_t{1}, &output->knn_k);
  if (!status.ok()) return status;
  if (output->knn_k >= count) {
    return Status::Invalid("NSG knn_k must be smaller than vector count");
  }
  if (!output->knn_graph_path.empty() &&
      spec_.build_params.contains("knn_k")) {
    return Status::Invalid("knn_k cannot be combined with knn_graph_path");
  }
  if (output->knn_graph_path.empty() && count > output->exact_knn_max_rows) {
    return Status::Invalid(
        "NSG exact kNN fallback row limit exceeded; provide knn_graph_path or "
        "raise exact_knn_max_rows explicitly");
  }
  return Status::Ok();
}

Status NsgIndex::ParseSearchL(const SearchOptions& options,
                              std::size_t actual_k,
                              std::size_t* output) const {
  auto status = ValidateParamNames(options.query_params, {"L_search"});
  if (!status.ok()) return status;
  std::size_t requested = l_search_;
  status = GetIntegerParam(options.query_params, "L_search", l_search_,
                           std::size_t{1}, &requested);
  if (!status.ok()) return status;
  requested = std::min(requested, external_ids_.size());
  if (requested < actual_k) {
    return Status::Invalid("NSG L_search must be at least the returned neighbor count");
  }
  *output = requested;
  return Status::Ok();
}

std::vector<float> NsgIndex::PrepareMatrix(MatrixView matrix) const {
  std::vector<float> output(matrix.rows * padded_dimension_, 0.0F);
  for (std::size_t row = 0; row < matrix.rows; ++row) {
    auto* target = output.data() + row * padded_dimension_;
    std::copy_n(matrix.row(row), matrix.dimension, target);
    if (spec_.metric == Metric::kCosineDistance) {
      double squared_norm = 0.0;
      for (std::size_t column = 0; column < matrix.dimension; ++column) {
        squared_norm += static_cast<double>(target[column]) * target[column];
      }
      const auto inverse = static_cast<float>(1.0 / std::sqrt(squared_norm));
      for (std::size_t column = 0; column < matrix.dimension; ++column) {
        target[column] *= inverse;
      }
    }
  }
  return output;
}

Status NsgIndex::WriteExactKnnGraph(const std::vector<float>& vectors,
                                    std::size_t count, std::size_t degree,
                                    const std::string& path) const {
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) {
    return {StatusCode::kIoError, "cannot write temporary NSG kNN graph"};
  }
  std::vector<std::pair<float, std::uint32_t>> candidates;
  candidates.reserve(count - 1);
  const auto encoded_degree = static_cast<std::uint32_t>(degree);
  for (std::size_t row = 0; row < count; ++row) {
    candidates.clear();
    const auto* source = vectors.data() + row * padded_dimension_;
    for (std::size_t other = 0; other < count; ++other) {
      if (other == row) continue;
      candidates.emplace_back(
          SquaredL2(source, vectors.data() + other * padded_dimension_,
                    padded_dimension_),
          static_cast<std::uint32_t>(other));
    }
    std::partial_sort(candidates.begin(), candidates.begin() + degree,
                      candidates.end());
    if (!Write(stream, encoded_degree)) {
      return {StatusCode::kIoError, "failed to write NSG kNN graph degree"};
    }
    for (std::size_t rank = 0; rank < degree; ++rank) {
      if (!Write(stream, candidates[rank].second)) {
        return {StatusCode::kIoError, "failed to write NSG kNN graph node"};
      }
    }
  }
  return stream.good()
             ? Status::Ok()
             : Status(StatusCode::kIoError, "failed to write NSG kNN graph");
}

Status NsgIndex::build(MatrixView vectors,
                       std::span<const std::int64_t> ids) {
  std::lock_guard lock(mutex_);
  auto status = ValidateInput(vectors, ids);
  if (!status.ok()) return status;
  BuildSettings settings;
  status = ParseBuildSettings(vectors.rows, &settings);
  if (!status.ok()) return status;

  auto prepared = PrepareMatrix(vectors);
  TemporaryFile temporary_graph;
  std::string graph_path = settings.knn_graph_path;
  if (graph_path.empty()) {
    status = temporary_graph.Create();
    if (!status.ok()) return status;
    graph_path = temporary_graph.path();
    status = WriteExactKnnGraph(prepared, vectors.rows, settings.knn_k,
                                graph_path);
    if (!status.ok()) return status;
  }
  status = ValidateFixedKnnGraph(graph_path, vectors.rows);
  if (!status.ok()) return status;

  auto new_index = std::make_unique<efanna2e::IndexNSG>(
      padded_dimension_, vectors.rows, efanna2e::L2, nullptr);
  efanna2e::Parameters parameters;
  parameters.Set<unsigned>("L", static_cast<unsigned>(settings.l));
  parameters.Set<unsigned>("R", static_cast<unsigned>(settings.r));
  parameters.Set<unsigned>("C", static_cast<unsigned>(settings.c));
  parameters.Set<std::string>("nn_graph_path", graph_path);
  new_index->Build(vectors.rows, prepared.data(), parameters);

  index_.reset();
  vectors_ = std::move(prepared);
  external_ids_.assign(ids.begin(), ids.end());
  index_ = std::move(new_index);
  l_search_ = settings.l_search;
  return Status::Ok();
}

Status NsgIndex::search(MatrixView queries, std::size_t k,
                        const SearchOptions& options,
                        SearchResult* result) const {
  if (result == nullptr) return Status::Invalid("search result is required");
  auto status = ValidateMatrix(queries, spec_.dimension);
  if (!status.ok()) return status;
  if (k == 0) return Status::Invalid("k must be greater than zero");
  if (queries.rows > std::numeric_limits<std::size_t>::max() / k) {
    return Status::Invalid("search result size overflows size_t");
  }
  for (std::size_t row = 0; row < queries.rows; ++row) {
    double squared_norm = 0.0;
    for (std::size_t column = 0; column < queries.dimension; ++column) {
      const auto value = queries.row(row)[column];
      if (!std::isfinite(value)) {
        return Status::Invalid("queries contain NaN or Inf");
      }
      squared_norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance && squared_norm == 0.0) {
      return Status::Invalid("zero queries are not allowed for cosine distance");
    }
  }

  std::lock_guard lock(mutex_);
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  const auto actual_k = std::min(k, external_ids_.size());
  std::size_t requested_l = 0;
  status = ParseSearchL(options, actual_k, &requested_l);
  if (!status.ok()) return status;
  const auto prepared_queries = PrepareMatrix(queries);

  result->query_count = queries.rows;
  result->k = k;
  result->ids.assign(queries.rows * k, -1);
  result->distances.assign(queries.rows * k,
                           std::numeric_limits<float>::infinity());
  result->counts.assign(queries.rows, 0);
  efanna2e::Parameters parameters;
  parameters.Set<unsigned>("L_search", static_cast<unsigned>(requested_l));
  std::vector<unsigned> internal_ids(actual_k);
  std::vector<std::pair<float, std::int64_t>> candidates;
  candidates.reserve(actual_k);
  for (std::size_t query = 0; query < queries.rows; ++query) {
    index_->Search(prepared_queries.data() + query * padded_dimension_,
                   vectors_.data(), actual_k, parameters, internal_ids.data());
    candidates.clear();
    std::unordered_set<unsigned> unique;
    unique.reserve(actual_k);
    for (const auto internal_id : internal_ids) {
      if (internal_id >= external_ids_.size() ||
          !unique.insert(internal_id).second) {
        return Status::Backend("NSG returned an invalid internal id");
      }
      auto distance = SquaredL2(
          prepared_queries.data() + query * padded_dimension_,
          vectors_.data() + static_cast<std::size_t>(internal_id) *
                                padded_dimension_,
          padded_dimension_);
      if (spec_.metric == Metric::kCosineDistance) distance *= 0.5F;
      candidates.emplace_back(distance, external_ids_[internal_id]);
    }
    std::sort(candidates.begin(), candidates.end());
    result->counts[query] = static_cast<std::uint32_t>(candidates.size());
    for (std::size_t rank = 0; rank < candidates.size(); ++rank) {
      const auto offset = query * k + rank;
      result->distances[offset] = candidates[rank].first;
      result->ids[offset] = candidates[rank].second;
    }
  }
  return Status::Ok();
}

Status NsgIndex::SaveMetadata(const std::string& path) const {
  std::uint64_t native_hash = 0;
  auto status = HashFile(path, &native_hash);
  if (!status.ok()) return status;
  std::ofstream stream(path + ".annmeta", std::ios::binary | std::ios::trunc);
  if (!stream) return {StatusCode::kIoError, "cannot write NSG metadata"};
  const auto metric = static_cast<std::uint32_t>(spec_.metric);
  const auto padded_dimension = static_cast<std::uint32_t>(padded_dimension_);
  const auto count = static_cast<std::uint64_t>(external_ids_.size());
  const auto l_search = static_cast<std::uint64_t>(l_search_);
  stream.write(kMetadataMagic, sizeof(kMetadataMagic));
  if (!Write(stream, kMetadataVersion) || !Write(stream, spec_.dimension) ||
      !Write(stream, padded_dimension) || !Write(stream, metric) ||
      !Write(stream, count) || !Write(stream, native_hash) ||
      !Write(stream, l_search)) {
    return {StatusCode::kIoError, "failed to write NSG metadata header"};
  }
  for (std::size_t row = 0; row < external_ids_.size(); ++row) {
    if (!Write(stream, external_ids_[row])) {
      return {StatusCode::kIoError, "failed to write NSG external id"};
    }
    stream.write(
        reinterpret_cast<const char*>(vectors_.data() + row * padded_dimension_),
        static_cast<std::streamsize>(padded_dimension_ * sizeof(float)));
  }
  return stream.good()
             ? Status::Ok()
             : Status(StatusCode::kIoError, "failed to write NSG metadata");
}

Status NsgIndex::save(const std::string& path) const {
  if (path.empty()) return Status::Invalid("path is required");
  std::lock_guard lock(mutex_);
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  index_->Save(path.c_str());
  auto status = ValidateNativeGraph(path, external_ids_.size());
  return status.ok() ? SaveMetadata(path) : status;
}

Status NsgIndex::load(const std::string& path) {
  if (path.empty()) return Status::Invalid("path is required");
  std::lock_guard lock(mutex_);
  std::ifstream stream(path + ".annmeta", std::ios::binary);
  char magic[sizeof(kMetadataMagic)]{};
  std::uint32_t version = 0;
  std::uint32_t dimension = 0;
  std::uint32_t padded_dimension = 0;
  std::uint32_t metric = 0;
  std::uint64_t count = 0;
  std::uint64_t expected_hash = 0;
  std::uint64_t l_search = 0;
  stream.read(magic, sizeof(magic));
  if (!Read(stream, &version) || !Read(stream, &dimension) ||
      !Read(stream, &padded_dimension) || !Read(stream, &metric) ||
      !Read(stream, &count) || !Read(stream, &expected_hash) ||
      !Read(stream, &l_search) ||
      std::memcmp(magic, kMetadataMagic, sizeof(magic)) != 0 ||
      version != kMetadataVersion || count < 2 ||
      count > std::numeric_limits<std::uint32_t>::max() || l_search == 0 ||
      l_search > count) {
    return {StatusCode::kIoError, "invalid NSG metadata"};
  }
  if (dimension != spec_.dimension || padded_dimension != padded_dimension_ ||
      metric != static_cast<std::uint32_t>(spec_.metric)) {
    return {StatusCode::kFailedPrecondition,
            "NSG metadata does not match index spec"};
  }
  const auto payload_start = stream.tellg();
  stream.seekg(0, std::ios::end);
  const auto payload_end = stream.tellg();
  const auto record_size = sizeof(std::int64_t) +
                           static_cast<std::uint64_t>(padded_dimension_) *
                               sizeof(float);
  if (payload_start < 0 || payload_end < payload_start ||
      count > std::numeric_limits<std::uint64_t>::max() / record_size ||
      static_cast<std::uint64_t>(payload_end - payload_start) !=
          count * record_size) {
    return {StatusCode::kIoError, "invalid NSG metadata length"};
  }
  std::uint64_t actual_hash = 0;
  auto status = HashFile(path, &actual_hash);
  if (!status.ok()) return status;
  if (actual_hash != expected_hash) {
    return {StatusCode::kIoError,
            "native NSG index does not match its metadata sidecar"};
  }
  status = ValidateNativeGraph(path, static_cast<std::size_t>(count));
  if (!status.ok()) return status;

  stream.clear();
  stream.seekg(payload_start);
  std::vector<std::int64_t> ids;
  std::vector<float> vectors;
  std::unordered_set<std::int64_t> unique_ids;
  ids.reserve(static_cast<std::size_t>(count));
  vectors.resize(static_cast<std::size_t>(count) * padded_dimension_);
  unique_ids.reserve(static_cast<std::size_t>(count));
  for (std::size_t row = 0; row < count; ++row) {
    std::int64_t id = -1;
    if (!Read(stream, &id) || id < 0 || !unique_ids.insert(id).second) {
      return {StatusCode::kIoError, "invalid external id in NSG metadata"};
    }
    ids.push_back(id);
    auto* target = vectors.data() + row * padded_dimension_;
    stream.read(reinterpret_cast<char*>(target),
                static_cast<std::streamsize>(padded_dimension_ * sizeof(float)));
    if (!stream) return {StatusCode::kIoError, "truncated NSG metadata"};
    double squared_norm = 0.0;
    for (std::size_t column = 0; column < padded_dimension_; ++column) {
      if (!std::isfinite(target[column])) {
        return {StatusCode::kIoError, "non-finite vector in NSG metadata"};
      }
      if (column >= spec_.dimension && target[column] != 0.0F) {
        return {StatusCode::kIoError,
                "non-zero alignment padding in NSG metadata"};
      }
      squared_norm += static_cast<double>(target[column]) * target[column];
    }
    if (spec_.metric == Metric::kCosineDistance &&
        (squared_norm < 0.99 || squared_norm > 1.01)) {
      return {StatusCode::kIoError,
              "invalid normalized vector in NSG metadata"};
    }
  }

  auto new_index = std::make_unique<efanna2e::IndexNSG>(
      padded_dimension_, static_cast<std::size_t>(count), efanna2e::L2,
      nullptr);
  new_index->Load(path.c_str());
  index_.reset();
  vectors_ = std::move(vectors);
  external_ids_ = std::move(ids);
  index_ = std::move(new_index);
  l_search_ = static_cast<std::size_t>(l_search);
  return Status::Ok();
}

IndexStats NsgIndex::stats() const {
  std::lock_guard lock(mutex_);
  return {external_ids_.size(), 0,
          vectors_.size() * sizeof(float) +
              external_ids_.size() * sizeof(std::int64_t)};
}

}  // namespace ann::nsg_adapter
