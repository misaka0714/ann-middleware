#include "exact_index.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <unordered_set>

namespace ann::exact {
namespace {

constexpr char kMagic[8] = {'A', 'N', 'N', 'E', 'X', 'A', 'C', 'T'};
constexpr std::uint32_t kFormatVersion = 1;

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

}  // namespace

Capabilities GetCapabilities() {
  Capabilities result;
  result.features =
      static_cast<std::uint64_t>(Feature::kBuild) |
      static_cast<std::uint64_t>(Feature::kSearch) |
      static_cast<std::uint64_t>(Feature::kAdd) |
      static_cast<std::uint64_t>(Feature::kUpdate) |
      static_cast<std::uint64_t>(Feature::kDelete) |
      static_cast<std::uint64_t>(Feature::kSave) |
      static_cast<std::uint64_t>(Feature::kLoad) |
      static_cast<std::uint64_t>(Feature::kConcurrentSearch);
  result.metrics = {Metric::kL2Squared, Metric::kCosineDistance,
                    Metric::kNegativeInnerProduct};
  result.dtypes = {DataType::kFloat32};
  return result;
}

Capabilities ExactIndex::capabilities() const { return GetCapabilities(); }

Status ExactIndex::ValidateInput(MatrixView vectors,
                                 std::span<const std::int64_t> ids,
                                 bool allow_existing) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (!ids.empty() && ids.size() != vectors.rows) {
    return Status::Invalid("id count does not match vector count");
  }
  std::unordered_set<std::int64_t> batch_ids;
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    const auto id = ids.empty() ? static_cast<std::int64_t>(row) : ids[row];
    if (!batch_ids.insert(id).second) return Status::Invalid("duplicate id in batch");
    if (!allow_existing && positions_.contains(id)) {
      return {StatusCode::kAlreadyExists, "id already exists: " + std::to_string(id)};
    }
    double norm = 0.0;
    for (std::size_t column = 0; column < vectors.dimension; ++column) {
      const auto value = vectors.row(row)[column];
      if (!std::isfinite(value)) return Status::Invalid("vectors contain NaN or Inf");
      norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance && norm == 0.0) {
      return Status::Invalid("zero vectors are not allowed for cosine distance");
    }
  }
  return Status::Ok();
}

Status ExactIndex::build(MatrixView vectors, std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  auto status = ValidateInput(vectors, ids, true);
  if (!status.ok()) return status;
  positions_.clear();
  vectors_.clear();
  ids_.clear();
  active_.clear();

  vectors_.reserve(vectors.rows * vectors.dimension);
  ids_.reserve(vectors.rows);
  active_.reserve(vectors.rows);
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    const auto id = ids.empty() ? static_cast<std::int64_t>(row) : ids[row];
    positions_.emplace(id, row);
    ids_.push_back(id);
    active_.push_back(1);
    vectors_.insert(vectors_.end(), vectors.row(row),
                    vectors.row(row) + vectors.dimension);
  }
  return Status::Ok();
}

float ExactIndex::Distance(const float* lhs, const float* rhs) const {
  double dot = 0.0;
  double lhs_norm = 0.0;
  double rhs_norm = 0.0;
  double squared = 0.0;
  for (std::uint32_t i = 0; i < spec_.dimension; ++i) {
    const double l = lhs[i];
    const double r = rhs[i];
    const double difference = l - r;
    squared += difference * difference;
    dot += l * r;
    lhs_norm += l * l;
    rhs_norm += r * r;
  }
  if (spec_.metric == Metric::kL2Squared) return static_cast<float>(squared);
  if (spec_.metric == Metric::kNegativeInnerProduct) return static_cast<float>(-dot);
  return static_cast<float>(1.0 - dot / std::sqrt(lhs_norm * rhs_norm));
}

Status ExactIndex::search(MatrixView queries, std::size_t k,
                          const SearchOptions&, SearchResult* result) const {
  if (result == nullptr) return Status::Invalid("search result is required");
  auto status = ValidateMatrix(queries, spec_.dimension);
  if (!status.ok()) return status;
  if (k == 0) return Status::Invalid("k must be greater than zero");
  if (queries.rows > std::numeric_limits<std::size_t>::max() / k) {
    return Status::Invalid("search result size overflows size_t");
  }

  for (std::size_t row = 0; row < queries.rows; ++row) {
    double norm = 0.0;
    for (std::size_t column = 0; column < queries.dimension; ++column) {
      const auto value = queries.row(row)[column];
      if (!std::isfinite(value)) return Status::Invalid("queries contain NaN or Inf");
      norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance && norm == 0.0) {
      return Status::Invalid("zero queries are not allowed for cosine distance");
    }
  }

  std::shared_lock lock(mutex_);
  result->query_count = queries.rows;
  result->k = k;
  result->ids.assign(queries.rows * k, -1);
  result->distances.assign(queries.rows * k, std::numeric_limits<float>::infinity());
  result->counts.assign(queries.rows, 0);

  std::vector<std::pair<float, std::int64_t>> candidates;
  candidates.reserve(ids_.size());
  for (std::size_t query = 0; query < queries.rows; ++query) {
    candidates.clear();
    for (std::size_t i = 0; i < ids_.size(); ++i) {
      if (active_[i] == 0) continue;
      candidates.emplace_back(
          Distance(queries.row(query), vectors_.data() + i * spec_.dimension), ids_[i]);
    }
    const auto count = std::min(k, candidates.size());
    std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end());
    result->counts[query] = static_cast<std::uint32_t>(count);
    for (std::size_t rank = 0; rank < count; ++rank) {
      const auto offset = query * k + rank;
      result->distances[offset] = candidates[rank].first;
      result->ids[offset] = candidates[rank].second;
    }
  }
  return Status::Ok();
}

Status ExactIndex::add(MatrixView vectors, std::span<const std::int64_t> ids) {
  if (ids.empty()) return Status::Invalid("add requires explicit ids");
  std::unique_lock lock(mutex_);
  auto status = ValidateInput(vectors, ids, false);
  if (!status.ok()) return status;
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    const auto id = ids[row];
    positions_[id] = ids_.size();
    ids_.push_back(id);
    active_.push_back(1);
    vectors_.insert(vectors_.end(), vectors.row(row),
                    vectors.row(row) + vectors.dimension);
  }
  return Status::Ok();
}

Status ExactIndex::upsert(MatrixView vectors, std::span<const std::int64_t> ids) {
  if (ids.empty()) return Status::Invalid("upsert requires explicit ids");
  std::unique_lock lock(mutex_);
  auto status = ValidateInput(vectors, ids, true);
  if (!status.ok()) return status;
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    const auto it = positions_.find(ids[row]);
    if (it == positions_.end()) {
      positions_[ids[row]] = ids_.size();
      ids_.push_back(ids[row]);
      active_.push_back(1);
      vectors_.insert(vectors_.end(), vectors.row(row),
                      vectors.row(row) + vectors.dimension);
    } else {
      std::copy_n(vectors.row(row), vectors.dimension,
                  vectors_.data() + it->second * spec_.dimension);
      active_[it->second] = 1;
    }
  }
  return Status::Ok();
}

Status ExactIndex::remove(std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  for (const auto id : ids) {
    const auto it = positions_.find(id);
    if (it == positions_.end() || active_[it->second] == 0) {
      return {StatusCode::kNotFound, "id not found: " + std::to_string(id)};
    }
  }
  for (const auto id : ids) active_[positions_.at(id)] = 0;
  return Status::Ok();
}

Status ExactIndex::save(const std::string& path) const {
  std::shared_lock lock(mutex_);
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) return {StatusCode::kIoError, "cannot open index for writing"};
  stream.write(kMagic, sizeof(kMagic));
  const auto metric = static_cast<std::uint32_t>(spec_.metric);
  const auto count = static_cast<std::uint64_t>(ids_.size());
  if (!Write(stream, kFormatVersion) || !Write(stream, spec_.dimension) ||
      !Write(stream, metric) || !Write(stream, count)) {
    return {StatusCode::kIoError, "failed to write index header"};
  }
  stream.write(reinterpret_cast<const char*>(ids_.data()),
               static_cast<std::streamsize>(ids_.size() * sizeof(ids_[0])));
  stream.write(reinterpret_cast<const char*>(active_.data()),
               static_cast<std::streamsize>(active_.size()));
  stream.write(reinterpret_cast<const char*>(vectors_.data()),
               static_cast<std::streamsize>(vectors_.size() * sizeof(float)));
  return stream.good() ? Status::Ok()
                       : Status(StatusCode::kIoError, "failed to write index data");
}

Status ExactIndex::load(const std::string& path) {
  std::unique_lock lock(mutex_);
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return {StatusCode::kIoError, "cannot open index for reading"};
  char magic[sizeof(kMagic)]{};
  stream.read(magic, sizeof(magic));
  std::uint32_t version = 0;
  std::uint32_t dimension = 0;
  std::uint32_t metric = 0;
  std::uint64_t count = 0;
  if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0 || !Read(stream, &version) ||
      !Read(stream, &dimension) || !Read(stream, &metric) || !Read(stream, &count)) {
    return {StatusCode::kIoError, "invalid or truncated index header"};
  }
  if (version != kFormatVersion || dimension != spec_.dimension ||
      metric != static_cast<std::uint32_t>(spec_.metric)) {
    return {StatusCode::kFailedPrecondition, "index metadata does not match spec"};
  }
  constexpr std::uint64_t kMaxVectors = 1ULL << 40;
  if (count > kMaxVectors || count > std::numeric_limits<std::size_t>::max() /
                                         std::max<std::uint32_t>(1, dimension)) {
    return {StatusCode::kResourceExhausted, "index vector count is too large"};
  }

  std::vector<std::int64_t> ids(static_cast<std::size_t>(count));
  std::vector<std::uint8_t> active(static_cast<std::size_t>(count));
  std::vector<float> vectors(static_cast<std::size_t>(count) * dimension);
  stream.read(reinterpret_cast<char*>(ids.data()),
              static_cast<std::streamsize>(ids.size() * sizeof(ids[0])));
  stream.read(reinterpret_cast<char*>(active.data()),
              static_cast<std::streamsize>(active.size()));
  stream.read(reinterpret_cast<char*>(vectors.data()),
              static_cast<std::streamsize>(vectors.size() * sizeof(float)));
  if (!stream.good()) return {StatusCode::kIoError, "truncated index data"};

  std::unordered_map<std::int64_t, std::size_t> positions;
  positions.reserve(ids.size());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (active[i] > 1 || !positions.emplace(ids[i], i).second) {
      return {StatusCode::kIoError, "invalid ids or active flags in index"};
    }
  }
  ids_ = std::move(ids);
  active_ = std::move(active);
  vectors_ = std::move(vectors);
  positions_ = std::move(positions);
  return Status::Ok();
}

IndexStats ExactIndex::stats() const {
  std::shared_lock lock(mutex_);
  const auto active_count =
      static_cast<std::uint64_t>(std::count(active_.begin(), active_.end(), 1));
  return {active_count, static_cast<std::uint64_t>(active_.size()) - active_count,
          vectors_.size() * sizeof(float) + ids_.size() * sizeof(std::int64_t) +
              active_.size()};
}

}  // namespace ann::exact
