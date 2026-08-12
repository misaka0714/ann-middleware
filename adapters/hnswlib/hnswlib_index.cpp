#include "hnswlib_index.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>

#include "ann/params.h"

namespace ann::hnsw {
namespace {

constexpr char kMetadataMagic[8] = {'A', 'N', 'N', 'H', 'N', 'S', 'W', '1'};

}  // namespace

Capabilities GetCapabilities() {
  Capabilities result;
  result.features = static_cast<std::uint64_t>(Feature::kBuild) |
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

HnswlibIndex::HnswlibIndex(IndexSpec spec) : spec_(std::move(spec)) {
  if (spec_.metric == Metric::kL2Squared) {
    space_ = std::make_unique<hnswlib::L2Space>(spec_.dimension);
  } else {
    space_ = std::make_unique<hnswlib::InnerProductSpace>(spec_.dimension);
  }
}

Capabilities HnswlibIndex::capabilities() const { return GetCapabilities(); }

Status HnswlibIndex::ValidateInput(MatrixView vectors,
                                   std::span<const std::int64_t> ids,
                                   bool allow_existing) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (ids.empty() || ids.size() != vectors.rows) {
    return Status::Invalid("hnswlib requires one explicit id per vector");
  }
  std::unordered_set<std::int64_t> batch;
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0) return Status::Invalid("hnswlib ids must be non-negative");
    if (!batch.insert(ids[row]).second) return Status::Invalid("duplicate id in batch");
    if (!allow_existing && labels_.contains(ids[row])) {
      return {StatusCode::kAlreadyExists, "id already exists"};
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

std::vector<float> HnswlibIndex::PrepareVector(const float* vector) const {
  std::vector<float> result(vector, vector + spec_.dimension);
  if (spec_.metric == Metric::kCosineDistance) {
    double squared_norm = 0.0;
    for (const auto value : result) squared_norm += static_cast<double>(value) * value;
    const auto inverse = static_cast<float>(1.0 / std::sqrt(squared_norm));
    for (auto& value : result) value *= inverse;
  }
  return result;
}

Status HnswlibIndex::build(MatrixView vectors, std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  auto status = ValidateInput(vectors, ids, true);
  if (!status.ok()) return status;
  labels_.clear();
  deleted_.clear();

  std::size_t m = 16;
  std::size_t ef_construction = 200;
  std::size_t random_seed = 100;
  if (!(status = GetIntegerParam(spec_.build_params, "M", m, std::size_t{2}, &m)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "ef_construction", ef_construction,
                                 std::size_t{2}, &ef_construction)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "ef_search", ef_search_,
                                 std::size_t{1}, &ef_search_)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "random_seed", random_seed,
                                 std::size_t{0}, &random_seed)).ok() ||
      !(status = GetBoolParam(spec_.build_params, "allow_replace_deleted", true,
                              &allow_replace_deleted_)).ok()) {
    return status;
  }
  max_elements_ = vectors.rows;
  if (!(status = GetIntegerParam(spec_.build_params, "max_elements", max_elements_,
                                 vectors.rows, &max_elements_)).ok()) {
    return status;
  }
  max_elements_ = std::max<std::size_t>(1, max_elements_);
  index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
      space_.get(), max_elements_, m, ef_construction, random_seed,
      allow_replace_deleted_);
  index_->setEf(ef_search_);
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    const auto prepared = PrepareVector(vectors.row(row));
    index_->addPoint(prepared.data(), static_cast<hnswlib::labeltype>(ids[row]));
    labels_.insert(ids[row]);
  }
  return Status::Ok();
}

Status HnswlibIndex::search(MatrixView queries, std::size_t k,
                            const SearchOptions& options, SearchResult* result) const {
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

  std::size_t requested_ef = ef_search_;
  if (!(status = GetIntegerParam(options.query_params, "ef_search", ef_search_,
                                 k, &requested_ef)).ok()) {
    return status;
  }
  // hnswlib stores ef on the index object. A non-default per-query value therefore
  // takes an exclusive lock; default-value searches remain mutually concurrent.
  const bool changes_ef = requested_ef != ef_search_;
  std::shared_lock shared_lock(mutex_, std::defer_lock);
  std::unique_lock unique_lock(mutex_, std::defer_lock);
  changes_ef ? unique_lock.lock() : shared_lock.lock();
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  if (changes_ef) index_->setEf(requested_ef);
  try {
    const auto available = labels_.size() - deleted_.size();
    const auto actual_k = std::min(k, available);
    result->query_count = queries.rows;
    result->k = k;
    result->ids.assign(queries.rows * k, -1);
    result->distances.assign(queries.rows * k, std::numeric_limits<float>::infinity());
    result->counts.assign(queries.rows, static_cast<std::uint32_t>(actual_k));
    for (std::size_t query = 0; query < queries.rows; ++query) {
      const auto prepared = PrepareVector(queries.row(query));
      auto neighbors = index_->searchKnn(prepared.data(), actual_k);
      for (std::size_t rank = neighbors.size(); rank > 0; --rank) {
        const auto [raw_distance, label] = neighbors.top();
        neighbors.pop();
        const auto offset = query * k + rank - 1;
        result->ids[offset] = static_cast<std::int64_t>(label);
        if (spec_.metric == Metric::kNegativeInnerProduct) {
          result->distances[offset] = raw_distance - 1.0F;
        } else {
          result->distances[offset] = raw_distance;
        }
      }
    }
  } catch (...) {
    if (changes_ef) index_->setEf(ef_search_);
    throw;
  }
  if (changes_ef) index_->setEf(ef_search_);
  return Status::Ok();
}

Status HnswlibIndex::AddUnlocked(MatrixView vectors,
                                 std::span<const std::int64_t> ids, bool upsert) {
  auto status = ValidateInput(vectors, ids, upsert);
  if (!status.ok()) return status;
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  const auto new_count = static_cast<std::size_t>(std::count_if(
      ids.begin(), ids.end(), [&](const auto id) { return !labels_.contains(id); }));
  if (labels_.size() + new_count > max_elements_) {
    return {StatusCode::kResourceExhausted, "hnswlib max_elements exceeded"};
  }
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    const auto prepared = PrepareVector(vectors.row(row));
    if (deleted_.erase(ids[row]) != 0) index_->unmarkDelete(ids[row]);
    index_->addPoint(prepared.data(), static_cast<hnswlib::labeltype>(ids[row]));
    labels_.insert(ids[row]);
  }
  return Status::Ok();
}

Status HnswlibIndex::add(MatrixView vectors, std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  return AddUnlocked(vectors, ids, false);
}

Status HnswlibIndex::upsert(MatrixView vectors, std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  return AddUnlocked(vectors, ids, true);
}

Status HnswlibIndex::remove(std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  for (const auto id : ids) {
    if (!labels_.contains(id) || deleted_.contains(id)) {
      return {StatusCode::kNotFound, "id not found: " + std::to_string(id)};
    }
  }
  for (const auto id : ids) {
    index_->markDelete(static_cast<hnswlib::labeltype>(id));
    deleted_.insert(id);
  }
  return Status::Ok();
}

Status HnswlibIndex::SaveMetadata(const std::string& path) const {
  std::ofstream stream(path + ".annmeta", std::ios::binary | std::ios::trunc);
  if (!stream) return {StatusCode::kIoError, "cannot write hnsw metadata"};
  stream.write(kMetadataMagic, sizeof(kMetadataMagic));
  const auto label_count = static_cast<std::uint64_t>(labels_.size());
  const auto deleted_count = static_cast<std::uint64_t>(deleted_.size());
  stream.write(reinterpret_cast<const char*>(&label_count), sizeof(label_count));
  stream.write(reinterpret_cast<const char*>(&deleted_count), sizeof(deleted_count));
  for (const auto id : labels_) stream.write(reinterpret_cast<const char*>(&id), sizeof(id));
  for (const auto id : deleted_) stream.write(reinterpret_cast<const char*>(&id), sizeof(id));
  return stream.good() ? Status::Ok()
                       : Status(StatusCode::kIoError, "failed to write hnsw metadata");
}

Status HnswlibIndex::save(const std::string& path) const {
  std::shared_lock lock(mutex_);
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  index_->saveIndex(path);
  return SaveMetadata(path);
}

Status HnswlibIndex::LoadMetadata(const std::string& path) {
  std::ifstream stream(path + ".annmeta", std::ios::binary);
  char magic[sizeof(kMetadataMagic)]{};
  std::uint64_t label_count = 0;
  std::uint64_t deleted_count = 0;
  stream.read(magic, sizeof(magic));
  stream.read(reinterpret_cast<char*>(&label_count), sizeof(label_count));
  stream.read(reinterpret_cast<char*>(&deleted_count), sizeof(deleted_count));
  if (!stream || std::memcmp(magic, kMetadataMagic, sizeof(magic)) != 0 ||
      deleted_count > label_count || label_count > (1ULL << 40)) {
    return {StatusCode::kIoError, "invalid hnsw metadata"};
  }
  const auto payload_start = stream.tellg();
  stream.seekg(0, std::ios::end);
  const auto payload_end = stream.tellg();
  if (payload_start < 0 || payload_end < payload_start ||
      static_cast<std::uint64_t>(payload_end - payload_start) !=
          (label_count + deleted_count) * sizeof(std::int64_t)) {
    return {StatusCode::kIoError, "invalid hnsw metadata length"};
  }
  stream.seekg(payload_start);
  std::unordered_set<std::int64_t> labels;
  std::unordered_set<std::int64_t> deleted;
  labels.reserve(static_cast<std::size_t>(label_count));
  deleted.reserve(static_cast<std::size_t>(deleted_count));
  for (std::uint64_t i = 0; i < label_count; ++i) {
    std::int64_t id = 0;
    stream.read(reinterpret_cast<char*>(&id), sizeof(id));
    if (!stream || id < 0 || !labels.insert(id).second) {
      return {StatusCode::kIoError, "invalid id in hnsw metadata"};
    }
  }
  for (std::uint64_t i = 0; i < deleted_count; ++i) {
    std::int64_t id = 0;
    stream.read(reinterpret_cast<char*>(&id), sizeof(id));
    if (!stream || !labels.contains(id) || !deleted.insert(id).second) {
      return {StatusCode::kIoError, "invalid deletion in hnsw metadata"};
    }
  }
  labels_ = std::move(labels);
  deleted_ = std::move(deleted);
  return Status::Ok();
}

Status HnswlibIndex::load(const std::string& path) {
  std::unique_lock lock(mutex_);
  auto status = LoadMetadata(path);
  if (!status.ok()) return status;
  max_elements_ = labels_.size();
  status = GetIntegerParam(spec_.build_params, "max_elements", max_elements_,
                           labels_.size(), &max_elements_);
  if (!status.ok()) return status;
  status = GetIntegerParam(spec_.build_params, "ef_search", ef_search_,
                           std::size_t{1}, &ef_search_);
  if (!status.ok()) return status;
  status = GetBoolParam(spec_.build_params, "allow_replace_deleted", true,
                        &allow_replace_deleted_);
  if (!status.ok()) return status;
  index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(
      space_.get(), path, false, max_elements_, allow_replace_deleted_);
  if (index_->getCurrentElementCount() != labels_.size() ||
      index_->getDeletedCount() != deleted_.size()) {
    index_.reset();
    labels_.clear();
    deleted_.clear();
    return {StatusCode::kFailedPrecondition,
            "hnsw index and metadata counts do not match"};
  }
  index_->setEf(ef_search_);
  return Status::Ok();
}

IndexStats HnswlibIndex::stats() const {
  std::shared_lock lock(mutex_);
  const auto active = labels_.size() - deleted_.size();
  return {active, deleted_.size(), active * spec_.dimension * sizeof(float)};
}

}  // namespace ann::hnsw
