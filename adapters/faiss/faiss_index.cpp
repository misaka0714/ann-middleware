#include "faiss_index.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>

#include <faiss/AutoTune.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/index_factory.h>
#include <faiss/index_io.h>

#include "ann/params.h"

namespace ann::faiss_adapter {
namespace {

constexpr char kMetadataMagic[8] = {'A', 'N', 'N', 'F', 'A', 'I', 'S', '2'};
static_assert(sizeof(faiss::idx_t) == sizeof(std::int64_t));

bool IsSupportedAlgorithm(const std::string& algorithm) {
  return algorithm == "IVF_FLAT" || algorithm == "IVF_PQ" ||
         algorithm == "OPQ_IVF_PQ";
}

std::uint32_t AlgorithmCode(const std::string& algorithm) {
  if (algorithm == "IVF_FLAT") return 1;
  if (algorithm == "IVF_PQ") return 2;
  if (algorithm == "OPQ_IVF_PQ") return 3;
  return 0;
}

}  // namespace

Status GetCapabilities(const std::string& algorithm, Capabilities* output) {
  if (!IsSupportedAlgorithm(algorithm)) {
    return Status::Unsupported("Faiss plugin supports IVF_FLAT, IVF_PQ and OPQ_IVF_PQ");
  }
  output->features = static_cast<std::uint64_t>(Feature::kBuild) |
                     static_cast<std::uint64_t>(Feature::kSearch) |
                     static_cast<std::uint64_t>(Feature::kAdd) |
                     static_cast<std::uint64_t>(Feature::kUpdate) |
                     static_cast<std::uint64_t>(Feature::kDelete) |
                     static_cast<std::uint64_t>(Feature::kSave) |
                     static_cast<std::uint64_t>(Feature::kLoad) |
                     static_cast<std::uint64_t>(Feature::kTrainRequired) |
                     static_cast<std::uint64_t>(Feature::kConcurrentSearch);
  output->metrics = {Metric::kL2Squared, Metric::kCosineDistance,
                     Metric::kNegativeInnerProduct};
  output->dtypes = {DataType::kFloat32};
  return Status::Ok();
}

FaissIndex::FaissIndex(IndexSpec spec) : spec_(std::move(spec)) {}

Capabilities FaissIndex::capabilities() const {
  Capabilities result;
  (void)GetCapabilities(spec_.algorithm, &result);
  return result;
}

Status FaissIndex::MakeIndex() {
  std::size_t nlist = 1024;
  std::size_t pq_m = std::max<std::size_t>(1, spec_.dimension / 8);
  std::size_t opq_m = pq_m;
  std::size_t nbits = 8;
  auto status = GetIntegerParam(spec_.build_params, "nlist", nlist,
                                std::size_t{1}, &nlist);
  if (!status.ok()) return status;
  if (spec_.algorithm != "IVF_FLAT") {
    if (!(status = GetIntegerParam(spec_.build_params, "pq_m", pq_m,
                                   std::size_t{1}, &pq_m)).ok() ||
        !(status = GetIntegerParam(spec_.build_params, "nbits", nbits,
                                   std::size_t{1}, &nbits)).ok()) {
      return status;
    }
    if (spec_.dimension % pq_m != 0) {
      return Status::Invalid("dimension must be divisible by pq_m");
    }
  }
  if (spec_.algorithm == "OPQ_IVF_PQ") {
    status = GetIntegerParam(spec_.build_params, "opq_m", pq_m,
                             std::size_t{1}, &opq_m);
    if (!status.ok()) return status;
    if (spec_.dimension % opq_m != 0) {
      return Status::Invalid("dimension must be divisible by opq_m");
    }
  }
  status = GetIntegerParam(spec_.build_params, "nprobe", nprobe_,
                           std::size_t{1}, &nprobe_);
  if (!status.ok()) return status;

  std::ostringstream factory;
  factory << "IDMap2,";
  if (spec_.algorithm == "OPQ_IVF_PQ") factory << "OPQ" << opq_m << ',';
  factory << "IVF" << nlist << ',';
  if (spec_.algorithm == "IVF_FLAT") {
    factory << "Flat";
  } else {
    factory << "PQ" << pq_m << 'x' << nbits;
  }
  const auto metric = spec_.metric == Metric::kL2Squared ? faiss::METRIC_L2
                                                          : faiss::METRIC_INNER_PRODUCT;
  index_.reset(faiss::index_factory(static_cast<int>(spec_.dimension),
                                    factory.str().c_str(), metric));
  if (!index_) return Status::Backend("faiss index_factory returned null");
  return SetNProbe(nprobe_);
}

Status FaissIndex::ValidateInput(MatrixView vectors,
                                 std::span<const std::int64_t> ids,
                                 bool allow_existing) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (ids.empty() || ids.size() != vectors.rows) {
    return Status::Invalid("Faiss IVF adapters require explicit ids");
  }
  std::unordered_set<std::int64_t> batch;
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0) return Status::Invalid("negative ids are reserved");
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

std::vector<float> FaissIndex::PrepareMatrix(MatrixView matrix) const {
  std::vector<float> output(matrix.rows * matrix.dimension);
  for (std::size_t row = 0; row < matrix.rows; ++row) {
    auto* target = output.data() + row * matrix.dimension;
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

Status FaissIndex::SetNProbe(std::size_t value) const {
  faiss::ParameterSpace parameters;
  parameters.set_index_parameter(index_.get(), "nprobe", static_cast<double>(value));
  return Status::Ok();
}

Status FaissIndex::build(MatrixView vectors, std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  auto status = ValidateInput(vectors, ids, true);
  if (!status.ok()) return status;
  std::size_t nlist = 1024;
  status = GetIntegerParam(spec_.build_params, "nlist", nlist,
                           std::size_t{1}, &nlist);
  if (!status.ok()) return status;
  if (nlist > vectors.rows) {
    return Status::Invalid("nlist cannot exceed the training vector count");
  }
  labels_.clear();
  status = MakeIndex();
  if (!status.ok()) return status;
  const auto prepared = PrepareMatrix(vectors);
  index_->train(static_cast<faiss::idx_t>(vectors.rows), prepared.data());
  index_->add_with_ids(static_cast<faiss::idx_t>(vectors.rows), prepared.data(),
                       reinterpret_cast<const faiss::idx_t*>(ids.data()));
  labels_.insert(ids.begin(), ids.end());
  return Status::Ok();
}

Status FaissIndex::search(MatrixView queries, std::size_t k,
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
  std::size_t requested_nprobe = nprobe_;
  status = GetIntegerParam(options.query_params, "nprobe", nprobe_,
                           std::size_t{1}, &requested_nprobe);
  if (!status.ok()) return status;

  const bool changes_nprobe = requested_nprobe != nprobe_;
  std::shared_lock shared_lock(mutex_, std::defer_lock);
  std::unique_lock unique_lock(mutex_, std::defer_lock);
  changes_nprobe ? unique_lock.lock() : shared_lock.lock();
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  if (changes_nprobe) SetNProbe(requested_nprobe);
  try {
    const auto prepared = PrepareMatrix(queries);
    result->query_count = queries.rows;
    result->k = k;
    result->ids.assign(queries.rows * k, -1);
    result->distances.assign(queries.rows * k, std::numeric_limits<float>::infinity());
    result->counts.assign(queries.rows, 0);
    index_->search(static_cast<faiss::idx_t>(queries.rows), prepared.data(),
                   static_cast<faiss::idx_t>(k), result->distances.data(),
                   reinterpret_cast<faiss::idx_t*>(result->ids.data()));
    for (std::size_t query = 0; query < queries.rows; ++query) {
      for (std::size_t rank = 0; rank < k; ++rank) {
        const auto offset = query * k + rank;
        if (result->ids[offset] < 0) break;
        ++result->counts[query];
        if (spec_.metric == Metric::kCosineDistance) {
          result->distances[offset] = 1.0F - result->distances[offset];
        } else if (spec_.metric == Metric::kNegativeInnerProduct) {
          result->distances[offset] = -result->distances[offset];
        }
      }
    }
  } catch (...) {
    if (changes_nprobe) SetNProbe(nprobe_);
    throw;
  }
  if (changes_nprobe) SetNProbe(nprobe_);
  return Status::Ok();
}

Status FaissIndex::AddUnlocked(MatrixView vectors,
                               std::span<const std::int64_t> ids, bool upsert) {
  auto status = ValidateInput(vectors, ids, upsert);
  if (!status.ok()) return status;
  if (!index_ || !index_->is_trained) {
    return {StatusCode::kFailedPrecondition, "index is not trained"};
  }
  if (upsert) {
    std::vector<faiss::idx_t> existing;
    for (const auto id : ids) {
      if (labels_.contains(id)) existing.push_back(static_cast<faiss::idx_t>(id));
    }
    if (!existing.empty()) {
      faiss::IDSelectorBatch selector(existing.size(), existing.data());
      index_->remove_ids(selector);
    }
  }
  const auto prepared = PrepareMatrix(vectors);
  index_->add_with_ids(static_cast<faiss::idx_t>(vectors.rows), prepared.data(),
                       reinterpret_cast<const faiss::idx_t*>(ids.data()));
  labels_.insert(ids.begin(), ids.end());
  return Status::Ok();
}

Status FaissIndex::add(MatrixView vectors, std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  return AddUnlocked(vectors, ids, false);
}

Status FaissIndex::upsert(MatrixView vectors, std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  return AddUnlocked(vectors, ids, true);
}

Status FaissIndex::remove(std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  for (const auto id : ids) {
    if (!labels_.contains(id)) {
      return {StatusCode::kNotFound, "id not found: " + std::to_string(id)};
    }
  }
  std::vector<faiss::idx_t> converted(ids.begin(), ids.end());
  faiss::IDSelectorBatch selector(converted.size(), converted.data());
  const auto removed = index_->remove_ids(selector);
  if (removed != ids.size()) return Status::Backend("Faiss removed an unexpected id count");
  for (const auto id : ids) labels_.erase(id);
  return Status::Ok();
}

Status FaissIndex::SaveMetadata(const std::string& path) const {
  std::ofstream stream(path + ".annmeta", std::ios::binary | std::ios::trunc);
  if (!stream) return {StatusCode::kIoError, "cannot write Faiss metadata"};
  stream.write(kMetadataMagic, sizeof(kMetadataMagic));
  const auto algorithm = AlgorithmCode(spec_.algorithm);
  const auto count = static_cast<std::uint64_t>(labels_.size());
  stream.write(reinterpret_cast<const char*>(&algorithm), sizeof(algorithm));
  stream.write(reinterpret_cast<const char*>(&count), sizeof(count));
  for (const auto id : labels_) stream.write(reinterpret_cast<const char*>(&id), sizeof(id));
  return stream.good() ? Status::Ok()
                       : Status(StatusCode::kIoError, "failed to write Faiss metadata");
}

Status FaissIndex::save(const std::string& path) const {
  std::shared_lock lock(mutex_);
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  faiss::write_index(index_.get(), path.c_str());
  return SaveMetadata(path);
}

Status FaissIndex::LoadMetadata(const std::string& path) {
  std::ifstream stream(path + ".annmeta", std::ios::binary);
  char magic[sizeof(kMetadataMagic)]{};
  std::uint32_t algorithm = 0;
  std::uint64_t count = 0;
  stream.read(magic, sizeof(magic));
  stream.read(reinterpret_cast<char*>(&algorithm), sizeof(algorithm));
  stream.read(reinterpret_cast<char*>(&count), sizeof(count));
  if (!stream || std::memcmp(magic, kMetadataMagic, sizeof(magic)) != 0 ||
      count > (1ULL << 40)) {
    return {StatusCode::kIoError, "invalid Faiss metadata"};
  }
  if (algorithm != AlgorithmCode(spec_.algorithm)) {
    return {StatusCode::kFailedPrecondition,
            "Faiss metadata algorithm does not match spec"};
  }
  const auto payload_start = stream.tellg();
  stream.seekg(0, std::ios::end);
  const auto payload_end = stream.tellg();
  if (payload_start < 0 || payload_end < payload_start ||
      static_cast<std::uint64_t>(payload_end - payload_start) !=
          count * sizeof(std::int64_t)) {
    return {StatusCode::kIoError, "invalid Faiss metadata length"};
  }
  stream.seekg(payload_start);
  std::unordered_set<std::int64_t> labels;
  labels.reserve(static_cast<std::size_t>(count));
  for (std::uint64_t i = 0; i < count; ++i) {
    std::int64_t id = 0;
    stream.read(reinterpret_cast<char*>(&id), sizeof(id));
    if (!stream || id < 0 || !labels.insert(id).second) {
      return {StatusCode::kIoError, "invalid id in Faiss metadata"};
    }
  }
  labels_ = std::move(labels);
  return Status::Ok();
}

Status FaissIndex::load(const std::string& path) {
  std::unique_lock lock(mutex_);
  auto status = LoadMetadata(path);
  if (!status.ok()) return status;
  index_.reset(faiss::read_index(path.c_str()));
  if (!index_ || index_->d != static_cast<int>(spec_.dimension) ||
      index_->metric_type != (spec_.metric == Metric::kL2Squared
                                  ? faiss::METRIC_L2
                                  : faiss::METRIC_INNER_PRODUCT) ||
      index_->ntotal != static_cast<faiss::idx_t>(labels_.size())) {
    index_.reset();
    labels_.clear();
    return {StatusCode::kFailedPrecondition, "Faiss index does not match spec"};
  }
  status = GetIntegerParam(spec_.build_params, "nprobe", nprobe_,
                           std::size_t{1}, &nprobe_);
  return status.ok() ? SetNProbe(nprobe_) : status;
}

IndexStats FaissIndex::stats() const {
  std::shared_lock lock(mutex_);
  return {labels_.size(), 0, 0};
}

}  // namespace ann::faiss_adapter
