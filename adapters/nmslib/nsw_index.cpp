#include "nsw_index.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#include <index.h>
#include <init.h>
#include <knnquery.h>
#include <knnqueue.h>
#include <methodfactory.h>
#include <object.h>
#include <params.h>
#include <space.h>
#include <spacefactory.h>

#include "ann/params.h"

namespace ann::nmslib_adapter {
namespace {

constexpr char kMetadataMagic[8] = {'A', 'N', 'N', 'N', 'S', 'W', '0', '2'};
constexpr const char* kMethodName = "sw-graph";

Status HashFile(const std::string& path, std::uint64_t* output) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) return {StatusCode::kIoError, "cannot read native NSW index"};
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
  if (!stream.eof()) return {StatusCode::kIoError, "failed to hash NSW index"};
  *output = hash;
  return Status::Ok();
}

void EnsureLibraryInitialized() {
  static std::once_flag once;
  std::call_once(once, [] { similarity::initLibrary(0, ::LIB_LOGNONE); });
}

similarity::AnyParams MakeParams(
    std::initializer_list<std::pair<std::string, std::string>> values) {
  std::vector<std::string> encoded;
  encoded.reserve(values.size());
  for (const auto& [key, value] : values) {
    encoded.push_back(key + "=" + value);
  }
  return similarity::AnyParams(encoded);
}

bool IsAlgorithmTypeValid(const std::string& value) {
  return value == "old" || value == "v1merge";
}

Status ValidateParamNames(const Params& params,
                          std::initializer_list<std::string_view> allowed) {
  for (const auto& [key, value] : params) {
    (void)value;
    const auto found = std::find(allowed.begin(), allowed.end(), key);
    if (found == allowed.end()) {
      return Status::Invalid("unknown NMSLIB parameter: " + key);
    }
  }
  return Status::Ok();
}

}  // namespace

Capabilities GetCapabilities() {
  Capabilities result;
  result.features = static_cast<std::uint64_t>(Feature::kBuild) |
                    static_cast<std::uint64_t>(Feature::kSearch) |
                    static_cast<std::uint64_t>(Feature::kSave) |
                    static_cast<std::uint64_t>(Feature::kLoad) |
                    static_cast<std::uint64_t>(Feature::kConcurrentSearch);
  result.metrics = {Metric::kL2Squared, Metric::kCosineDistance,
                    Metric::kNegativeInnerProduct};
  result.dtypes = {DataType::kFloat32};
  return result;
}

NswIndex::NswIndex(IndexSpec spec) : spec_(std::move(spec)) {
  EnsureLibraryInitialized();
  space_.reset(similarity::SpaceFactoryRegistry<float>::Instance().CreateSpace(
      SpaceName(), similarity::getEmptyParams()));
  if (!space_) throw std::runtime_error("NMSLIB space factory returned null");
}

NswIndex::~NswIndex() = default;

Capabilities NswIndex::capabilities() const { return GetCapabilities(); }

std::string NswIndex::SpaceName() const {
  if (spec_.metric == Metric::kL2Squared) return "l2";
  if (spec_.metric == Metric::kCosineDistance) return "cosinesimil";
  return "negdotprod";
}

Status NswIndex::ValidateInput(MatrixView vectors,
                               std::span<const std::int64_t> ids) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (vectors.rows == 0 || ids.size() != vectors.rows) {
    return Status::Invalid("NMSLIB NSW requires one explicit id per vector");
  }
  if (vectors.rows >
      static_cast<std::size_t>(std::numeric_limits<similarity::IdType>::max())) {
    return Status::Invalid("NMSLIB NSW supports at most INT32_MAX vectors");
  }
  std::unordered_set<std::int64_t> unique_ids;
  unique_ids.reserve(ids.size());
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0 || !unique_ids.insert(ids[row]).second) {
      return Status::Invalid("NMSLIB NSW ids must be unique and non-negative");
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

Status NswIndex::ParseBuildParams(std::size_t* neighbors,
                                  std::size_t* ef_construction,
                                  std::size_t* thread_count,
                                  std::size_t* ef_search,
                                  std::string* algorithm_type) const {
  auto status = ValidateParamNames(
      spec_.build_params,
      {"NN", "efConstruction", "indexThreadQty", "efSearch", "algoType"});
  if (!status.ok()) return status;
  if (!(status = GetIntegerParam(spec_.build_params, "NN", std::size_t{10},
                                 std::size_t{1}, neighbors)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "efConstruction", *neighbors,
                                 *neighbors, ef_construction)).ok() ||
      !(status = GetIntegerParam(
            spec_.build_params, "indexThreadQty",
            std::max<std::size_t>(1, std::thread::hardware_concurrency()),
            std::size_t{1}, thread_count)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "efSearch", *neighbors,
                                 std::size_t{1}, ef_search)).ok()) {
    return status;
  }
  *algorithm_type = GetParam(spec_.build_params, "algoType", "old");
  if (!IsAlgorithmTypeValid(*algorithm_type)) {
    return Status::Invalid("algoType must be old or v1merge");
  }
  return Status::Ok();
}

Status NswIndex::ParseQueryParams(const SearchOptions& options, std::size_t k,
                                  std::size_t* ef_search,
                                  std::string* algorithm_type) const {
  auto status =
      ValidateParamNames(options.query_params, {"efSearch", "algoType"});
  if (!status.ok()) return status;
  status = GetIntegerParam(options.query_params, "efSearch", ef_search_, k,
                           ef_search);
  if (!status.ok()) return status;
  *algorithm_type = GetParam(options.query_params, "algoType", algorithm_type_);
  if (!IsAlgorithmTypeValid(*algorithm_type)) {
    return Status::Invalid("algoType must be old or v1merge");
  }
  return Status::Ok();
}

void NswIndex::ReplaceObjects(MatrixView vectors,
                              std::span<const std::int64_t> ids) {
  std::vector<std::unique_ptr<similarity::Object>> objects;
  std::vector<const similarity::Object*> data;
  objects.reserve(vectors.rows);
  data.reserve(vectors.rows);
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    auto object = std::make_unique<similarity::Object>(
        static_cast<similarity::IdType>(row),
        std::numeric_limits<similarity::LabelType>::min(),
        vectors.dimension * sizeof(float), vectors.row(row));
    data.push_back(object.get());
    objects.push_back(std::move(object));
  }
  index_.reset();
  owned_objects_ = std::move(objects);
  data_ = std::move(data);
  external_ids_.assign(ids.begin(), ids.end());
}

void NswIndex::ApplyQueryParams(
    std::size_t ef_search, const std::string& algorithm_type) const {
  index_->SetQueryTimeParams(MakeParams(
      {{"efSearch", std::to_string(ef_search)}, {"algoType", algorithm_type}}));
}

Status NswIndex::build(MatrixView vectors,
                       std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  auto status = ValidateInput(vectors, ids);
  if (!status.ok()) return status;

  std::size_t neighbors = 0;
  std::size_t ef_construction = 0;
  std::size_t thread_count = 0;
  std::size_t ef_search = 0;
  std::string algorithm_type;
  status = ParseBuildParams(&neighbors, &ef_construction, &thread_count,
                            &ef_search, &algorithm_type);
  if (!status.ok()) return status;

  ReplaceObjects(vectors, ids);
  index_.reset(similarity::MethodFactoryRegistry<float>::Instance().CreateMethod(
      false, kMethodName, SpaceName(), *space_, data_));
  if (!index_) return Status::Backend("NMSLIB method factory returned null");
  index_->CreateIndex(MakeParams({{"NN", std::to_string(neighbors)},
                                  {"efConstruction",
                                   std::to_string(ef_construction)},
                                  {"indexThreadQty",
                                   std::to_string(thread_count)}}));
  ef_search_ = ef_search;
  algorithm_type_ = algorithm_type;
  ApplyQueryParams(ef_search_, algorithm_type_);
  return Status::Ok();
}

Status NswIndex::search(MatrixView queries, std::size_t k,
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

  std::size_t requested_ef = 0;
  std::string requested_algorithm;
  status = ParseQueryParams(options, k, &requested_ef, &requested_algorithm);
  if (!status.ok()) return status;
  const bool changes_params =
      requested_ef != ef_search_ || requested_algorithm != algorithm_type_;
  std::shared_lock shared_lock(mutex_, std::defer_lock);
  std::unique_lock unique_lock(mutex_, std::defer_lock);
  changes_params ? unique_lock.lock() : shared_lock.lock();
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  if (changes_params) ApplyQueryParams(requested_ef, requested_algorithm);

  Status search_status = Status::Ok();
  try {
    const auto actual_k = std::min(k, external_ids_.size());
    result->query_count = queries.rows;
    result->k = k;
    result->ids.assign(queries.rows * k, -1);
    result->distances.assign(queries.rows * k,
                             std::numeric_limits<float>::infinity());
    result->counts.assign(queries.rows, 0);
    for (std::size_t query_index = 0; query_index < queries.rows;
         ++query_index) {
      similarity::Object query_object(
          -1, std::numeric_limits<similarity::LabelType>::min(),
          queries.dimension * sizeof(float),
          queries.row(query_index));
      similarity::KNNQuery<float> query(*space_, &query_object,
                                        static_cast<unsigned>(actual_k));
      index_->Search(&query);
      std::unique_ptr<similarity::KNNQueue<float>> neighbors(
          query.Result()->Clone());
      const auto count = neighbors->Size();
      result->counts[query_index] = static_cast<std::uint32_t>(count);
      for (std::size_t rank = count; rank > 0; --rank) {
        const auto* object = neighbors->TopObject();
        const auto internal_id = object->id();
        if (internal_id < 0 ||
            static_cast<std::size_t>(internal_id) >= external_ids_.size()) {
          search_status =
              Status::Backend("NMSLIB returned an invalid internal id");
          break;
        }
        const auto offset = query_index * k + rank - 1;
        result->ids[offset] = external_ids_[internal_id];
        auto distance = neighbors->TopDistance();
        if (spec_.metric == Metric::kL2Squared) distance *= distance;
        result->distances[offset] = distance;
        neighbors->Pop();
      }
      if (!search_status.ok()) break;
    }
  } catch (...) {
    if (changes_params) ApplyQueryParams(ef_search_, algorithm_type_);
    throw;
  }
  if (changes_params) ApplyQueryParams(ef_search_, algorithm_type_);
  return search_status;
}

Status NswIndex::SaveMetadata(const std::string& path) const {
  std::ofstream stream(path + ".annmeta", std::ios::binary | std::ios::trunc);
  if (!stream) return {StatusCode::kIoError, "cannot write NSW metadata"};
  stream.write(kMetadataMagic, sizeof(kMetadataMagic));
  const auto dimension = spec_.dimension;
  const auto metric = static_cast<std::uint32_t>(spec_.metric);
  const auto count = static_cast<std::uint64_t>(external_ids_.size());
  std::uint64_t native_hash = 0;
  auto status = HashFile(path, &native_hash);
  if (!status.ok()) return status;
  stream.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
  stream.write(reinterpret_cast<const char*>(&metric), sizeof(metric));
  stream.write(reinterpret_cast<const char*>(&count), sizeof(count));
  stream.write(reinterpret_cast<const char*>(&native_hash), sizeof(native_hash));
  for (std::size_t row = 0; row < external_ids_.size(); ++row) {
    stream.write(reinterpret_cast<const char*>(&external_ids_[row]),
                 sizeof(external_ids_[row]));
    stream.write(owned_objects_[row]->data(),
                 static_cast<std::streamsize>(spec_.dimension * sizeof(float)));
  }
  return stream.good() ? Status::Ok()
                       : Status(StatusCode::kIoError,
                                "failed to write NSW metadata");
}

Status NswIndex::save(const std::string& path) const {
  if (path.empty()) return Status::Invalid("path is required");
  std::shared_lock lock(mutex_);
  if (!index_) return {StatusCode::kFailedPrecondition, "index is not built"};
  index_->SaveIndex(path);
  return SaveMetadata(path);
}

Status NswIndex::LoadMetadata(const std::string& path) {
  std::ifstream stream(path + ".annmeta", std::ios::binary);
  char magic[sizeof(kMetadataMagic)]{};
  std::uint32_t dimension = 0;
  std::uint32_t metric = 0;
  std::uint64_t count = 0;
  std::uint64_t expected_native_hash = 0;
  stream.read(magic, sizeof(magic));
  stream.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
  stream.read(reinterpret_cast<char*>(&metric), sizeof(metric));
  stream.read(reinterpret_cast<char*>(&count), sizeof(count));
  stream.read(reinterpret_cast<char*>(&expected_native_hash),
              sizeof(expected_native_hash));
  if (!stream || std::memcmp(magic, kMetadataMagic, sizeof(magic)) != 0 ||
      count == 0 ||
      count > static_cast<std::uint64_t>(
                  std::numeric_limits<similarity::IdType>::max())) {
    return {StatusCode::kIoError, "invalid NSW metadata"};
  }
  if (dimension != spec_.dimension ||
      metric != static_cast<std::uint32_t>(spec_.metric)) {
    return {StatusCode::kFailedPrecondition,
            "NSW metadata does not match index spec"};
  }
  std::uint64_t actual_native_hash = 0;
  auto hash_status = HashFile(path, &actual_native_hash);
  if (!hash_status.ok()) return hash_status;
  if (actual_native_hash != expected_native_hash) {
    return {StatusCode::kIoError,
            "native NSW index does not match its metadata sidecar"};
  }
  const auto payload_start = stream.tellg();
  stream.seekg(0, std::ios::end);
  const auto payload_end = stream.tellg();
  const auto record_size =
      sizeof(std::int64_t) + static_cast<std::uint64_t>(dimension) * sizeof(float);
  if (payload_start < 0 || payload_end < payload_start ||
      count > std::numeric_limits<std::uint64_t>::max() / record_size ||
      static_cast<std::uint64_t>(payload_end - payload_start) !=
          count * record_size) {
    return {StatusCode::kIoError, "invalid NSW metadata length"};
  }
  stream.clear();
  stream.seekg(payload_start);

  std::vector<std::unique_ptr<similarity::Object>> objects;
  std::vector<const similarity::Object*> data;
  std::vector<std::int64_t> external_ids;
  std::unordered_set<std::int64_t> unique_ids;
  objects.reserve(static_cast<std::size_t>(count));
  data.reserve(static_cast<std::size_t>(count));
  external_ids.reserve(static_cast<std::size_t>(count));
  unique_ids.reserve(static_cast<std::size_t>(count));
  std::vector<float> vector(dimension);
  for (std::uint64_t row = 0; row < count; ++row) {
    std::int64_t external_id = -1;
    stream.read(reinterpret_cast<char*>(&external_id), sizeof(external_id));
    stream.read(reinterpret_cast<char*>(vector.data()),
                static_cast<std::streamsize>(vector.size() * sizeof(float)));
    if (!stream || external_id < 0 || !unique_ids.insert(external_id).second) {
      return {StatusCode::kIoError, "invalid id in NSW metadata"};
    }
    double squared_norm = 0.0;
    for (const auto value : vector) {
      if (!std::isfinite(value)) {
        return {StatusCode::kIoError, "invalid vector in NSW metadata"};
      }
      squared_norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance && squared_norm == 0.0) {
      return {StatusCode::kIoError,
              "zero vector in cosine NSW metadata"};
    }
    auto object = std::make_unique<similarity::Object>(
        static_cast<similarity::IdType>(row),
        std::numeric_limits<similarity::LabelType>::min(),
        vector.size() * sizeof(float), vector.data());
    data.push_back(object.get());
    objects.push_back(std::move(object));
    external_ids.push_back(external_id);
  }
  index_.reset();
  owned_objects_ = std::move(objects);
  data_ = std::move(data);
  external_ids_ = std::move(external_ids);
  return Status::Ok();
}

Status NswIndex::load(const std::string& path) {
  if (path.empty()) return Status::Invalid("path is required");
  std::unique_lock lock(mutex_);
  std::size_t neighbors = 0;
  std::size_t ef_construction = 0;
  std::size_t thread_count = 0;
  std::size_t ef_search = 0;
  std::string algorithm_type;
  auto status = ParseBuildParams(&neighbors, &ef_construction, &thread_count,
                                 &ef_search, &algorithm_type);
  if (!status.ok()) return status;
  status = LoadMetadata(path);
  if (!status.ok()) return status;
  index_.reset(similarity::MethodFactoryRegistry<float>::Instance().CreateMethod(
      false, kMethodName, SpaceName(), *space_, data_));
  if (!index_) return Status::Backend("NMSLIB method factory returned null");
  index_->LoadIndex(path);
  ef_search_ = ef_search;
  algorithm_type_ = algorithm_type;
  ApplyQueryParams(ef_search_, algorithm_type_);
  return Status::Ok();
}

IndexStats NswIndex::stats() const {
  std::shared_lock lock(mutex_);
  const auto resident = external_ids_.size() *
                        (sizeof(std::int64_t) + spec_.dimension * sizeof(float));
  return {external_ids_.size(), 0, resident};
}

}  // namespace ann::nmslib_adapter
