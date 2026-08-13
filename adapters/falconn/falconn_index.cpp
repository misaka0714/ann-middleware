#include "falconn_index.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <string_view>
#include <unordered_set>
#include <utility>

#include <falconn/lsh_nn_table.h>

#include "ann/params.h"

namespace ann::falconn_adapter {

using Point = falconn::DenseVector<float>;
using Table = falconn::LSHNearestNeighborTable<Point, std::int32_t>;

struct FalconnIndex::BuildSettings {
  falconn::LSHConstructionParameters parameters;
  std::size_t num_probes{0};
  std::size_t max_num_candidates{0};
};

struct FalconnIndex::Impl {
  falconn::LSHConstructionParameters parameters;
  std::unique_ptr<Table> table;
};

namespace {

constexpr char kMagic[8] = {'A', 'N', 'N', 'F', 'A', 'L', '0', '1'};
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

Status ValidateParamNames(const Params& params,
                          std::initializer_list<std::string_view> allowed) {
  for (const auto& [key, value] : params) {
    (void)value;
    if (std::find(allowed.begin(), allowed.end(), key) == allowed.end()) {
      return Status::Invalid("unknown FALCONN parameter: " + key);
    }
  }
  return Status::Ok();
}

bool IsPowerOfTwo(std::size_t value) {
  return value != 0 && (value & (value - 1)) == 0;
}

Status ParseFamily(const Params& params, falconn::LSHFamily* output) {
  const auto value = GetParam(params, "lsh_family", "cross_polytope");
  if (value == "cross_polytope") {
    *output = falconn::LSHFamily::CrossPolytope;
    return Status::Ok();
  }
  if (value == "hyperplane") {
    *output = falconn::LSHFamily::Hyperplane;
    return Status::Ok();
  }
  return Status::Invalid(
      "FALCONN lsh_family must be cross_polytope or hyperplane");
}

Status ParseStorage(const Params& params, falconn::StorageHashTable* output) {
  const auto value =
      GetParam(params, "storage_hash_table", "bit_packed_flat");
  if (value == "bit_packed_flat") {
    *output = falconn::StorageHashTable::BitPackedFlatHashTable;
  } else if (value == "flat") {
    *output = falconn::StorageHashTable::FlatHashTable;
  } else if (value == "stl") {
    *output = falconn::StorageHashTable::STLHashTable;
  } else if (value == "linear_probing") {
    *output = falconn::StorageHashTable::LinearProbingHashTable;
  } else {
    return Status::Invalid(
        "FALCONN storage_hash_table must be bit_packed_flat, flat, stl, or "
        "linear_probing");
  }
  return Status::Ok();
}

std::uint64_t HashArtifact(
    std::uint32_t dimension, std::uint32_t metric, std::uint64_t count,
    std::uint32_t family, std::uint32_t distance, std::int32_t hash_functions,
    std::int32_t table_count, std::uint32_t storage,
    std::int32_t setup_threads, std::uint64_t seed,
    std::int32_t last_cp_dimension, std::int32_t rotations,
    std::uint64_t probes, std::uint64_t max_candidates,
    std::span<const std::int64_t> ids, std::span<const float> vectors) {
  constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
  constexpr std::uint64_t kFnvPrime = 1099511628211ULL;
  std::uint64_t hash = kFnvOffset;
  const auto add = [&](const void* input, std::size_t bytes) {
    const auto* data = static_cast<const unsigned char*>(input);
    for (std::size_t i = 0; i < bytes; ++i) {
      hash ^= data[i];
      hash *= kFnvPrime;
    }
  };
  add(&kFormatVersion, sizeof(kFormatVersion));
  add(&dimension, sizeof(dimension));
  add(&metric, sizeof(metric));
  add(&count, sizeof(count));
  add(&family, sizeof(family));
  add(&distance, sizeof(distance));
  add(&hash_functions, sizeof(hash_functions));
  add(&table_count, sizeof(table_count));
  add(&storage, sizeof(storage));
  add(&setup_threads, sizeof(setup_threads));
  add(&seed, sizeof(seed));
  add(&last_cp_dimension, sizeof(last_cp_dimension));
  add(&rotations, sizeof(rotations));
  add(&probes, sizeof(probes));
  add(&max_candidates, sizeof(max_candidates));
  add(ids.data(), ids.size_bytes());
  add(vectors.data(), vectors.size_bytes());
  return hash;
}

Status ValidateEncodedParameters(const falconn::LSHConstructionParameters& p,
                                 std::uint32_t dimension,
                                 std::size_t count) {
  if (p.dimension != static_cast<std::int_fast32_t>(dimension) || p.k < 1 ||
      p.l < 1 || p.num_setup_threads < 0 ||
      (p.lsh_family != falconn::LSHFamily::Hyperplane &&
       p.lsh_family != falconn::LSHFamily::CrossPolytope) ||
      (p.distance_function != falconn::DistanceFunction::NegativeInnerProduct &&
       p.distance_function != falconn::DistanceFunction::EuclideanSquared) ||
      static_cast<std::uint32_t>(p.storage_hash_table) < 1 ||
      static_cast<std::uint32_t>(p.storage_hash_table) > 4) {
    return {StatusCode::kIoError, "invalid FALCONN parameters in index file"};
  }
  if (p.k > 64 || p.l > std::numeric_limits<std::int32_t>::max() ||
      p.num_setup_threads > std::numeric_limits<std::int32_t>::max() ||
      p.num_rotations > std::numeric_limits<std::int32_t>::max()) {
    return {StatusCode::kIoError,
            "FALCONN parameter exceeds implementation limit"};
  }
  if (p.lsh_family == falconn::LSHFamily::CrossPolytope) {
    std::size_t rotation_dimension = 1;
    while (rotation_dimension < dimension) rotation_dimension *= 2;
    if (p.last_cp_dimension < 1 ||
        static_cast<std::size_t>(p.last_cp_dimension) > rotation_dimension ||
        !IsPowerOfTwo(static_cast<std::size_t>(p.last_cp_dimension)) ||
        p.num_rotations < 1) {
      return {StatusCode::kIoError, "invalid cross-polytope parameters"};
    }
  }
  if (count == 0 || count > std::numeric_limits<std::int32_t>::max()) {
    return {StatusCode::kIoError, "invalid FALCONN vector count"};
  }
  const auto hash_bits = p.lsh_family == falconn::LSHFamily::Hyperplane
                             ? p.k
                             : falconn::core::cp_hash_helpers::
                                   compute_number_of_hash_bits(
                                       falconn::core::find_next_power_of_two(
                                           dimension),
                                       p.last_cp_dimension, p.k);
  if (hash_bits < 1 || hash_bits > 64 ||
      ((p.storage_hash_table == falconn::StorageHashTable::FlatHashTable ||
        p.storage_hash_table ==
            falconn::StorageHashTable::BitPackedFlatHashTable) &&
       hash_bits >= 31)) {
    return {StatusCode::kIoError, "invalid FALCONN hash width"};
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

FalconnIndex::FalconnIndex(IndexSpec spec) : spec_(std::move(spec)) {}

FalconnIndex::~FalconnIndex() = default;

Capabilities FalconnIndex::capabilities() const { return GetCapabilities(); }

Status FalconnIndex::ValidateInput(MatrixView vectors,
                                   std::span<const std::int64_t> ids) const {
  auto status = ValidateMatrix(vectors, spec_.dimension);
  if (!status.ok()) return status;
  if (vectors.rows == 0 || ids.size() != vectors.rows) {
    return Status::Invalid("FALCONN requires one explicit id per vector");
  }
  if (vectors.rows > std::numeric_limits<std::int32_t>::max()) {
    return Status::Invalid("FALCONN supports at most INT32_MAX vectors");
  }
  if (spec_.dimension >
      static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
      vectors.rows > std::numeric_limits<std::size_t>::max() /
                         spec_.dimension) {
    return Status::Invalid(
        "FALCONN matrix dimensions exceed implementation limits");
  }
  std::unordered_set<std::int64_t> unique_ids;
  unique_ids.reserve(ids.size());
  for (std::size_t row = 0; row < vectors.rows; ++row) {
    if (ids[row] < 0 || !unique_ids.insert(ids[row]).second) {
      return Status::Invalid("FALCONN ids must be unique and non-negative");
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

Status FalconnIndex::MakeSettings(std::size_t count,
                                  BuildSettings* output) const {
  auto status = ValidateParamNames(
      spec_.build_params,
      {"lsh_family", "k", "l", "num_setup_threads", "seed",
       "storage_hash_table", "last_cp_dimension", "num_rotations",
       "num_probes", "max_num_candidates"});
  if (!status.ok()) return status;

  falconn::LSHFamily family;
  if (!(status = ParseFamily(spec_.build_params, &family)).ok()) return status;
  if (family == falconn::LSHFamily::Hyperplane &&
      (spec_.build_params.contains("last_cp_dimension") ||
       spec_.build_params.contains("num_rotations"))) {
    return Status::Invalid(
        "last_cp_dimension and num_rotations require cross_polytope LSH");
  }
  const auto distance = spec_.metric == Metric::kL2Squared
                            ? falconn::DistanceFunction::EuclideanSquared
                            : falconn::DistanceFunction::NegativeInnerProduct;
  auto parameters = falconn::get_default_parameters<Point>(
      static_cast<std::int_fast64_t>(count),
      static_cast<std::int_fast32_t>(spec_.dimension), distance, true);
  parameters.lsh_family = family;
  parameters.dimension = static_cast<std::int_fast32_t>(spec_.dimension);
  parameters.distance_function = distance;
  parameters.feature_hashing_dimension = -1;
  if (!(status = ParseStorage(spec_.build_params,
                              &parameters.storage_hash_table)).ok()) {
    return status;
  }

  std::int_fast32_t l = parameters.l;
  std::int_fast32_t threads = parameters.num_setup_threads;
  std::uint64_t seed = parameters.seed;
  if (!(status = GetIntegerParam(spec_.build_params, "l", l,
                                 std::int_fast32_t{1}, &l)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "num_setup_threads",
                                 threads, std::int_fast32_t{0},
                                 &threads)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "seed", seed,
                                 std::uint64_t{0}, &seed)).ok()) {
    return status;
  }
  parameters.l = l;
  parameters.num_setup_threads = threads;
  parameters.seed = seed;

  if (spec_.build_params.contains("k")) {
    std::int_fast32_t k = 0;
    status = GetIntegerParam(spec_.build_params, "k", k,
                             std::int_fast32_t{1}, &k);
    if (!status.ok()) return status;
    parameters.k = k;
  } else {
    std::int_fast32_t hash_bits = 1;
    while (hash_bits < 30 &&
           (std::uint64_t{1} << (hash_bits + 2)) <= count) {
      ++hash_bits;
    }
    falconn::compute_number_of_hash_functions<Point>(
        hash_bits, &parameters);
  }

  if (family == falconn::LSHFamily::CrossPolytope) {
    std::size_t rotation_dimension = 1;
    while (rotation_dimension < spec_.dimension) rotation_dimension *= 2;
    std::int_fast32_t last_cp = parameters.last_cp_dimension;
    std::int_fast32_t rotations = parameters.num_rotations;
    if (!(status = GetIntegerParam(spec_.build_params, "last_cp_dimension",
                                   last_cp, std::int_fast32_t{1},
                                   &last_cp)).ok() ||
        !(status = GetIntegerParam(spec_.build_params, "num_rotations",
                                   rotations, std::int_fast32_t{1},
                                   &rotations)).ok()) {
      return status;
    }
    if (!IsPowerOfTwo(static_cast<std::size_t>(last_cp)) ||
        static_cast<std::size_t>(last_cp) > rotation_dimension) {
      return Status::Invalid(
          "last_cp_dimension must be a power of two no larger than the next "
          "power of two of the vector dimension");
    }
    parameters.last_cp_dimension = last_cp;
    parameters.num_rotations = rotations;
  }

  status = ValidateEncodedParameters(parameters, spec_.dimension, count);
  if (!status.ok()) {
    return Status::Invalid(status.message());
  }
  const auto default_probes = static_cast<std::size_t>(parameters.l);
  if (!(status = GetIntegerParam(spec_.build_params, "num_probes",
                                 default_probes, default_probes,
                                 &output->num_probes)).ok() ||
      !(status = GetIntegerParam(spec_.build_params, "max_num_candidates",
                                 std::size_t{0}, std::size_t{0},
                                 &output->max_num_candidates)).ok()) {
    return status;
  }
  if (output->num_probes > static_cast<std::size_t>(
                               std::numeric_limits<std::int_fast64_t>::max()) ||
      output->max_num_candidates >
          static_cast<std::size_t>(
              std::numeric_limits<std::int_fast64_t>::max())) {
    return Status::Invalid("FALCONN query defaults exceed INT64_MAX");
  }
  output->parameters = parameters;
  return Status::Ok();
}

Status FalconnIndex::ParseQuerySettings(const SearchOptions& options,
                                        std::size_t* num_probes,
                                        std::size_t* max_num_candidates) const {
  auto status = ValidateParamNames(
      options.query_params, {"num_probes", "max_num_candidates"});
  if (!status.ok()) return status;
  if (!(status = GetIntegerParam(options.query_params, "num_probes",
                                 num_probes_,
                                 static_cast<std::size_t>(impl_->parameters.l),
                                 num_probes)).ok() ||
      !(status = GetIntegerParam(options.query_params, "max_num_candidates",
                                 max_num_candidates_, std::size_t{0},
                                 max_num_candidates)).ok()) {
    return status;
  }
  return Status::Ok();
}

std::vector<float> FalconnIndex::PrepareMatrix(MatrixView matrix) const {
  std::vector<float> output(matrix.rows * spec_.dimension);
  for (std::size_t row = 0; row < matrix.rows; ++row) {
    auto* target = output.data() + row * spec_.dimension;
    std::copy_n(matrix.row(row), spec_.dimension, target);
    if (spec_.metric == Metric::kCosineDistance) {
      double squared_norm = 0.0;
      for (std::size_t column = 0; column < spec_.dimension; ++column) {
        squared_norm += static_cast<double>(target[column]) * target[column];
      }
      const auto inverse = static_cast<float>(1.0 / std::sqrt(squared_norm));
      for (std::size_t column = 0; column < spec_.dimension; ++column) {
        target[column] *= inverse;
      }
    }
  }
  return output;
}

Status FalconnIndex::ConstructImpl(const std::vector<float>& vectors,
                                   std::size_t count,
                                   const BuildSettings& settings,
                                   std::unique_ptr<Impl>* output) const {
  falconn::PlainArrayPointSet<float> points{
      vectors.data(), static_cast<std::int_fast32_t>(count),
      static_cast<std::int_fast32_t>(spec_.dimension)};
  auto impl = std::make_unique<Impl>();
  impl->parameters = settings.parameters;
  impl->table = falconn::construct_table<Point, std::int32_t,
                                         falconn::PlainArrayPointSet<float>>(
      points, settings.parameters);
  if (!impl->table) {
    return Status::Backend("FALCONN construct_table returned null");
  }
  *output = std::move(impl);
  return Status::Ok();
}

Status FalconnIndex::build(MatrixView vectors,
                           std::span<const std::int64_t> ids) {
  std::unique_lock lock(mutex_);
  auto status = ValidateInput(vectors, ids);
  if (!status.ok()) return status;
  BuildSettings settings;
  status = MakeSettings(vectors.rows, &settings);
  if (!status.ok()) return status;
  auto prepared = PrepareMatrix(vectors);
  std::unique_ptr<Impl> new_impl;
  status = ConstructImpl(prepared, vectors.rows, settings, &new_impl);
  if (!status.ok()) return status;

  impl_.reset();
  vectors_ = std::move(prepared);
  external_ids_.assign(ids.begin(), ids.end());
  impl_ = std::move(new_impl);
  num_probes_ = settings.num_probes;
  max_num_candidates_ = settings.max_num_candidates;
  return Status::Ok();
}

float FalconnIndex::Distance(const float* query, std::size_t internal_id) const {
  const auto* vector = vectors_.data() + internal_id * spec_.dimension;
  double result = 0.0;
  if (spec_.metric == Metric::kL2Squared) {
    for (std::size_t column = 0; column < spec_.dimension; ++column) {
      const double difference =
          static_cast<double>(query[column]) - vector[column];
      result += difference * difference;
    }
    return static_cast<float>(result);
  }
  for (std::size_t column = 0; column < spec_.dimension; ++column) {
    result += static_cast<double>(query[column]) * vector[column];
  }
  return spec_.metric == Metric::kCosineDistance
             ? static_cast<float>(1.0 - result)
             : static_cast<float>(-result);
}

Status FalconnIndex::search(MatrixView queries, std::size_t k,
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

  std::shared_lock lock(mutex_);
  if (!impl_) return {StatusCode::kFailedPrecondition, "index is not built"};
  std::size_t probes = 0;
  std::size_t max_candidates = 0;
  status = ParseQuerySettings(options, &probes, &max_candidates);
  if (!status.ok()) return status;
  if (probes > static_cast<std::size_t>(
                   std::numeric_limits<std::int_fast64_t>::max()) ||
      max_candidates >
          static_cast<std::size_t>(
              std::numeric_limits<std::int_fast64_t>::max())) {
    return Status::Invalid("FALCONN query setting exceeds INT64_MAX");
  }
  const auto prepared = PrepareMatrix(queries);
  const auto backend_max = max_candidates == 0
                               ? std::int_fast64_t{-1}
                               : static_cast<std::int_fast64_t>(max_candidates);
  auto query_object = impl_->table->construct_query_object(
      static_cast<std::int_fast64_t>(probes), backend_max);

  result->query_count = queries.rows;
  result->k = k;
  result->ids.assign(queries.rows * k, -1);
  result->distances.assign(queries.rows * k,
                           std::numeric_limits<float>::infinity());
  result->counts.assign(queries.rows, 0);
  std::vector<std::int32_t> internal_ids;
  std::vector<std::pair<float, std::int64_t>> candidates;
  for (std::size_t query = 0; query < queries.rows; ++query) {
    Eigen::Map<const Point> point(prepared.data() + query * spec_.dimension,
                                  spec_.dimension);
    internal_ids.clear();
    query_object->find_k_nearest_neighbors(
        point, static_cast<std::int_fast64_t>(
                   std::min(k, external_ids_.size())),
        &internal_ids);
    if (internal_ids.size() > std::min(k, external_ids_.size())) {
      return Status::Backend("FALCONN returned too many neighbors");
    }
    candidates.clear();
    candidates.reserve(internal_ids.size());
    std::unordered_set<std::int32_t> unique;
    unique.reserve(internal_ids.size());
    for (const auto internal_id : internal_ids) {
      if (internal_id < 0 ||
          static_cast<std::size_t>(internal_id) >= external_ids_.size() ||
          !unique.insert(internal_id).second) {
        return Status::Backend("FALCONN returned an invalid internal id");
      }
      candidates.emplace_back(
          Distance(prepared.data() + query * spec_.dimension,
                   static_cast<std::size_t>(internal_id)),
          external_ids_[static_cast<std::size_t>(internal_id)]);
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

Status FalconnIndex::save(const std::string& path) const {
  if (path.empty()) return Status::Invalid("path is required");
  std::shared_lock lock(mutex_);
  if (!impl_) return {StatusCode::kFailedPrecondition, "index is not built"};
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  if (!stream) return {StatusCode::kIoError, "cannot write FALCONN index"};
  const auto metric = static_cast<std::uint32_t>(spec_.metric);
  const auto count = static_cast<std::uint64_t>(external_ids_.size());
  const auto family = static_cast<std::uint32_t>(impl_->parameters.lsh_family);
  const auto distance =
      static_cast<std::uint32_t>(impl_->parameters.distance_function);
  const auto storage =
      static_cast<std::uint32_t>(impl_->parameters.storage_hash_table);
  const auto probes = static_cast<std::uint64_t>(num_probes_);
  const auto max_candidates = static_cast<std::uint64_t>(max_num_candidates_);
  const auto hash_functions = static_cast<std::int32_t>(impl_->parameters.k);
  const auto table_count = static_cast<std::int32_t>(impl_->parameters.l);
  const auto setup_threads =
      static_cast<std::int32_t>(impl_->parameters.num_setup_threads);
  const auto last_cp_dimension =
      static_cast<std::int32_t>(impl_->parameters.last_cp_dimension);
  const auto rotations =
      static_cast<std::int32_t>(impl_->parameters.num_rotations);
  const auto artifact_hash = HashArtifact(
      spec_.dimension, metric, count, family, distance, hash_functions,
      table_count, storage, setup_threads, impl_->parameters.seed,
      last_cp_dimension, rotations, probes, max_candidates, external_ids_,
      vectors_);
  stream.write(kMagic, sizeof(kMagic));
  if (!Write(stream, kFormatVersion) || !Write(stream, spec_.dimension) ||
      !Write(stream, metric) || !Write(stream, count) ||
      !Write(stream, family) || !Write(stream, distance) ||
      !Write(stream, hash_functions) || !Write(stream, table_count) ||
      !Write(stream, storage) || !Write(stream, setup_threads) ||
      !Write(stream, impl_->parameters.seed) ||
      !Write(stream, last_cp_dimension) || !Write(stream, rotations) ||
      !Write(stream, probes) || !Write(stream, max_candidates) ||
      !Write(stream, artifact_hash)) {
    return {StatusCode::kIoError, "failed to write FALCONN index header"};
  }
  stream.write(reinterpret_cast<const char*>(external_ids_.data()),
               static_cast<std::streamsize>(external_ids_.size() *
                                            sizeof(external_ids_[0])));
  stream.write(reinterpret_cast<const char*>(vectors_.data()),
               static_cast<std::streamsize>(vectors_.size() * sizeof(float)));
  return stream.good()
             ? Status::Ok()
             : Status(StatusCode::kIoError, "failed to write FALCONN index");
}

Status FalconnIndex::load(const std::string& path) {
  if (path.empty()) return Status::Invalid("path is required");
  std::unique_lock lock(mutex_);
  std::ifstream stream(path, std::ios::binary);
  char magic[sizeof(kMagic)]{};
  std::uint32_t version = 0;
  std::uint32_t dimension = 0;
  std::uint32_t metric = 0;
  std::uint64_t count = 0;
  std::uint32_t family = 0;
  std::uint32_t distance = 0;
  std::uint32_t storage = 0;
  std::uint64_t probes = 0;
  std::uint64_t max_candidates = 0;
  std::uint64_t expected_hash = 0;
  std::int32_t hash_functions = 0;
  std::int32_t table_count = 0;
  std::int32_t setup_threads = 0;
  std::int32_t last_cp_dimension = 0;
  std::int32_t rotations = 0;
  falconn::LSHConstructionParameters parameters;
  stream.read(magic, sizeof(magic));
  if (!Read(stream, &version) || !Read(stream, &dimension) ||
      !Read(stream, &metric) || !Read(stream, &count) ||
      !Read(stream, &family) || !Read(stream, &distance) ||
      !Read(stream, &hash_functions) || !Read(stream, &table_count) ||
      !Read(stream, &storage) || !Read(stream, &setup_threads) ||
      !Read(stream, &parameters.seed) || !Read(stream, &last_cp_dimension) ||
      !Read(stream, &rotations) || !Read(stream, &probes) ||
      !Read(stream, &max_candidates) || !Read(stream, &expected_hash) ||
      std::memcmp(magic, kMagic, sizeof(magic)) != 0 ||
      version != kFormatVersion ||
      count > std::numeric_limits<std::size_t>::max()) {
    return {StatusCode::kIoError, "invalid FALCONN index header"};
  }
  if (dimension != spec_.dimension ||
      metric != static_cast<std::uint32_t>(spec_.metric)) {
    return {StatusCode::kFailedPrecondition,
            "FALCONN index does not match index spec"};
  }
  parameters.dimension = static_cast<std::int_fast32_t>(dimension);
  parameters.lsh_family = static_cast<falconn::LSHFamily>(family);
  parameters.distance_function =
      static_cast<falconn::DistanceFunction>(distance);
  parameters.storage_hash_table =
      static_cast<falconn::StorageHashTable>(storage);
  parameters.k = hash_functions;
  parameters.l = table_count;
  parameters.num_setup_threads = setup_threads;
  parameters.last_cp_dimension = last_cp_dimension;
  parameters.num_rotations = rotations;
  parameters.feature_hashing_dimension = -1;
  auto status = ValidateEncodedParameters(parameters, dimension, count);
  if (!status.ok()) return status;
  const auto expected_distance =
      spec_.metric == Metric::kL2Squared
          ? falconn::DistanceFunction::EuclideanSquared
          : falconn::DistanceFunction::NegativeInnerProduct;
  if (parameters.distance_function != expected_distance ||
      probes < static_cast<std::uint64_t>(parameters.l) ||
      probes > static_cast<std::uint64_t>(
                   std::numeric_limits<std::int_fast64_t>::max()) ||
      max_candidates > static_cast<std::uint64_t>(
                           std::numeric_limits<std::int_fast64_t>::max())) {
    return {StatusCode::kIoError, "invalid FALCONN query defaults"};
  }
  const auto payload_start = stream.tellg();
  stream.seekg(0, std::ios::end);
  const auto payload_end = stream.tellg();
  const auto record_size = sizeof(std::int64_t) +
                           static_cast<std::uint64_t>(dimension) * sizeof(float);
  if (count > std::numeric_limits<std::size_t>::max() / dimension ||
      count > std::numeric_limits<std::uint64_t>::max() / record_size) {
    return {StatusCode::kIoError, "invalid FALCONN index length"};
  }
  const auto payload_bytes = count * record_size;
  if (payload_start < 0 || payload_end < payload_start ||
      payload_bytes > static_cast<std::uint64_t>(
                          std::numeric_limits<std::streamsize>::max()) ||
      static_cast<std::uint64_t>(payload_end - payload_start) !=
          payload_bytes) {
    return {StatusCode::kIoError, "invalid FALCONN index length"};
  }
  stream.clear();
  stream.seekg(payload_start);
  std::vector<std::int64_t> ids(static_cast<std::size_t>(count));
  std::vector<float> vectors(static_cast<std::size_t>(count) * dimension);
  stream.read(reinterpret_cast<char*>(ids.data()),
              static_cast<std::streamsize>(ids.size() * sizeof(ids[0])));
  stream.read(reinterpret_cast<char*>(vectors.data()),
              static_cast<std::streamsize>(vectors.size() * sizeof(float)));
  if (!stream) return {StatusCode::kIoError, "truncated FALCONN index"};
  std::unordered_set<std::int64_t> unique_ids;
  unique_ids.reserve(ids.size());
  for (const auto id : ids) {
    if (id < 0 || !unique_ids.insert(id).second) {
      return {StatusCode::kIoError, "invalid external id in FALCONN index"};
    }
  }
  for (std::size_t row = 0; row < count; ++row) {
    double norm = 0.0;
    for (std::size_t column = 0; column < dimension; ++column) {
      const auto value = vectors[row * dimension + column];
      if (!std::isfinite(value)) {
        return {StatusCode::kIoError, "non-finite vector in FALCONN index"};
      }
      norm += static_cast<double>(value) * value;
    }
    if (spec_.metric == Metric::kCosineDistance &&
        (norm < 0.99 || norm > 1.01)) {
      return {StatusCode::kIoError,
              "invalid normalized vector in FALCONN index"};
    }
  }
  if (HashArtifact(dimension, metric, count, family, distance, hash_functions,
                   table_count, storage, setup_threads, parameters.seed,
                   last_cp_dimension, rotations, probes, max_candidates, ids,
                   vectors) != expected_hash) {
    return {StatusCode::kIoError, "FALCONN index checksum mismatch"};
  }
  BuildSettings settings{parameters, static_cast<std::size_t>(probes),
                         static_cast<std::size_t>(max_candidates)};
  std::unique_ptr<Impl> new_impl;
  status = ConstructImpl(vectors, static_cast<std::size_t>(count), settings,
                         &new_impl);
  if (!status.ok()) return status;
  impl_.reset();
  vectors_ = std::move(vectors);
  external_ids_ = std::move(ids);
  impl_ = std::move(new_impl);
  num_probes_ = static_cast<std::size_t>(probes);
  max_num_candidates_ = static_cast<std::size_t>(max_candidates);
  return Status::Ok();
}

IndexStats FalconnIndex::stats() const {
  std::shared_lock lock(mutex_);
  return {external_ids_.size(), 0,
          vectors_.size() * sizeof(float) +
              external_ids_.size() * sizeof(std::int64_t)};
}

}  // namespace ann::falconn_adapter
