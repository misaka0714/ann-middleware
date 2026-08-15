#include <cuda_runtime_api.h>

#include <cuvs/neighbors/ivf_rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

constexpr std::array<char, 8> kRequestMagic{'A', 'N', 'N', 'W', 'R', 'Q', '0',
                                             '1'};
constexpr std::array<char, 8> kResponseMagic{'A', 'N', 'N', 'W', 'R', 'S', '0',
                                              '1'};
constexpr std::array<char, 8> kArtifactMagic{'A', 'N', 'N', 'R', 'B', 'T', 'Q',
                                              '1'};
constexpr std::string_view kIdentity =
    "cuvs-rabitq/26.08.00@90eaea0c7991f31b6130e28fe824e78b410e44fc";
constexpr std::uint32_t kProtocolVersion = 1;
constexpr std::uint32_t kArtifactVersion = 1;
constexpr std::uint32_t kHello = 1;
constexpr std::uint32_t kBuild = 2;
constexpr std::uint32_t kSearch = 3;
constexpr std::uint32_t kSave = 4;
constexpr std::uint32_t kLoad = 5;
constexpr std::uint32_t kOk = 0;
constexpr std::uint32_t kInvalidArgument = 1;
constexpr std::uint32_t kFailedPrecondition = 5;
constexpr std::uint32_t kResourceExhausted = 6;
constexpr std::uint32_t kIoError = 7;
constexpr std::uint32_t kBackendError = 8;
constexpr std::uint32_t kInternal = 9;
constexpr std::uint64_t kMaximumMetadataBytes = 1ULL << 20;
constexpr std::uint64_t kMaximumFrameBytes = 1ULL << 40;
constexpr std::uint32_t kMaximumIvfLists = 1U << 24;
constexpr std::uint64_t kFnvOffset = 14695981039346656037ULL;
constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

class WorkerError : public std::runtime_error {
 public:
  WorkerError(std::uint32_t status, std::string message)
      : std::runtime_error(std::move(message)), status_(status) {}

  [[nodiscard]] std::uint32_t status() const noexcept { return status_; }

 private:
  std::uint32_t status_;
};

[[noreturn]] void Invalid(std::string message) {
  throw WorkerError(kInvalidArgument, std::move(message));
}

[[noreturn]] void Io(std::string message) {
  throw WorkerError(kIoError, std::move(message));
}

[[noreturn]] void Backend(std::string message) {
  throw WorkerError(kBackendError, std::move(message));
}

[[noreturn]] void FailedPrecondition(std::string message) {
  throw WorkerError(kFailedPrecondition, std::move(message));
}

bool ReadExactOrEof(int descriptor, std::span<std::byte> output) {
  std::size_t offset = 0;
  while (offset < output.size()) {
    const auto count =
        ::read(descriptor, output.data() + offset, output.size() - offset);
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(),
                              "read worker request");
    }
    if (count == 0) {
      if (offset == 0) return false;
      Io("truncated worker request");
    }
    offset += static_cast<std::size_t>(count);
  }
  return true;
}

void ReadExact(int descriptor, std::span<std::byte> output) {
  if (!ReadExactOrEof(descriptor, output)) Io("truncated worker request");
}

void WriteAll(int descriptor, std::span<const std::byte> input) {
  std::size_t offset = 0;
  while (offset < input.size()) {
    const auto count =
        ::write(descriptor, input.data() + offset, input.size() - offset);
    if (count < 0) {
      if (errno == EINTR) continue;
      throw std::system_error(errno, std::generic_category(),
                              "write worker response");
    }
    if (count == 0) Io("worker response socket closed");
    offset += static_cast<std::size_t>(count);
  }
}

void WriteDiagnostic(std::string_view input) noexcept {
  std::size_t offset = 0;
  while (offset < input.size()) {
    const auto count =
        ::write(STDERR_FILENO, input.data() + offset, input.size() - offset);
    if (count < 0) {
      if (errno == EINTR) continue;
      return;
    }
    if (count == 0) return;
    offset += static_cast<std::size_t>(count);
  }
}

template <typename T>
void Append(std::vector<std::byte>* output, T value) {
  static_assert(std::is_integral_v<T> || std::is_floating_point_v<T>);
  const auto* bytes = reinterpret_cast<const std::byte*>(&value);
  output->insert(output->end(), bytes, bytes + sizeof(value));
}

class Cursor {
 public:
  explicit Cursor(std::span<const std::byte> input) : input_(input) {}

  template <typename T>
  T Read() {
    static_assert(std::is_integral_v<T> || std::is_floating_point_v<T>);
    if (offset_ > input_.size() || input_.size() - offset_ < sizeof(T)) {
      Invalid("truncated binary metadata");
    }
    T value{};
    std::memcpy(&value, input_.data() + offset_, sizeof(T));
    offset_ += sizeof(T);
    return value;
  }

  std::span<const std::byte> Take(std::size_t bytes) {
    if (offset_ > input_.size() || input_.size() - offset_ < bytes) {
      Invalid("truncated binary metadata");
    }
    const auto result = input_.subspan(offset_, bytes);
    offset_ += bytes;
    return result;
  }

  void Finish() const {
    if (offset_ != input_.size()) Invalid("trailing binary metadata");
  }

 private:
  std::span<const std::byte> input_;
  std::size_t offset_{0};
};

std::uint64_t Hash(std::span<const std::byte> input,
                   std::uint64_t hash = kFnvOffset) {
  for (const auto value : input) {
    hash ^= static_cast<std::uint8_t>(value);
    hash *= kFnvPrime;
  }
  return hash;
}

std::pair<std::uint64_t, std::uint64_t> HashFile(
    const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) Io("cannot open native RaBitQ artifact: " + path.string());
  std::array<char, 1U << 20> buffer{};
  std::uint64_t size = 0;
  std::uint64_t hash = kFnvOffset;
  while (input) {
    input.read(buffer.data(), buffer.size());
    const auto count = input.gcount();
    if (count > 0) {
      if (size > std::numeric_limits<std::uint64_t>::max() -
                     static_cast<std::uint64_t>(count)) {
        Io("native artifact size overflows uint64");
      }
      size += static_cast<std::uint64_t>(count);
      hash = Hash({reinterpret_cast<const std::byte*>(buffer.data()),
                   static_cast<std::size_t>(count)},
                  hash);
    }
  }
  if (!input.eof()) Io("failed reading native RaBitQ artifact");
  return {size, hash};
}

void CudaCheck(cudaError_t status, std::string_view operation) {
  if (status != cudaSuccess) {
    Backend(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

void WriteResponse(int descriptor, std::uint32_t command,
                   std::uint32_t status, std::string_view metadata,
                   std::span<const std::byte> data) {
  std::vector<std::byte> header;
  header.reserve(36);
  header.insert(header.end(),
                reinterpret_cast<const std::byte*>(kResponseMagic.data()),
                reinterpret_cast<const std::byte*>(kResponseMagic.data()) +
                    kResponseMagic.size());
  Append(&header, kProtocolVersion);
  Append(&header, command);
  Append(&header, status);
  Append(&header, static_cast<std::uint64_t>(metadata.size()));
  Append(&header, static_cast<std::uint64_t>(data.size()));
  WriteAll(descriptor, header);
  WriteAll(descriptor,
           {reinterpret_cast<const std::byte*>(metadata.data()),
            metadata.size()});
  WriteAll(descriptor, data);
}

struct BuildConfig {
  std::uint32_t n_lists{};
  std::uint32_t bits_per_dim{};
  std::uint32_t kmeans_n_iters{};
  std::uint32_t max_train_points_per_cluster{};
  bool fast_quantize{};
  std::uint64_t streaming_batch_size{};
  bool force_streaming{};
};

using Index = cuvs::neighbors::ivf_rabitq::index<std::int64_t>;

struct State {
  std::unique_ptr<Index> index;
  BuildConfig config;
  std::vector<std::int64_t> ids;
  std::filesystem::path canonical_path;

  ~State() {
    index.reset();
    std::error_code ignored;
    if (!canonical_path.empty()) {
      std::filesystem::remove(canonical_path, ignored);
    }
  }
};

std::vector<std::byte> Stats(std::size_t count) {
  std::vector<std::byte> output;
  output.reserve(24);
  Append(&output, static_cast<std::uint64_t>(count));
  Append(&output, std::uint64_t{0});
  // The experimental upstream index has no public resident-memory accessor.
  Append(&output, std::uint64_t{0});
  return output;
}

std::filesystem::path Sidecar(const std::filesystem::path& path) {
  return path.string() + ".annmeta";
}

std::filesystem::path Temporary(const std::filesystem::path& path) {
  return path.string() + ".tmp." + std::to_string(::getpid());
}

std::vector<std::byte> ReadFile(const std::filesystem::path& path,
                                std::uint64_t maximum_bytes) {
  std::error_code error;
  const auto size = std::filesystem::file_size(path, error);
  if (error || size > maximum_bytes ||
      size > std::numeric_limits<std::size_t>::max()) {
    Io("invalid RaBitQ metadata sidecar: " + path.string());
  }
  std::vector<std::byte> output(static_cast<std::size_t>(size));
  std::ifstream input(path, std::ios::binary);
  if (!input ||
      (size != 0 &&
       !input.read(reinterpret_cast<char*>(output.data()), output.size()))) {
    Io("cannot read RaBitQ metadata sidecar: " + path.string());
  }
  return output;
}

class Worker {
 public:
  Worker() = default;

  std::pair<std::string, std::vector<std::byte>> Dispatch(
      std::uint32_t command, std::span<const std::byte> metadata,
      std::span<const std::byte> data) {
    switch (command) {
      case kHello: return Hello(metadata, data);
      case kBuild: return Build(metadata, data);
      case kSearch: return Search(metadata, data);
      case kSave: return Save(metadata, data);
      case kLoad: return Load(metadata, data);
      default: Invalid("unsupported worker command");
    }
  }

 private:
  void Ready() const {
    if (dimension_ == 0) {
      throw WorkerError(kFailedPrecondition,
                        "worker has not completed the hello handshake");
    }
  }

  const State& Built() const {
    Ready();
    if (!state_) {
      throw WorkerError(kFailedPrecondition, "index has not been built");
    }
    return *state_;
  }

  State& Built() {
    return const_cast<State&>(std::as_const(*this).Built());
  }

  std::filesystem::path NewCanonicalPath() {
    if (canonical_generation_ == std::numeric_limits<std::uint64_t>::max()) {
      throw WorkerError(kResourceExhausted,
                        "RaBitQ canonical artifact counter exhausted");
    }
    ++canonical_generation_;
    return std::filesystem::temp_directory_path() /
           ("ann_cuvs_rabitq_" + std::to_string(::getpid()) + "_" +
            std::to_string(canonical_generation_) + ".index");
  }

  std::pair<std::string, std::vector<std::byte>> Hello(
      std::span<const std::byte> metadata,
      std::span<const std::byte> data) {
    if (!data.empty()) Invalid("hello request has trailing data");
    Cursor input(metadata);
    const auto dimension = input.Read<std::uint32_t>();
    const auto metric = input.Read<std::uint32_t>();
    input.Finish();
    if (dimension == 0) Invalid("dimension must be positive");
    if (metric != 0) Invalid("cuVS RaBitQ supports only squared L2");
    dimension_ = dimension;
    state_.reset();
    return {std::string(kIdentity), {}};
  }

  std::pair<std::string, std::vector<std::byte>> Build(
      std::span<const std::byte> metadata,
      std::span<const std::byte> data) {
    Ready();
    Cursor input(metadata);
    const auto rows64 = input.Read<std::uint64_t>();
    BuildConfig config;
    config.n_lists = input.Read<std::uint32_t>();
    config.bits_per_dim = input.Read<std::uint32_t>();
    config.kmeans_n_iters = input.Read<std::uint32_t>();
    config.max_train_points_per_cluster = input.Read<std::uint32_t>();
    const auto fast_quantize = input.Read<std::uint32_t>();
    config.streaming_batch_size = input.Read<std::uint64_t>();
    const auto force_streaming = input.Read<std::uint32_t>();
    input.Finish();
    if (rows64 == 0 || rows64 > std::numeric_limits<std::uint32_t>::max() ||
        rows64 > std::numeric_limits<std::size_t>::max()) {
      Invalid("invalid RaBitQ row count");
    }
    const auto rows = static_cast<std::size_t>(rows64);
    if (config.n_lists == 0 || config.n_lists > rows ||
        config.n_lists > kMaximumIvfLists ||
        config.bits_per_dim < 1 || config.bits_per_dim > 9 ||
        config.kmeans_n_iters == 0 ||
        config.max_train_points_per_cluster == 0 ||
        config.streaming_batch_size == 0 || fast_quantize > 1 ||
        force_streaming > 1 ||
        config.streaming_batch_size > std::numeric_limits<std::size_t>::max()) {
      Invalid("invalid RaBitQ build parameters");
    }
    config.fast_quantize = fast_quantize != 0;
    config.force_streaming = force_streaming != 0;
    if (rows > std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t) ||
        rows > std::numeric_limits<std::size_t>::max() / dimension_ ||
        rows * dimension_ >
            std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      Invalid("RaBitQ build payload size overflow");
    }
    const auto id_bytes = rows * sizeof(std::int64_t);
    const auto vector_count = rows * dimension_;
    const auto vector_bytes = vector_count * sizeof(float);
    if (id_bytes > std::numeric_limits<std::size_t>::max() - vector_bytes ||
        data.size() != id_bytes + vector_bytes) {
      Invalid("invalid RaBitQ build payload size");
    }
    std::vector<std::int64_t> ids(rows);
    std::memcpy(ids.data(), data.data(), id_bytes);
    std::unordered_set<std::int64_t> unique;
    unique.reserve(rows);
    for (const auto id : ids) {
      if (id < 0 || !unique.insert(id).second) {
        Invalid("ids must be unique and non-negative");
      }
    }
    std::vector<float> vectors(vector_count);
    std::memcpy(vectors.data(), data.data() + id_bytes, vector_bytes);
    if (std::any_of(vectors.begin(), vectors.end(),
                    [](float value) { return !std::isfinite(value); })) {
      Invalid("vectors contain NaN or Inf");
    }

    cuvs::neighbors::ivf_rabitq::index_params params;
    params.n_lists = config.n_lists;
    params.bits_per_dim = config.bits_per_dim;
    params.kmeans_n_iters = config.kmeans_n_iters;
    params.max_train_points_per_cluster =
        config.max_train_points_per_cluster;
    params.fast_quantize_flag = config.fast_quantize;
    params.streaming_batch_size =
        static_cast<std::size_t>(config.streaming_batch_size);
    params.force_streaming = config.force_streaming;
    const auto view = raft::make_host_matrix_view<const float, std::int64_t>(
        vectors.data(), static_cast<std::int64_t>(rows), dimension_);
    auto built_index = std::make_unique<Index>(
        cuvs::neighbors::ivf_rabitq::build(handle_, params, view));
    raft::resource::sync_stream(handle_);
    if (built_index->size() != static_cast<std::int64_t>(rows) ||
        built_index->dim() != dimension_) {
      Backend("cuVS returned an inconsistent RaBitQ index");
    }

    // The pinned experimental implementation requires a serialize/deserialize
    // pass to transpose and reorganize a newly built index before it can be
    // searched (the upstream tests follow the same sequence).
    const auto canonical_path = NewCanonicalPath();
    std::error_code ignored;
    std::filesystem::remove(canonical_path, ignored);
    auto next_index = std::make_unique<Index>(handle_);
    try {
      cuvs::neighbors::ivf_rabitq::serialize(
          handle_, canonical_path.string(), *built_index);
      raft::resource::sync_stream(handle_);
      cuvs::neighbors::ivf_rabitq::deserialize(
          handle_, canonical_path.string(), next_index.get());
      raft::resource::sync_stream(handle_);
    } catch (...) {
      std::filesystem::remove(canonical_path, ignored);
      throw;
    }
    if (next_index->size() != static_cast<std::int64_t>(rows) ||
        next_index->dim() != dimension_) {
      std::filesystem::remove(canonical_path, ignored);
      Backend("cuVS returned an inconsistent canonical RaBitQ index");
    }
    auto next = std::make_unique<State>();
    next->index = std::move(next_index);
    next->config = config;
    next->ids = std::move(ids);
    next->canonical_path = canonical_path;
    state_ = std::move(next);
    return {{}, Stats(rows)};
  }

  std::pair<std::string, std::vector<std::byte>> Search(
      std::span<const std::byte> metadata,
      std::span<const std::byte> data) {
    auto& state = Built();
    Cursor input(metadata);
    const auto query_rows64 = input.Read<std::uint64_t>();
    const auto requested_k = input.Read<std::uint32_t>();
    const auto requested_probes = input.Read<std::uint32_t>();
    const auto mode = input.Read<std::uint32_t>();
    input.Finish();
    if (query_rows64 == 0 ||
        query_rows64 > std::numeric_limits<std::int64_t>::max() ||
        query_rows64 > std::numeric_limits<std::size_t>::max() ||
        requested_k == 0 || mode > 3) {
      Invalid("invalid RaBitQ search parameters");
    }
    const auto rows = static_cast<std::size_t>(query_rows64);
    const auto n_probes = requested_probes == 0
                              ? std::min<std::uint32_t>(20, state.config.n_lists)
                              : requested_probes;
    if (n_probes == 0 || n_probes > state.config.n_lists) {
      Invalid("n_probes must not exceed n_lists");
    }
    if (rows > std::numeric_limits<std::size_t>::max() / dimension_ ||
        rows * dimension_ >
            std::numeric_limits<std::size_t>::max() / sizeof(float)) {
      Invalid("RaBitQ query payload size overflow");
    }
    const auto query_count = rows * dimension_;
    if (data.size() != query_count * sizeof(float)) {
      Invalid("invalid RaBitQ query payload size");
    }
    std::vector<float> queries(query_count);
    std::memcpy(queries.data(), data.data(), data.size());
    if (std::any_of(queries.begin(), queries.end(),
                    [](float value) { return !std::isfinite(value); })) {
      Invalid("queries contain NaN or Inf");
    }

    const auto internal_k = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(requested_k, state.ids.size()));
    const auto stream = raft::resource::get_cuda_stream(handle_).value();
    auto device_queries = raft::make_device_matrix<float, std::int64_t>(
        handle_, static_cast<std::int64_t>(rows), dimension_);
    CudaCheck(cudaMemcpyAsync(device_queries.data_handle(), queries.data(),
                              queries.size() * sizeof(float),
                              cudaMemcpyHostToDevice, stream),
              "copy queries to GPU");
    auto device_ids = raft::make_device_matrix<std::int64_t, std::int64_t>(
        handle_, static_cast<std::int64_t>(rows), internal_k);
    auto device_distances = raft::make_device_matrix<float, std::int64_t>(
        handle_, static_cast<std::int64_t>(rows), internal_k);
    cuvs::neighbors::ivf_rabitq::search_params params;
    params.n_probes = n_probes;
    params.mode = static_cast<cuvs::neighbors::ivf_rabitq::search_mode>(mode);
    const auto query_view =
        raft::make_device_matrix_view<const float, std::int64_t>(
            device_queries.data_handle(), static_cast<std::int64_t>(rows),
            dimension_);
    cuvs::neighbors::ivf_rabitq::search(
        handle_, params, *state.index, query_view, device_ids.view(),
        device_distances.view());
    const auto internal_count = rows * static_cast<std::size_t>(internal_k);
    std::vector<std::int64_t> internal_ids(internal_count);
    std::vector<float> internal_distances(internal_count);
    CudaCheck(cudaMemcpyAsync(internal_ids.data(), device_ids.data_handle(),
                              internal_ids.size() * sizeof(std::int64_t),
                              cudaMemcpyDeviceToHost, stream),
              "copy neighbor ids from GPU");
    CudaCheck(cudaMemcpyAsync(
                  internal_distances.data(), device_distances.data_handle(),
                  internal_distances.size() * sizeof(float),
                  cudaMemcpyDeviceToHost, stream),
              "copy neighbor distances from GPU");
    raft::resource::sync_stream(handle_);

    if (rows > std::numeric_limits<std::size_t>::max() / requested_k) {
      throw WorkerError(kResourceExhausted,
                        "RaBitQ search result size overflow");
    }
    const auto output_count = rows * static_cast<std::size_t>(requested_k);
    std::vector<std::int64_t> output_ids(output_count, -1);
    std::vector<float> output_distances(
        output_count, std::numeric_limits<float>::infinity());
    for (std::size_t row = 0; row < rows; ++row) {
      std::vector<std::pair<float, std::int64_t>> neighbors;
      neighbors.reserve(internal_k);
      for (std::size_t rank = 0; rank < internal_k; ++rank) {
        const auto source = row * internal_k + rank;
        const auto internal_id = internal_ids[source];
        if (internal_id < 0 ||
            static_cast<std::uint64_t>(internal_id) >= state.ids.size() ||
            !std::isfinite(internal_distances[source])) {
          Backend("cuVS returned an invalid RaBitQ neighbor at query " +
                  std::to_string(row) + ", rank " + std::to_string(rank) +
                  ": id=" + std::to_string(internal_id) +
                  ", distance=" +
                  std::to_string(internal_distances[source]));
        }
        neighbors.emplace_back(internal_distances[source], internal_id);
      }
      std::sort(neighbors.begin(), neighbors.end());
      for (std::size_t rank = 0; rank < neighbors.size(); ++rank) {
        const auto target = row * requested_k + rank;
        const auto [distance, internal_id] = neighbors[rank];
        output_ids[target] = state.ids[static_cast<std::size_t>(internal_id)];
        output_distances[target] = distance;
      }
    }
    std::vector<std::byte> output;
    if (rows > std::numeric_limits<std::size_t>::max() /
                   sizeof(std::uint32_t) ||
        output_count >
            (std::numeric_limits<std::size_t>::max() -
             rows * sizeof(std::uint32_t)) /
                (sizeof(std::int64_t) + sizeof(float))) {
      throw WorkerError(kResourceExhausted,
                        "RaBitQ search response size overflow");
    }
    const auto response_bytes = rows * sizeof(std::uint32_t) +
                                output_count *
                                    (sizeof(std::int64_t) + sizeof(float));
    if (response_bytes > kMaximumFrameBytes) {
      throw WorkerError(kResourceExhausted,
                        "RaBitQ search response exceeds worker limit");
    }
    output.reserve(response_bytes);
    for (std::size_t row = 0; row < rows; ++row) Append(&output, internal_k);
    const auto* id_bytes = reinterpret_cast<const std::byte*>(output_ids.data());
    output.insert(output.end(), id_bytes,
                  id_bytes + output_ids.size() * sizeof(std::int64_t));
    const auto* distance_bytes =
        reinterpret_cast<const std::byte*>(output_distances.data());
    output.insert(output.end(), distance_bytes,
                  distance_bytes + output_distances.size() * sizeof(float));
    return {{}, std::move(output)};
  }

  std::pair<std::string, std::vector<std::byte>> Save(
      std::span<const std::byte> metadata,
      std::span<const std::byte> data) {
    auto& state = Built();
    if (!data.empty() || metadata.empty()) Invalid("invalid save request");
    const std::filesystem::path path(
        std::string(reinterpret_cast<const char*>(metadata.data()),
                    metadata.size()));
    const auto sidecar = Sidecar(path);
    const auto native_temp = Temporary(path);
    const auto sidecar_temp = Temporary(sidecar);
    std::error_code ignored;
    std::filesystem::remove(native_temp, ignored);
    std::filesystem::remove(sidecar_temp, ignored);
    try {
      std::error_code copy_error;
      std::filesystem::copy_file(state.canonical_path, native_temp,
                                 std::filesystem::copy_options::overwrite_existing,
                                 copy_error);
      if (copy_error) {
        Io("cannot stage native RaBitQ artifact: " + copy_error.message());
      }
      const auto [native_size, native_hash] = HashFile(native_temp);
      std::vector<std::byte> artifact;
      artifact.insert(artifact.end(),
                      reinterpret_cast<const std::byte*>(kArtifactMagic.data()),
                      reinterpret_cast<const std::byte*>(kArtifactMagic.data()) +
                          kArtifactMagic.size());
      Append(&artifact, kArtifactVersion);
      Append(&artifact, dimension_);
      Append(&artifact, std::uint32_t{0});
      Append(&artifact, state.config.n_lists);
      Append(&artifact, state.config.bits_per_dim);
      Append(&artifact, static_cast<std::uint64_t>(state.ids.size()));
      Append(&artifact, native_size);
      Append(&artifact, native_hash);
      Append(&artifact, static_cast<std::uint32_t>(kIdentity.size()));
      artifact.insert(
          artifact.end(),
          reinterpret_cast<const std::byte*>(kIdentity.data()),
          reinterpret_cast<const std::byte*>(kIdentity.data()) +
              kIdentity.size());
      const auto* ids = reinterpret_cast<const std::byte*>(state.ids.data());
      artifact.insert(artifact.end(), ids,
                      ids + state.ids.size() * sizeof(std::int64_t));
      Append(&artifact, Hash(artifact));
      std::ofstream output(sidecar_temp,
                           std::ios::binary | std::ios::trunc);
      if (!output ||
          !output.write(reinterpret_cast<const char*>(artifact.data()),
                        artifact.size()) ||
          !output.flush()) {
        Io("cannot write RaBitQ metadata sidecar");
      }
      output.close();
      if (!output) Io("cannot close RaBitQ metadata sidecar");
      std::error_code error;
      std::filesystem::rename(native_temp, path, error);
      if (error) Io("cannot publish native RaBitQ artifact: " + error.message());
      std::filesystem::rename(sidecar_temp, sidecar, error);
      if (error) Io("cannot publish RaBitQ metadata sidecar: " + error.message());
    } catch (...) {
      std::filesystem::remove(native_temp, ignored);
      std::filesystem::remove(sidecar_temp, ignored);
      throw;
    }
    return {{}, {}};
  }

  std::pair<std::string, std::vector<std::byte>> Load(
      std::span<const std::byte> metadata,
      std::span<const std::byte> data) {
    Ready();
    if (!data.empty() || metadata.empty()) Invalid("invalid load request");
    const std::filesystem::path path(
        std::string(reinterpret_cast<const char*>(metadata.data()),
                    metadata.size()));
    auto artifact = ReadFile(Sidecar(path), kMaximumFrameBytes);
    constexpr std::size_t kFixedBytes = 8 + 4 * 5 + 8 * 3 + 4 + 8;
    if (artifact.size() < kFixedBytes) Io("truncated RaBitQ metadata sidecar");
    std::uint64_t stored_checksum = 0;
    std::memcpy(&stored_checksum,
                artifact.data() + artifact.size() - sizeof(stored_checksum),
                sizeof(stored_checksum));
    if (Hash(std::span<const std::byte>(artifact).first(
            artifact.size() - sizeof(stored_checksum))) != stored_checksum) {
      Io("RaBitQ metadata checksum mismatch");
    }
    Cursor input(std::span<const std::byte>(artifact).first(
        artifact.size() - sizeof(stored_checksum)));
    const auto magic = input.Take(kArtifactMagic.size());
    if (!std::equal(magic.begin(), magic.end(),
                    reinterpret_cast<const std::byte*>(kArtifactMagic.data()))) {
      Io("invalid RaBitQ metadata magic");
    }
    const auto version = input.Read<std::uint32_t>();
    const auto dimension = input.Read<std::uint32_t>();
    const auto metric = input.Read<std::uint32_t>();
    const auto n_lists = input.Read<std::uint32_t>();
    const auto bits_per_dim = input.Read<std::uint32_t>();
    const auto count64 = input.Read<std::uint64_t>();
    const auto native_size = input.Read<std::uint64_t>();
    const auto native_hash = input.Read<std::uint64_t>();
    const auto identity_size = input.Read<std::uint32_t>();
    if (version != kArtifactVersion) {
      FailedPrecondition("unsupported RaBitQ artifact version");
    }
    if (dimension != dimension_ || metric != 0) {
      FailedPrecondition(
          "RaBitQ artifact dimension or metric does not match the index spec");
    }
    if (count64 == 0 || count64 > std::numeric_limits<std::uint32_t>::max() ||
        count64 > std::numeric_limits<std::size_t>::max() || n_lists == 0 ||
        n_lists > count64 || n_lists > kMaximumIvfLists ||
        bits_per_dim < 1 || bits_per_dim > 9 ||
        identity_size != kIdentity.size()) {
      Io("incompatible RaBitQ metadata sidecar");
    }
    const auto identity = input.Take(identity_size);
    if (!std::equal(identity.begin(), identity.end(),
                    reinterpret_cast<const std::byte*>(kIdentity.data()))) {
      FailedPrecondition(
          "RaBitQ artifact was produced by a different upstream revision");
    }
    const auto count = static_cast<std::size_t>(count64);
    if (count > std::numeric_limits<std::size_t>::max() /
                    sizeof(std::int64_t)) {
      Io("RaBitQ id map size overflow");
    }
    const auto id_bytes = input.Take(count * sizeof(std::int64_t));
    input.Finish();
    std::vector<std::int64_t> ids(count);
    std::memcpy(ids.data(), id_bytes.data(), id_bytes.size());
    std::unordered_set<std::int64_t> unique;
    unique.reserve(ids.size());
    for (const auto id : ids) {
      if (id < 0 || !unique.insert(id).second) {
        Io("RaBitQ artifact contains invalid external ids");
      }
    }
    const auto [actual_size, actual_hash] = HashFile(path);
    if (actual_size != native_size || actual_hash != native_hash) {
      Io("native RaBitQ artifact checksum mismatch");
    }
    const auto canonical_path = NewCanonicalPath();
    std::error_code copy_error;
    std::filesystem::copy_file(path, canonical_path,
                               std::filesystem::copy_options::overwrite_existing,
                               copy_error);
    if (copy_error) {
      std::error_code ignored;
      std::filesystem::remove(canonical_path, ignored);
      Io("cannot stage loaded RaBitQ artifact: " + copy_error.message());
    }
    auto next_index = std::make_unique<Index>(handle_);
    try {
      cuvs::neighbors::ivf_rabitq::deserialize(handle_, canonical_path.string(),
                                                next_index.get());
      raft::resource::sync_stream(handle_);
    } catch (...) {
      std::error_code ignored;
      std::filesystem::remove(canonical_path, ignored);
      throw;
    }
    if (next_index->size() != static_cast<std::int64_t>(count) ||
        next_index->dim() != dimension_) {
      std::error_code ignored;
      std::filesystem::remove(canonical_path, ignored);
      Io("native RaBitQ artifact dimensions do not match metadata");
    }
    auto next = std::make_unique<State>();
    next->index = std::move(next_index);
    next->config.n_lists = n_lists;
    next->config.bits_per_dim = bits_per_dim;
    next->ids = std::move(ids);
    next->canonical_path = canonical_path;
    state_ = std::move(next);
    return {{}, Stats(count)};
  }

  std::uint32_t dimension_{0};
  std::uint64_t canonical_generation_{0};
  raft::resources handle_;
  std::unique_ptr<State> state_;
};

int ParseDevice(int argc, char** argv) {
  if (argc != 3 || std::string_view(argv[1]) != "--device-id") {
    throw std::invalid_argument("usage: ann-cuvs-rabitq-worker --device-id N");
  }
  std::size_t consumed = 0;
  const auto value = std::stoi(argv[2], &consumed);
  if (consumed != std::strlen(argv[2]) || value < 0) {
    throw std::invalid_argument("device id must be non-negative");
  }
  return value;
}

int Run(int input_descriptor, int output_descriptor) {
  Worker worker;
  while (true) {
    std::array<std::byte, 32> header{};
    if (!ReadExactOrEof(input_descriptor, header)) return 0;
    if (std::memcmp(header.data(), kRequestMagic.data(),
                    kRequestMagic.size()) != 0) {
      return 2;
    }
    Cursor cursor(header);
    cursor.Take(kRequestMagic.size());
    const auto version = cursor.Read<std::uint32_t>();
    const auto command = cursor.Read<std::uint32_t>();
    const auto metadata_bytes = cursor.Read<std::uint64_t>();
    const auto data_bytes = cursor.Read<std::uint64_t>();
    cursor.Finish();
    if (version != kProtocolVersion ||
        metadata_bytes > kMaximumMetadataBytes ||
        data_bytes > kMaximumFrameBytes ||
        metadata_bytes > std::numeric_limits<std::size_t>::max() ||
        data_bytes > std::numeric_limits<std::size_t>::max()) {
      WriteResponse(output_descriptor, command, kInvalidArgument,
                    "invalid worker request header", {});
      return 2;
    }
    try {
      std::vector<std::byte> metadata(
          static_cast<std::size_t>(metadata_bytes));
      std::vector<std::byte> data(static_cast<std::size_t>(data_bytes));
      ReadExact(input_descriptor, metadata);
      ReadExact(input_descriptor, data);
      auto [response_metadata, response_data] =
          worker.Dispatch(command, metadata, data);
      WriteResponse(output_descriptor, command, kOk, response_metadata,
                    response_data);
    } catch (const WorkerError& error) {
      WriteResponse(output_descriptor, command, error.status(), error.what(),
                    {});
    } catch (const std::bad_alloc&) {
      WriteResponse(output_descriptor, command, kResourceExhausted,
                    "worker allocation failed", {});
    } catch (const std::exception& error) {
      WriteResponse(output_descriptor, command, kBackendError, error.what(),
                    {});
    } catch (...) {
      WriteResponse(output_descriptor, command, kInternal,
                    "unknown CUDA worker exception", {});
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto device = ParseDevice(argc, argv);
    const auto protocol_output = ::fcntl(STDOUT_FILENO, F_DUPFD_CLOEXEC, 3);
    if (protocol_output < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "duplicate protocol output");
    }
    if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
      throw std::system_error(errno, std::generic_category(),
                              "redirect worker stdout");
    }
    CudaCheck(cudaSetDevice(device), "select CUDA device");
    return Run(STDIN_FILENO, protocol_output);
  } catch (const std::exception& error) {
    const auto message = std::string("cuVS RaBitQ worker startup failed: ") +
                         error.what() + "\n";
    WriteDiagnostic(message);
    return 2;
  }
}
