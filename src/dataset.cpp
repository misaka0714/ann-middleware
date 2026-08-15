#include "ann/dataset.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>

namespace ann {
namespace {

Status IoError(const std::string& message) {
  return {StatusCode::kIoError, message};
}

Status ReadError(const std::string& path, std::size_t row) {
  return IoError("failed to read row " + std::to_string(row) + " from: " +
                 path);
}

std::uint32_t DecodeU32(const std::array<unsigned char, 4>& bytes) {
  return static_cast<std::uint32_t>(bytes[0]) |
         (static_cast<std::uint32_t>(bytes[1]) << 8U) |
         (static_cast<std::uint32_t>(bytes[2]) << 16U) |
         (static_cast<std::uint32_t>(bytes[3]) << 24U);
}

bool ReadU32(std::ifstream& input, std::uint32_t* output) {
  std::array<unsigned char, 4> bytes{};
  if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size())) {
    return false;
  }
  *output = DecodeU32(bytes);
  return true;
}

Status ResolveFileLayout(const std::string& path, std::size_t element_bytes,
                         std::size_t* dimension, std::size_t* rows,
                         std::ifstream* input) {
  input->open(path, std::ios::binary);
  if (!*input) return IoError("failed to open dataset: " + path);

  std::error_code error;
  const auto file_bytes = std::filesystem::file_size(path, error);
  if (error) return IoError("failed to inspect dataset: " + path);
  if (file_bytes < sizeof(std::uint32_t)) {
    return Status::Invalid("dataset is empty or truncated: " + path);
  }

  std::uint32_t encoded_dimension = 0;
  if (!ReadU32(*input, &encoded_dimension)) return ReadError(path, 0);
  if (encoded_dimension == 0 ||
      encoded_dimension >
          static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
    return Status::Invalid("dataset dimension is not a positive int32: " + path);
  }

  const auto max_size = std::numeric_limits<std::size_t>::max();
  if (encoded_dimension >
      (max_size - sizeof(std::uint32_t)) / element_bytes) {
    return Status::Invalid("dataset row size overflows size_t: " + path);
  }
  const std::size_t record_bytes =
      sizeof(std::uint32_t) +
      static_cast<std::size_t>(encoded_dimension) * element_bytes;
  if (file_bytes % record_bytes != 0) {
    return Status::Invalid(
        "dataset size is inconsistent with its first row dimension: " + path);
  }
  const auto encoded_rows = file_bytes / record_bytes;
  if (encoded_rows > max_size) {
    return Status::Invalid("dataset row count overflows size_t: " + path);
  }

  *dimension = encoded_dimension;
  *rows = static_cast<std::size_t>(encoded_rows);
  input->clear();
  input->seekg(0);
  return Status::Ok();
}

Status ResolveFormat(const std::string& path, VectorFileFormat requested,
                     VectorFileFormat* output) {
  if (requested == VectorFileFormat::kFvecs ||
      requested == VectorFileFormat::kBvecs) {
    *output = requested;
    return Status::Ok();
  }
  if (requested != VectorFileFormat::kAuto) {
    return Status::Invalid("invalid vector file format");
  }
  auto extension = std::filesystem::path(path).extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(),
                 [](unsigned char value) {
                   return static_cast<char>(std::tolower(value));
                 });
  if (extension == ".fvecs") {
    *output = VectorFileFormat::kFvecs;
    return Status::Ok();
  }
  if (extension == ".bvecs") {
    *output = VectorFileFormat::kBvecs;
    return Status::Ok();
  }
  return Status::Invalid(
      "cannot infer vector format; use fvecs or bvecs explicitly: " + path);
}

Status ValidateRowDimension(std::ifstream& input, const std::string& path,
                            std::size_t row, std::size_t expected) {
  std::uint32_t actual = 0;
  if (!ReadU32(input, &actual)) return ReadError(path, row);
  if (actual != expected) {
    return Status::Invalid("inconsistent dimension at row " +
                           std::to_string(row) + " in: " + path);
  }
  return Status::Ok();
}

Status ReserveValues(std::size_t rows, std::size_t dimension,
                     std::vector<float>* values, const std::string& path) {
  if (dimension != 0 &&
      rows > std::numeric_limits<std::size_t>::max() / dimension) {
    return Status::Invalid("dataset element count overflows size_t: " + path);
  }
  try {
    values->resize(rows * dimension);
  } catch (const std::bad_alloc&) {
    return {StatusCode::kResourceExhausted,
            "not enough memory to load dataset: " + path};
  } catch (const std::length_error&) {
    return {StatusCode::kResourceExhausted,
            "dataset is too large to load: " + path};
  }
  return Status::Ok();
}

}  // namespace

Status ParseVectorFileFormat(const std::string& value,
                             VectorFileFormat* output) {
  if (output == nullptr) return Status::Invalid("format output is required");
  if (value == "auto") {
    *output = VectorFileFormat::kAuto;
  } else if (value == "fvecs") {
    *output = VectorFileFormat::kFvecs;
  } else if (value == "bvecs") {
    *output = VectorFileFormat::kBvecs;
  } else {
    return Status::Invalid("unsupported vector format: " + value);
  }
  return Status::Ok();
}

Status LoadVectorDataset(const std::string& path,
                         VectorFileFormat format,
                         const DatasetLoadOptions& options,
                         DenseDataset* output) {
  if (output == nullptr) return Status::Invalid("dataset output is required");
  if (path.empty()) return Status::Invalid("dataset path is required");

  VectorFileFormat resolved = VectorFileFormat::kAuto;
  auto status = ResolveFormat(path, format, &resolved);
  if (!status.ok()) return status;
  const std::size_t element_bytes =
      resolved == VectorFileFormat::kFvecs ? sizeof(float) : sizeof(std::uint8_t);

  std::ifstream input;
  std::size_t dimension = 0;
  std::size_t file_rows = 0;
  status = ResolveFileLayout(path, element_bytes, &dimension, &file_rows, &input);
  if (!status.ok()) return status;
  const std::size_t rows =
      options.max_rows == 0 ? file_rows : std::min(file_rows, options.max_rows);

  DenseDataset result;
  result.rows = rows;
  result.dimension = dimension;
  status = ReserveValues(rows, dimension, &result.values, path);
  if (!status.ok()) return status;

  std::vector<std::uint8_t> bytes;
  if (resolved == VectorFileFormat::kBvecs) {
    try {
      bytes.resize(dimension);
    } catch (const std::bad_alloc&) {
      return {StatusCode::kResourceExhausted,
              "not enough memory to decode dataset: " + path};
    } catch (const std::length_error&) {
      return {StatusCode::kResourceExhausted,
              "dataset row is too large to decode: " + path};
    }
  }
  for (std::size_t row = 0; row < rows; ++row) {
    status = ValidateRowDimension(input, path, row, dimension);
    if (!status.ok()) return status;
    float* destination = result.values.data() + row * dimension;
    if (resolved == VectorFileFormat::kFvecs) {
      if constexpr (std::endian::native == std::endian::little) {
        const auto byte_count =
            static_cast<std::streamsize>(dimension * sizeof(float));
        if (!input.read(reinterpret_cast<char*>(destination), byte_count)) {
          return ReadError(path, row);
        }
      } else {
        for (std::size_t column = 0; column < dimension; ++column) {
          std::uint32_t bits = 0;
          if (!ReadU32(input, &bits)) return ReadError(path, row);
          destination[column] = std::bit_cast<float>(bits);
        }
      }
    } else {
      if (!input.read(reinterpret_cast<char*>(bytes.data()),
                      static_cast<std::streamsize>(bytes.size()))) {
        return ReadError(path, row);
      }
      std::transform(bytes.begin(), bytes.end(), destination,
                     [](std::uint8_t value) { return static_cast<float>(value); });
    }
  }

  *output = std::move(result);
  return Status::Ok();
}

Status LoadIvecsGroundTruth(const std::string& path,
                            const DatasetLoadOptions& options,
                            NeighborGroundTruth* output) {
  if (output == nullptr) {
    return Status::Invalid("ground-truth output is required");
  }
  if (path.empty()) return Status::Invalid("ground-truth path is required");

  std::ifstream input;
  std::size_t neighbors = 0;
  std::size_t file_rows = 0;
  auto status = ResolveFileLayout(path, sizeof(std::int32_t), &neighbors,
                                  &file_rows, &input);
  if (!status.ok()) return status;
  const std::size_t rows =
      options.max_rows == 0 ? file_rows : std::min(file_rows, options.max_rows);

  NeighborGroundTruth result;
  result.rows = rows;
  result.neighbors_per_query = neighbors;
  if (neighbors != 0 &&
      rows > std::numeric_limits<std::size_t>::max() / neighbors) {
    return Status::Invalid("ground-truth element count overflows size_t: " + path);
  }
  try {
    result.ids.resize(rows * neighbors);
  } catch (const std::bad_alloc&) {
    return {StatusCode::kResourceExhausted,
            "not enough memory to load ground truth: " + path};
  } catch (const std::length_error&) {
    return {StatusCode::kResourceExhausted,
            "ground truth is too large to load: " + path};
  }

  for (std::size_t row = 0; row < rows; ++row) {
    status = ValidateRowDimension(input, path, row, neighbors);
    if (!status.ok()) return status;
    for (std::size_t column = 0; column < neighbors; ++column) {
      std::uint32_t encoded_id = 0;
      if (!ReadU32(input, &encoded_id)) return ReadError(path, row);
      result.ids[row * neighbors + column] =
          static_cast<std::int64_t>(static_cast<std::int32_t>(encoded_id));
    }
  }

  *output = std::move(result);
  return Status::Ok();
}

}  // namespace ann
