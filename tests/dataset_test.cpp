#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "ann/benchmark.h"
#include "ann/dataset.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "dataset test failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

void WriteU32(std::ofstream& output, std::uint32_t value) {
  const std::array<unsigned char, 4> bytes{
      static_cast<unsigned char>(value & 0xffU),
      static_cast<unsigned char>((value >> 8U) & 0xffU),
      static_cast<unsigned char>((value >> 16U) & 0xffU),
      static_cast<unsigned char>((value >> 24U) & 0xffU),
  };
  output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

void WriteFvecs(const std::filesystem::path& path,
                 const std::vector<std::vector<float>>& rows) {
  std::ofstream output(path, std::ios::binary);
  for (const auto& row : rows) {
    WriteU32(output, static_cast<std::uint32_t>(row.size()));
    for (const float value : row) WriteU32(output, std::bit_cast<std::uint32_t>(value));
  }
}

void WriteIvecs(const std::filesystem::path& path,
                 const std::vector<std::vector<std::int32_t>>& rows) {
  std::ofstream output(path, std::ios::binary);
  for (const auto& row : rows) {
    WriteU32(output, static_cast<std::uint32_t>(row.size()));
    for (const auto value : row) WriteU32(output, static_cast<std::uint32_t>(value));
  }
}

}  // namespace

int main() {
  const auto suffix = std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory =
      std::filesystem::temp_directory_path() / ("ann_dataset_test_" + suffix);
  std::filesystem::create_directories(directory);

  const auto fvecs = directory / "vectors.fvecs";
  WriteFvecs(fvecs, {{1.0F, 2.5F}, {-3.0F, 4.0F}});
  ann::DenseDataset floats;
  RequireOk(ann::LoadVectorDataset(fvecs.string(), ann::VectorFileFormat::kAuto,
                                   {}, &floats));
  Require(floats.rows == 2 && floats.dimension == 2, "fvecs shape");
  Require(floats.values == std::vector<float>({1.0F, 2.5F, -3.0F, 4.0F}),
          "fvecs values");

  ann::DenseDataset limited;
  RequireOk(ann::LoadVectorDataset(fvecs.string(), ann::VectorFileFormat::kFvecs,
                                   {1}, &limited));
  Require(limited.rows == 1 && limited.values.size() == 2, "row limit");

  const auto bvecs = directory / "vectors.bvecs";
  {
    std::ofstream output(bvecs, std::ios::binary);
    WriteU32(output, 3);
    const std::array<unsigned char, 3> values{0, 17, 255};
    output.write(reinterpret_cast<const char*>(values.data()), values.size());
  }
  ann::DenseDataset bytes;
  RequireOk(ann::LoadVectorDataset(bvecs.string(), ann::VectorFileFormat::kAuto,
                                   {}, &bytes));
  Require(bytes.rows == 1 && bytes.dimension == 3, "bvecs shape");
  Require(bytes.values == std::vector<float>({0.0F, 17.0F, 255.0F}),
          "bvecs conversion");

  const auto ivecs = directory / "truth.ivecs";
  WriteIvecs(ivecs, {{7, 5}, {9, 11}});
  ann::NeighborGroundTruth truth;
  RequireOk(ann::LoadIvecsGroundTruth(ivecs.string(), {}, &truth));
  Require(truth.rows == 2 && truth.neighbors_per_query == 2,
          "ivecs shape");
  Require(truth.ids == std::vector<std::int64_t>({7, 5, 9, 11}),
          "ivecs IDs");

  ann::SearchResult result;
  result.query_count = 2;
  result.k = 2;
  result.ids = {5, 100, 9, 11};
  result.distances = {0.0F, 1.0F, 0.0F, 1.0F};
  result.counts = {2, 2};
  ann::RecallMetrics recall;
  RequireOk(ann::ComputeRecallAtK(result, truth, 2, &recall));
  Require(recall.matches == 3 && recall.expected == 4,
          "recall counts");
  Require(std::fabs(recall.recall - 0.75) < 1e-12, "recall value");

  const auto inconsistent = directory / "inconsistent.fvecs";
  {
    std::ofstream output(inconsistent, std::ios::binary);
    WriteU32(output, 2);
    WriteU32(output, std::bit_cast<std::uint32_t>(1.0F));
    WriteU32(output, std::bit_cast<std::uint32_t>(2.0F));
    WriteU32(output, 3);
    WriteU32(output, std::bit_cast<std::uint32_t>(3.0F));
    WriteU32(output, std::bit_cast<std::uint32_t>(4.0F));
  }
  ann::DenseDataset rejected;
  Require(ann::LoadVectorDataset(inconsistent.string(),
                                 ann::VectorFileFormat::kFvecs, {}, &rejected)
              .code() == ann::StatusCode::kInvalidArgument,
          "inconsistent row dimensions are rejected");

  std::filesystem::remove_all(directory);
  std::cout << "all dataset checks passed\n";
  return 0;
}
