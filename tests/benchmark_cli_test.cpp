#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "benchmark CLI test failure: " << message << '\n';
    std::exit(1);
  }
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
    for (const float value : row) {
      WriteU32(output, std::bit_cast<std::uint32_t>(value));
    }
  }
}

void WriteIvecs(const std::filesystem::path& path,
                 const std::vector<std::vector<std::int32_t>>& rows) {
  std::ofstream output(path, std::ios::binary);
  for (const auto& row : rows) {
    WriteU32(output, static_cast<std::uint32_t>(row.size()));
    for (const auto value : row) {
      WriteU32(output, static_cast<std::uint32_t>(value));
    }
  }
}

std::string ShellQuote(const std::filesystem::path& path) {
  std::string result = "'";
  for (const char value : path.string()) {
    if (value == '\'') {
      result += "'\\''";
    } else {
      result += value;
    }
  }
  return result + "'";
}

}  // namespace

int main(int argc, char** argv) {
  Require(argc == 3, "benchmark and plugin paths are required");
  const auto suffix = std::to_string(
      std::chrono::steady_clock::now().time_since_epoch().count());
  const auto directory = std::filesystem::temp_directory_path() /
                         ("ann_benchmark_cli_test_" + suffix);
  std::filesystem::create_directories(directory);
  const auto base = directory / "base.fvecs";
  const auto query = directory / "query.fvecs";
  const auto truth = directory / "truth.ivecs";
  const auto report = directory / "report.json";
  WriteFvecs(base, {{0.0F, 0.0F}, {1.0F, 0.0F},
                    {0.0F, 2.0F}, {3.0F, 3.0F}});
  WriteFvecs(query, {{0.9F, 0.0F}, {0.0F, 1.9F}});
  WriteIvecs(truth, {{1, 0}, {2, 0}});

  std::ostringstream command;
  command << ShellQuote(argv[1]) << " --plugin " << ShellQuote(argv[2])
          << " --implementation exact --algorithm EXACT_FLAT --base "
          << ShellQuote(base) << " --query " << ShellQuote(query)
          << " --ground-truth " << ShellQuote(truth)
          << " --k 2 --warmup 1 --output " << ShellQuote(report);
  Require(std::system(command.str().c_str()) == 0, "benchmark command succeeds");

  std::ifstream input(report);
  const std::string json((std::istreambuf_iterator<char>(input)),
                         std::istreambuf_iterator<char>());
  Require(json.find("\"recall_at_k\": 1") != std::string::npos,
          "exact search reaches recall 1");
  Require(json.find("\"query_rows\": 2") != std::string::npos,
          "report includes query count");

  std::filesystem::remove_all(directory);
  std::cout << "benchmark CLI end-to-end check passed\n";
  return 0;
}
