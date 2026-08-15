#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "ann/benchmark.h"
#include "ann/dataset.h"
#include "ann/index_manager.h"

namespace {

using Clock = std::chrono::steady_clock;

struct Arguments {
  std::string plugin;
  std::string implementation;
  std::string algorithm;
  std::string base;
  std::string query;
  std::string ground_truth;
  std::string output;
  ann::VectorFileFormat base_format{ann::VectorFileFormat::kAuto};
  ann::VectorFileFormat query_format{ann::VectorFileFormat::kAuto};
  ann::Metric metric{ann::Metric::kL2Squared};
  ann::DeviceType device{ann::DeviceType::kCpu};
  std::int32_t device_id{0};
  std::size_t k{10};
  std::size_t base_limit{0};
  std::size_t query_limit{0};
  std::size_t warmup{0};
  ann::Params build_params;
  ann::Params query_params;
  bool help{false};
};

void PrintUsage(std::ostream& output) {
  output
      << "Usage:\n"
      << "  ann_benchmark --plugin FILE --implementation NAME --algorithm NAME \\\n"
      << "    --base FILE --query FILE --ground-truth FILE [options]\n\n"
      << "Required files use fvecs/bvecs for vectors and ivecs for ground truth.\n\n"
      << "Options:\n"
      << "  --base-format auto|fvecs|bvecs   Default: auto\n"
      << "  --query-format auto|fvecs|bvecs  Default: auto\n"
      << "  --metric l2|cosine|ip             Default: l2\n"
      << "  --device cpu|cuda                 Default: cpu\n"
      << "  --device-id N                     Default: 0\n"
      << "  --k N                             Default: 10\n"
      << "  --base-limit N                    Load first N base rows\n"
      << "  --query-limit N                   Evaluate first N queries\n"
      << "  --warmup N                        Untimed query count\n"
      << "  --build-param KEY=VALUE           Repeatable backend build setting\n"
      << "  --query-param KEY=VALUE           Repeatable backend query setting\n"
      << "  --output FILE                     Also write the JSON report\n";
}

ann::Status ParseSize(const std::string& text, std::string_view name,
                      std::size_t* output) {
  std::size_t value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) {
    return ann::Status::Invalid("invalid value for " + std::string(name) +
                                ": " + text);
  }
  *output = value;
  return ann::Status::Ok();
}

ann::Status ParseDeviceId(const std::string& text, std::int32_t* output) {
  std::int32_t value = 0;
  const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
  if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
      value < 0) {
    return ann::Status::Invalid("invalid value for --device-id: " + text);
  }
  *output = value;
  return ann::Status::Ok();
}

ann::Status ParseParam(const std::string& text, std::string_view option,
                       ann::Params* output) {
  const auto separator = text.find('=');
  if (separator == std::string::npos || separator == 0) {
    return ann::Status::Invalid(std::string(option) +
                                " requires KEY=VALUE");
  }
  (*output)[text.substr(0, separator)] = text.substr(separator + 1);
  return ann::Status::Ok();
}

ann::Status ParseArguments(int argc, char** argv, Arguments* output) {
  Arguments arguments;
  for (int i = 1; i < argc; ++i) {
    const std::string option = argv[i];
    if (option == "--help" || option == "-h") {
      arguments.help = true;
      *output = std::move(arguments);
      return ann::Status::Ok();
    }
    if (i + 1 >= argc) {
      return ann::Status::Invalid("missing value for option: " + option);
    }
    const std::string value = argv[++i];
    if (option == "--plugin") {
      arguments.plugin = value;
    } else if (option == "--implementation") {
      arguments.implementation = value;
    } else if (option == "--algorithm") {
      arguments.algorithm = value;
    } else if (option == "--base") {
      arguments.base = value;
    } else if (option == "--query") {
      arguments.query = value;
    } else if (option == "--ground-truth") {
      arguments.ground_truth = value;
    } else if (option == "--output") {
      arguments.output = value;
    } else if (option == "--base-format") {
      auto status = ann::ParseVectorFileFormat(value, &arguments.base_format);
      if (!status.ok()) return status;
    } else if (option == "--query-format") {
      auto status = ann::ParseVectorFileFormat(value, &arguments.query_format);
      if (!status.ok()) return status;
    } else if (option == "--metric") {
      if (value == "l2") {
        arguments.metric = ann::Metric::kL2Squared;
      } else if (value == "cosine") {
        arguments.metric = ann::Metric::kCosineDistance;
      } else if (value == "ip") {
        arguments.metric = ann::Metric::kNegativeInnerProduct;
      } else {
        return ann::Status::Invalid("unsupported metric: " + value);
      }
    } else if (option == "--device") {
      if (value == "cpu") {
        arguments.device = ann::DeviceType::kCpu;
      } else if (value == "cuda") {
        arguments.device = ann::DeviceType::kCuda;
      } else {
        return ann::Status::Invalid("unsupported device: " + value);
      }
    } else if (option == "--device-id") {
      auto status = ParseDeviceId(value, &arguments.device_id);
      if (!status.ok()) return status;
    } else if (option == "--k") {
      auto status = ParseSize(value, option, &arguments.k);
      if (!status.ok()) return status;
    } else if (option == "--base-limit") {
      auto status = ParseSize(value, option, &arguments.base_limit);
      if (!status.ok()) return status;
    } else if (option == "--query-limit") {
      auto status = ParseSize(value, option, &arguments.query_limit);
      if (!status.ok()) return status;
    } else if (option == "--warmup") {
      auto status = ParseSize(value, option, &arguments.warmup);
      if (!status.ok()) return status;
    } else if (option == "--build-param") {
      auto status = ParseParam(value, option, &arguments.build_params);
      if (!status.ok()) return status;
    } else if (option == "--query-param") {
      auto status = ParseParam(value, option, &arguments.query_params);
      if (!status.ok()) return status;
    } else {
      return ann::Status::Invalid("unknown option: " + option);
    }
  }

  if (arguments.plugin.empty() || arguments.implementation.empty() ||
      arguments.algorithm.empty() || arguments.base.empty() ||
      arguments.query.empty() || arguments.ground_truth.empty()) {
    return ann::Status::Invalid(
        "--plugin, --implementation, --algorithm, --base, --query and "
        "--ground-truth are required");
  }
  if (arguments.k == 0) return ann::Status::Invalid("--k must be positive");
  *output = std::move(arguments);
  return ann::Status::Ok();
}

std::string MetricName(ann::Metric metric) {
  switch (metric) {
    case ann::Metric::kL2Squared:
      return "l2";
    case ann::Metric::kCosineDistance:
      return "cosine";
    case ann::Metric::kNegativeInnerProduct:
      return "ip";
  }
  return "unknown";
}

std::string EscapeJson(std::string_view value) {
  std::string result;
  result.reserve(value.size());
  for (const unsigned char character : value) {
    switch (character) {
      case '"':
        result += "\\\"";
        break;
      case '\\':
        result += "\\\\";
        break;
      case '\b':
        result += "\\b";
        break;
      case '\f':
        result += "\\f";
        break;
      case '\n':
        result += "\\n";
        break;
      case '\r':
        result += "\\r";
        break;
      case '\t':
        result += "\\t";
        break;
      default:
        if (character < 0x20) {
          std::ostringstream escaped;
          escaped << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                  << static_cast<unsigned>(character);
          result += escaped.str();
        } else {
          result += static_cast<char>(character);
        }
    }
  }
  return result;
}

double Percentile(std::vector<double> values, double percentile) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double position = percentile * static_cast<double>(values.size() - 1);
  const auto lower = static_cast<std::size_t>(std::floor(position));
  const auto upper = static_cast<std::size_t>(std::ceil(position));
  const double fraction = position - static_cast<double>(lower);
  return values[lower] + (values[upper] - values[lower]) * fraction;
}

void AppendParams(std::ostringstream& report, const ann::Params& params,
                  std::string_view indentation) {
  report << '{';
  if (!params.empty()) report << '\n';
  std::size_t position = 0;
  for (const auto& [key, value] : params) {
    report << indentation << "  \"" << EscapeJson(key) << "\": \""
           << EscapeJson(value) << '"';
    if (++position != params.size()) report << ',';
    report << '\n';
  }
  if (!params.empty()) report << indentation;
  report << '}';
}

std::string BuildReport(const Arguments& arguments,
                        const ann::DenseDataset& base,
                        const ann::DenseDataset& queries,
                        const ann::RecallMetrics& recall,
                        const ann::IndexStats& stats,
                        double build_seconds,
                        double search_seconds,
                        const std::vector<double>& latencies_ms) {
  const double qps = search_seconds == 0.0
                         ? 0.0
                         : static_cast<double>(queries.rows) / search_seconds;
  std::ostringstream report;
  report << std::setprecision(10)
         << "{\n"
         << "  \"plugin\": \"" << EscapeJson(arguments.plugin) << "\",\n"
         << "  \"implementation\": \"" << EscapeJson(arguments.implementation)
         << "\",\n"
         << "  \"algorithm\": \"" << EscapeJson(arguments.algorithm) << "\",\n"
         << "  \"metric\": \"" << MetricName(arguments.metric) << "\",\n"
         << "  \"device\": \""
         << (arguments.device == ann::DeviceType::kCuda ? "cuda" : "cpu")
         << "\",\n"
         << "  \"device_id\": " << arguments.device_id << ",\n"
         << "  \"base_path\": \"" << EscapeJson(arguments.base) << "\",\n"
         << "  \"query_path\": \"" << EscapeJson(arguments.query) << "\",\n"
         << "  \"ground_truth_path\": \""
         << EscapeJson(arguments.ground_truth) << "\",\n"
         << "  \"base_rows\": " << base.rows << ",\n"
         << "  \"query_rows\": " << queries.rows << ",\n"
         << "  \"dimension\": " << base.dimension << ",\n"
         << "  \"k\": " << arguments.k << ",\n"
         << "  \"recall_at_k\": " << recall.recall << ",\n"
         << "  \"recall_matches\": " << recall.matches << ",\n"
         << "  \"recall_expected\": " << recall.expected << ",\n"
         << "  \"build_seconds\": " << build_seconds << ",\n"
         << "  \"search_seconds\": " << search_seconds << ",\n"
         << "  \"qps\": " << qps << ",\n"
         << "  \"latency_ms_p50\": " << Percentile(latencies_ms, 0.50) << ",\n"
         << "  \"latency_ms_p95\": " << Percentile(latencies_ms, 0.95) << ",\n"
         << "  \"latency_ms_p99\": " << Percentile(latencies_ms, 0.99) << ",\n"
         << "  \"vector_count\": " << stats.vector_count << ",\n"
         << "  \"deleted_count\": " << stats.deleted_count << ",\n"
         << "  \"resident_bytes\": " << stats.resident_bytes << ",\n"
         << "  \"warmup_queries\": "
         << std::min(arguments.warmup, queries.rows) << ",\n"
         << "  \"build_params\": ";
  AppendParams(report, arguments.build_params, "  ");
  report << ",\n  \"query_params\": ";
  AppendParams(report, arguments.query_params, "  ");
  report << "\n}\n";
  return report.str();
}

int Fail(const ann::Status& status) {
  std::cerr << "error: " << status.message() << '\n';
  return 1;
}

}  // namespace

int main(int argc, char** argv) {
  Arguments arguments;
  auto status = ParseArguments(argc, argv, &arguments);
  if (!status.ok()) {
    PrintUsage(std::cerr);
    return Fail(status);
  }
  if (arguments.help) {
    PrintUsage(std::cout);
    return 0;
  }

  std::cerr << "loading base vectors...\n";
  ann::DenseDataset base;
  status = ann::LoadVectorDataset(
      arguments.base, arguments.base_format, {arguments.base_limit}, &base);
  if (!status.ok()) return Fail(status);

  std::cerr << "loading query vectors...\n";
  ann::DenseDataset queries;
  status = ann::LoadVectorDataset(arguments.query, arguments.query_format,
                                  {arguments.query_limit}, &queries);
  if (!status.ok()) return Fail(status);
  if (base.dimension != queries.dimension) {
    return Fail(ann::Status::Invalid("base and query dimensions differ"));
  }
  if (base.dimension > std::numeric_limits<std::uint32_t>::max()) {
    return Fail(ann::Status::Invalid("vector dimension exceeds index API limit"));
  }
  if (base.rows >
      static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
    return Fail(ann::Status::Invalid("base row count exceeds ID range"));
  }

  std::cerr << "loading ground truth...\n";
  ann::NeighborGroundTruth ground_truth;
  status = ann::LoadIvecsGroundTruth(arguments.ground_truth, {queries.rows},
                                     &ground_truth);
  if (!status.ok()) return Fail(status);
  if (ground_truth.rows != queries.rows) {
    return Fail(ann::Status::Invalid(
        "ground truth has fewer rows than the loaded query dataset"));
  }
  if (ground_truth.neighbors_per_query < arguments.k) {
    return Fail(ann::Status::Invalid(
        "ground truth contains fewer neighbors than --k"));
  }

  auto registry = std::make_shared<ann::PluginRegistry>();
  status = registry->load_plugin(arguments.plugin);
  if (!status.ok()) return Fail(status);

  ann::IndexSpec spec;
  spec.algorithm = arguments.algorithm;
  spec.implementation = arguments.implementation;
  spec.dimension = static_cast<std::uint32_t>(base.dimension);
  spec.metric = arguments.metric;
  spec.device = arguments.device;
  spec.device_id = arguments.device_id;
  spec.build_params = arguments.build_params;

  ann::IndexManager manager(registry);
  status = manager.create("benchmark", spec);
  if (!status.ok()) return Fail(status);

  std::vector<std::int64_t> ids(base.rows);
  std::iota(ids.begin(), ids.end(), std::int64_t{0});
  std::cerr << "building " << arguments.algorithm << " index over " << base.rows
            << " vectors...\n";
  const auto build_start = Clock::now();
  status = manager.build("benchmark", base.view(), ids);
  const double build_seconds =
      std::chrono::duration<double>(Clock::now() - build_start).count();
  if (!status.ok()) return Fail(status);

  ann::SearchOptions search_options{arguments.query_params};
  for (std::size_t i = 0; i < std::min(arguments.warmup, queries.rows); ++i) {
    ann::SearchResult ignored;
    status = manager.search(
        "benchmark", {queries.view().row(i), 1, queries.dimension, 0},
        arguments.k, search_options, &ignored);
    if (!status.ok()) return Fail(status);
  }

  if (queries.rows > std::numeric_limits<std::size_t>::max() / arguments.k) {
    return Fail(ann::Status::Invalid("search result size overflows size_t"));
  }
  ann::SearchResult result;
  result.query_count = queries.rows;
  result.k = arguments.k;
  result.ids.assign(queries.rows * arguments.k, -1);
  result.distances.assign(queries.rows * arguments.k,
                          std::numeric_limits<float>::infinity());
  result.counts.assign(queries.rows, 0);
  std::vector<double> latencies_ms;
  latencies_ms.reserve(queries.rows);

  std::cerr << "searching " << queries.rows << " queries...\n";
  const auto search_start = Clock::now();
  for (std::size_t query = 0; query < queries.rows; ++query) {
    ann::SearchResult one;
    const auto query_start = Clock::now();
    status = manager.search(
        "benchmark", {queries.view().row(query), 1, queries.dimension, 0},
        arguments.k, search_options, &one);
    const auto query_end = Clock::now();
    if (!status.ok()) return Fail(status);
    latencies_ms.push_back(
        std::chrono::duration<double, std::milli>(query_end - query_start).count());
    result.counts[query] = one.counts.at(0);
    std::copy_n(one.ids.begin(), arguments.k,
                result.ids.begin() + query * arguments.k);
    std::copy_n(one.distances.begin(), arguments.k,
                result.distances.begin() + query * arguments.k);
  }
  const double search_seconds =
      std::chrono::duration<double>(Clock::now() - search_start).count();

  ann::RecallMetrics recall;
  status = ann::ComputeRecallAtK(result, ground_truth, arguments.k, &recall);
  if (!status.ok()) return Fail(status);

  std::shared_ptr<ann::VectorIndex> index;
  status = manager.get("benchmark", &index);
  if (!status.ok()) return Fail(status);
  const auto report = BuildReport(arguments, base, queries, recall, index->stats(),
                                  build_seconds, search_seconds, latencies_ms);
  std::cout << report;
  if (!arguments.output.empty()) {
    std::ofstream output(arguments.output, std::ios::binary | std::ios::trunc);
    if (!output || !(output << report)) {
      return Fail({ann::StatusCode::kIoError,
                   "failed to write report: " + arguments.output});
    }
  }
  return 0;
}
