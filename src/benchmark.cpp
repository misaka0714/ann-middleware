#include "ann/benchmark.h"

#include <limits>
#include <unordered_set>

namespace ann {

Status ComputeRecallAtK(const SearchResult& result,
                        const NeighborGroundTruth& ground_truth,
                        std::size_t k,
                        RecallMetrics* output) {
  if (output == nullptr) return Status::Invalid("recall output is required");
  if (k == 0) return Status::Invalid("recall k must be positive");
  if (result.query_count != ground_truth.rows) {
    return Status::Invalid("search and ground-truth query counts differ");
  }
  if (result.k < k || ground_truth.neighbors_per_query < k) {
    return Status::Invalid("search or ground truth contains fewer than k neighbors");
  }
  if (result.k != 0 &&
      result.query_count > std::numeric_limits<std::size_t>::max() / result.k) {
    return Status::Invalid("search result shape overflows size_t");
  }
  if (ground_truth.neighbors_per_query != 0 &&
      ground_truth.rows > std::numeric_limits<std::size_t>::max() /
                              ground_truth.neighbors_per_query) {
    return Status::Invalid("ground-truth shape overflows size_t");
  }
  if (result.ids.size() < result.query_count * result.k ||
      result.counts.size() < result.query_count) {
    return Status::Invalid("search result buffers are inconsistent");
  }
  if (ground_truth.ids.size() <
      ground_truth.rows * ground_truth.neighbors_per_query) {
    return Status::Invalid("ground-truth buffer is inconsistent");
  }
  if (static_cast<std::uint64_t>(result.query_count) >
      std::numeric_limits<std::uint64_t>::max() /
          static_cast<std::uint64_t>(k)) {
    return Status::Invalid("recall denominator overflows uint64");
  }

  RecallMetrics metrics;
  metrics.expected = static_cast<std::uint64_t>(result.query_count) * k;
  for (std::size_t query = 0; query < result.query_count; ++query) {
    const auto returned =
        std::min<std::size_t>(result.counts[query], result.k);
    std::unordered_set<std::int64_t> actual;
    actual.reserve(returned);
    const auto offset = query * result.k;
    for (std::size_t rank = 0; rank < returned; ++rank) {
      if (result.ids[offset + rank] >= 0) actual.insert(result.ids[offset + rank]);
    }

    std::unordered_set<std::int64_t> expected;
    expected.reserve(k);
    const auto truth = ground_truth.row(query);
    for (std::size_t rank = 0; rank < k; ++rank) {
      if (truth[rank] >= 0) expected.insert(truth[rank]);
    }
    for (const auto id : expected) {
      if (actual.contains(id)) ++metrics.matches;
    }
  }
  metrics.recall = metrics.expected == 0
                       ? 0.0
                       : static_cast<double>(metrics.matches) /
                             static_cast<double>(metrics.expected);
  *output = metrics;
  return Status::Ok();
}

}  // namespace ann
