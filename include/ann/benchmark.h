#pragma once

#include <cstddef>
#include <cstdint>

#include "ann/dataset.h"
#include "ann/status.h"
#include "ann/types.h"

namespace ann {

struct RecallMetrics {
  std::uint64_t matches{0};
  std::uint64_t expected{0};
  double recall{0.0};
};

// Computes set intersection recall over the first k neighbors of each query.
// Search and ground-truth IDs must use the same ID space.
Status ComputeRecallAtK(const SearchResult& result,
                        const NeighborGroundTruth& ground_truth,
                        std::size_t k,
                        RecallMetrics* output);

}  // namespace ann
