#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "ann/status.h"

namespace ann::worker {

class Process final {
 public:
  Process() = default;
  ~Process();

  Process(const Process&) = delete;
  Process& operator=(const Process&) = delete;

  Status start(const std::string& executable,
               const std::vector<std::string>& arguments);
  Status write_all(std::span<const std::byte> data);
  Status read_all(std::span<std::byte> data);
  void stop() noexcept;

  [[nodiscard]] bool running() const noexcept { return pid_ > 0; }

 private:
  int input_fd_{-1};
  int output_fd_{-1};
  std::int64_t pid_{-1};
};

}  // namespace ann::worker
