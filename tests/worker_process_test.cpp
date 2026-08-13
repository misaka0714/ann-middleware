#include <array>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <string>

#include "ann/worker_process.h"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "Worker process contract failure: " << message << '\n';
    std::exit(1);
  }
}

void RequireOk(const ann::Status& status) {
  Require(status.ok(), status.message());
}

}  // namespace

int main() {
  {
    ann::worker::Process process;
    RequireOk(process.start("/bin/cat", {}));
    Require(process.start("/bin/cat", {}).code() ==
                ann::StatusCode::kFailedPrecondition,
            "a running process cannot be started twice");
    const std::array<std::byte, 5> request{
        std::byte{'h'}, std::byte{'e'}, std::byte{'l'}, std::byte{'l'},
        std::byte{'o'}};
    std::array<std::byte, request.size()> response{};
    RequireOk(process.write_all(request));
    RequireOk(process.read_all(response));
    Require(response == request, "full-duplex payload round trip");
    process.stop();
    process.stop();
  }

  {
    ann::worker::Process process;
    RequireOk(process.start("/bin/false", {}));
    std::array<std::byte, 1> response{};
    Require(process.read_all(response).code() ==
                ann::StatusCode::kBackendError,
            "early worker exit becomes a backend error");
    Require(process.write_all(response).code() ==
                ann::StatusCode::kBackendError,
            "writing to an exited worker does not raise SIGPIPE");
  }

  ann::worker::Process missing;
  Require(missing.start("/ann-middleware-missing-worker", {}).code() ==
              ann::StatusCode::kIoError,
          "a missing worker executable becomes an I/O error");

  std::cout << "Worker process contract checks passed\n";
  return 0;
}
