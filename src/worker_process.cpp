#include "ann/worker_process.h"

#include <cerrno>
#include <cstring>

#include <fcntl.h>
#include <pthread.h>
#include <spawn.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern char** environ;

namespace ann::worker {
namespace {

Status IoError(const std::string& operation) {
  return {StatusCode::kIoError,
          operation + ": " + std::string(std::strerror(errno))};
}

ssize_t WriteWithoutSigpipe(int descriptor, const void* data,
                            std::size_t bytes) {
  sigset_t blocked;
  sigset_t previous;
  sigset_t pending;
  ::sigemptyset(&blocked);
  ::sigaddset(&blocked, SIGPIPE);
  const auto mask_error = ::pthread_sigmask(SIG_BLOCK, &blocked, &previous);
  if (mask_error != 0) {
    errno = mask_error;
    return -1;
  }
  bool already_pending = false;
  if (::sigpending(&pending) == 0) {
    already_pending = ::sigismember(&pending, SIGPIPE) == 1;
  }
  const auto count = ::write(descriptor, data, bytes);
  const auto write_error = errno;
  if (count < 0 && write_error == EPIPE && !already_pending) {
    const timespec no_wait{0, 0};
    while (::sigtimedwait(&blocked, nullptr, &no_wait) < 0 && errno == EINTR) {
    }
  }
  const auto restore_error =
      ::pthread_sigmask(SIG_SETMASK, &previous, nullptr);
  if (count >= 0 && restore_error != 0) {
    errno = restore_error;
    return -1;
  }
  errno = write_error;
  return count;
}

void Close(int* descriptor) noexcept {
  if (*descriptor >= 0) {
    while (::close(*descriptor) < 0 && errno == EINTR) {
    }
    *descriptor = -1;
  }
}

Status MoveAboveStandardDescriptors(int* descriptor) {
  if (*descriptor > STDERR_FILENO) return Status::Ok();
  const auto duplicate =
      ::fcntl(*descriptor, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
  if (duplicate < 0) return IoError("reserve worker socket descriptor");
  Close(descriptor);
  *descriptor = duplicate;
  return Status::Ok();
}

}  // namespace

Process::~Process() { stop(); }

Status Process::start(const std::string& executable,
                      const std::vector<std::string>& arguments) {
  if (running()) {
    return {StatusCode::kFailedPrecondition, "worker process is already running"};
  }
  if (executable.empty()) return Status::Invalid("worker executable is required");

  int sockets[2]{-1, -1};
  if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sockets) < 0) {
    return IoError("create worker socket pair");
  }
  auto status = MoveAboveStandardDescriptors(&sockets[0]);
  if (status.ok()) status = MoveAboveStandardDescriptors(&sockets[1]);
  if (!status.ok()) {
    Close(&sockets[0]);
    Close(&sockets[1]);
    return status;
  }

  std::vector<char*> argv;
  argv.reserve(arguments.size() + 2);
  argv.push_back(const_cast<char*>(executable.c_str()));
  for (const auto& argument : arguments) {
    argv.push_back(const_cast<char*>(argument.c_str()));
  }
  argv.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  int error = ::posix_spawn_file_actions_init(&actions);
  const bool actions_initialized = error == 0;
  if (error == 0) {
    error = ::posix_spawn_file_actions_adddup2(&actions, sockets[1],
                                                STDIN_FILENO);
  }
  if (error == 0) {
    error = ::posix_spawn_file_actions_adddup2(&actions, sockets[1],
                                                STDOUT_FILENO);
  }
  if (error == 0) {
    error = ::posix_spawn_file_actions_addclose(&actions, sockets[0]);
  }
  if (error == 0 && sockets[1] != STDIN_FILENO &&
      sockets[1] != STDOUT_FILENO) {
    error = ::posix_spawn_file_actions_addclose(&actions, sockets[1]);
  }
  pid_t child = -1;
  if (error == 0) {
    error = ::posix_spawnp(&child, executable.c_str(), &actions, nullptr,
                           argv.data(), environ);
  }
  if (actions_initialized) ::posix_spawn_file_actions_destroy(&actions);
  Close(&sockets[1]);
  if (error != 0) {
    Close(&sockets[0]);
    return {StatusCode::kIoError,
            "start worker process: " + std::string(std::strerror(error))};
  }

  output_fd_ =
      ::fcntl(sockets[0], F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
  if (output_fd_ < 0) {
    const auto status = IoError("duplicate worker socket");
    Close(&sockets[0]);
    ::kill(child, SIGTERM);
    while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {
    }
    return status;
  }
  input_fd_ = sockets[0];
  pid_ = static_cast<std::int64_t>(child);
  return Status::Ok();
}

Status Process::write_all(std::span<const std::byte> data) {
  if (!running()) {
    return {StatusCode::kFailedPrecondition, "worker process is not running"};
  }
  std::size_t offset = 0;
  while (offset < data.size()) {
    const auto count = WriteWithoutSigpipe(input_fd_, data.data() + offset,
                                           data.size() - offset);
    if (count < 0) {
      if (errno == EINTR) continue;
      if (errno == EPIPE) {
        return Status::Backend("worker process is not accepting requests");
      }
      return IoError("write worker request");
    }
    if (count == 0) {
      return {StatusCode::kIoError, "worker input pipe closed"};
    }
    offset += static_cast<std::size_t>(count);
  }
  return Status::Ok();
}

Status Process::read_all(std::span<std::byte> data) {
  if (!running()) {
    return {StatusCode::kFailedPrecondition, "worker process is not running"};
  }
  std::size_t offset = 0;
  while (offset < data.size()) {
    const auto count =
        ::read(output_fd_, data.data() + offset, data.size() - offset);
    if (count < 0) {
      if (errno == EINTR) continue;
      return IoError("read worker response");
    }
    if (count == 0) {
      return {StatusCode::kBackendError,
              "worker process exited before completing its response"};
    }
    offset += static_cast<std::size_t>(count);
  }
  return Status::Ok();
}

void Process::stop() noexcept {
  Close(&input_fd_);
  Close(&output_fd_);
  if (pid_ <= 0) return;
  const auto child = static_cast<pid_t>(pid_);
  int status = 0;
  pid_t waited = -1;
  const timespec pause{0, 10'000'000};
  for (int attempt = 0; attempt < 50; ++attempt) {
    do {
      waited = ::waitpid(child, &status, WNOHANG);
    } while (waited < 0 && errno == EINTR);
    if (waited != 0) break;
    ::nanosleep(&pause, nullptr);
  }
  if (waited == 0) {
    ::kill(child, SIGTERM);
    for (int attempt = 0; attempt < 50; ++attempt) {
      do {
        waited = ::waitpid(child, &status, WNOHANG);
      } while (waited < 0 && errno == EINTR);
      if (waited != 0) break;
      ::nanosleep(&pause, nullptr);
    }
  }
  if (waited == 0) {
    ::kill(child, SIGKILL);
    do {
      waited = ::waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
  }
  pid_ = -1;
}

}  // namespace ann::worker
