#pragma once

#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>

#include "ann/status.h"
#include "ann/types.h"

namespace ann {

inline std::string GetParam(const Params& params, std::string_view key,
                            std::string default_value) {
  const auto it = params.find(std::string(key));
  return it == params.end() ? std::move(default_value) : it->second;
}

template <typename T>
Status GetIntegerParam(const Params& params, std::string_view key, T default_value,
                       T minimum, T* output) {
  const auto it = params.find(std::string(key));
  if (it == params.end()) {
    *output = default_value;
    return Status::Ok();
  }
  T value{};
  const auto* begin = it->second.data();
  const auto* end = begin + it->second.size();
  const auto parsed = std::from_chars(begin, end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value < minimum) {
    return Status::Invalid("invalid integer parameter: " + std::string(key));
  }
  *output = value;
  return Status::Ok();
}

inline Status GetBoolParam(const Params& params, std::string_view key,
                           bool default_value, bool* output) {
  const auto it = params.find(std::string(key));
  if (it == params.end()) {
    *output = default_value;
    return Status::Ok();
  }
  if (it->second == "true" || it->second == "1") {
    *output = true;
    return Status::Ok();
  }
  if (it->second == "false" || it->second == "0") {
    *output = false;
    return Status::Ok();
  }
  return Status::Invalid("invalid boolean parameter: " + std::string(key));
}

}  // namespace ann
