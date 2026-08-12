#pragma once

#include <memory>
#include <string>
#include <vector>

#include "ann/index.h"

namespace ann {

class PluginRegistry {
 public:
  PluginRegistry();
  ~PluginRegistry();
  PluginRegistry(const PluginRegistry&) = delete;
  PluginRegistry& operator=(const PluginRegistry&) = delete;
  PluginRegistry(PluginRegistry&&) noexcept;
  PluginRegistry& operator=(PluginRegistry&&) noexcept;

  Status load_plugin(const std::string& path);
  Status create(const IndexSpec& spec, std::unique_ptr<VectorIndex>* output) const;
  Status capabilities(const std::string& implementation,
                      const std::string& algorithm, Capabilities* output) const;
  [[nodiscard]] std::vector<std::string> implementations() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ann
