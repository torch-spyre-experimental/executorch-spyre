// Copyright 2026 The Torch-Spyre / ExecuTorch-Spyre Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Command-line flags for the Spyre runners' ExecuTorch devtools (ETDump)
// support. Dependency-free on purpose (no ExecuTorch, torch or Spyre headers)
// so the host gtest can cover it; devtools_util.h maps the result onto
// ExecuTorch.
//
//   --etdump_path PATH          write an ETDump to PATH after the run
//   --debug_buffer_size BYTES   debug buffer size (default 16 MiB)
//   --debug_level LEVEL         none | outputs | intermediates (default none)
//
// Both "--flag value" and "--flag=value" are accepted. parse_devtools_flags()
// removes the flags it consumed and leaves every other argument in place and in
// order, so a runner's own arguments (e.g. the positional artifacts dir) keep
// working unchanged.

#pragma once

#include <cstddef>
#include <cstdlib>
#include <string>
#include <vector>

namespace spyre_runner {

enum class DebugLevel { kNone, kOutputs, kIntermediates };

struct DevtoolsOptions {
  std::string etdump_path;  // empty: devtools off
  std::size_t debug_buffer_size = 16u << 20;
  DebugLevel debug_level = DebugLevel::kNone;
  bool saw_flag = false;  // any devtools flag was present
  bool enabled() const { return !etdump_path.empty(); }
};

inline bool parse_debug_level(const std::string& s, DebugLevel* out) {
  if (s == "none") {
    *out = DebugLevel::kNone;
  } else if (s == "outputs") {
    *out = DebugLevel::kOutputs;
  } else if (s == "intermediates") {
    *out = DebugLevel::kIntermediates;
  } else {
    return false;
  }
  return true;
}

// Parse and strip the devtools flags from `args` (the arguments after argv[0]).
// Returns true on success; on failure returns false and sets *err, leaving
// *opt and *args unspecified. When `kept` is non-null it receives the index in
// the original `args` of every argument left in *args.
inline bool parse_devtools_flags(std::vector<std::string>* args,
                                 DevtoolsOptions* opt, std::string* err,
                                 std::vector<std::size_t>* kept = nullptr) {
  std::vector<std::string> rest;
  std::vector<std::size_t> rest_idx;
  for (std::size_t i = 0; i < args->size(); ++i) {
    const std::string& a = (*args)[i];
    std::string key = a, val;
    bool has_inline = false;
    const std::size_t eq = a.find('=');
    if (a.rfind("--", 0) == 0 && eq != std::string::npos) {
      key = a.substr(0, eq);
      val = a.substr(eq + 1);
      has_inline = true;
    }
    if (key != "--etdump_path" && key != "--debug_buffer_size" &&
        key != "--debug_level") {
      rest.push_back(a);
      rest_idx.push_back(i);
      continue;
    }
    opt->saw_flag = true;
    if (!has_inline) {
      if (i + 1 >= args->size()) {
        *err = "missing value for " + key;
        return false;
      }
      val = (*args)[++i];
    }
    if (key == "--etdump_path") {
      if (val.empty()) {
        *err = "empty --etdump_path";
        return false;
      }
      opt->etdump_path = val;
    } else if (key == "--debug_buffer_size") {
      // strtoull accepts a leading '-' (wrapping); reject anything that is not
      // plain digits.
      if (val.empty() ||
          val.find_first_not_of("0123456789") != std::string::npos) {
        *err = "bad --debug_buffer_size '" + val + "'";
        return false;
      }
      const unsigned long long n = std::strtoull(val.c_str(), nullptr, 10);
      if (n == 0) {
        *err = "bad --debug_buffer_size '" + val + "' (must be > 0)";
        return false;
      }
      opt->debug_buffer_size = static_cast<std::size_t>(n);
    } else if (!parse_debug_level(val, &opt->debug_level)) {
      *err = "bad --debug_level '" + val +
             "' (expected none|outputs|intermediates)";
      return false;
    }
  }
  if (!opt->enabled() && opt->debug_level != DebugLevel::kNone) {
    *err = "--debug_level needs --etdump_path";
    return false;
  }
  *args = std::move(rest);
  if (kept != nullptr) {
    *kept = std::move(rest_idx);
  }
  return true;
}

}  // namespace spyre_runner
