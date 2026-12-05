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
// Shared ExecuTorch devtools (ETDump) wiring for the Spyre runners.
//
// Every runner calls parse_devtools_args() first. It strips the devtools flags
// (see devtools_args.h: --etdump_path, --debug_buffer_size, --debug_level) from
// argv and leaves the runner's own arguments (e.g. the positional artifacts dir)
// in place, so existing command lines keep working.
//
// The ETDump is written to PATH and, when a debug level other than "none" is
// set, the debug buffer to PATH + ".debug.bin".
//
// Devtools are a build-time choice (CMake -DEXECUTORCH_SPYRE_DEVTOOLS=ON, which
// defines SPYRE_DEVTOOLS and links etdump). Without it these flags are rejected
// with a clear message, no tracer is created, and the runner behaves exactly as
// before.

#pragma once

#include <executorch/runtime/core/event_tracer.h>

#include "devtools_args.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#ifdef SPYRE_DEVTOOLS
#include <executorch/devtools/etdump/etdump_flatcc.h>
#endif

namespace spyre_runner {

inline executorch::runtime::EventTracerDebugLogLevel to_et_level(
    DebugLevel l) {
  using L = executorch::runtime::EventTracerDebugLogLevel;
  switch (l) {
    case DebugLevel::kOutputs:
      return L::kProgramOutputs;
    case DebugLevel::kIntermediates:
      return L::kIntermediateOutputs;
    default:
      return L::kNoLogging;
  }
}

// Consume the devtools flags from argv and compact the rest in place; updates
// *argc. Exits with status 2 on a malformed flag, or when a devtools flag is
// used in a build without devtools.
inline DevtoolsOptions parse_devtools_args(int* argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + *argc);
  DevtoolsOptions opt;
  std::string err;
  std::vector<std::size_t> kept;
  if (!parse_devtools_flags(&args, &opt, &err, &kept)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    std::exit(2);
  }
#ifndef SPYRE_DEVTOOLS
  if (opt.saw_flag) {
    std::fprintf(stderr,
                 "devtools flags need a runner built with "
                 "-DEXECUTORCH_SPYRE_DEVTOOLS=ON (see docs/devtools.md)\n");
    std::exit(2);
  }
#endif
  // Compact argv in place onto the surviving arguments (kept[] indexes the
  // arguments after argv[0]), keeping the original strings and order.
  int out = 1;
  for (std::size_t k : kept) {
    argv[out++] = argv[k + 1];
  }
  *argc = out;
  argv[out] = nullptr;
  return opt;
}

// Owns the event tracer handed to a Module and writes the ETDump at the end.
// make_tracer() returns nullptr when devtools are off, which is what Module
// already defaults to, so call sites need no branching.
class DevtoolsSession {
 public:
  explicit DevtoolsSession(DevtoolsOptions opt) : opt_(std::move(opt)) {}

  bool enabled() const { return opt_.enabled(); }

  std::unique_ptr<executorch::runtime::EventTracer> make_tracer() {
#ifdef SPYRE_DEVTOOLS
    if (!opt_.enabled()) {
      return nullptr;
    }
    auto gen = std::make_unique<executorch::etdump::ETDumpGen>();
    if (opt_.debug_level != DebugLevel::kNone) {
      debug_buffer_.assign(opt_.debug_buffer_size, 0);
      auto r = gen->set_debug_buffer(
          {debug_buffer_.data(), debug_buffer_.size()});
      if (!r.ok()) {
        std::fprintf(stderr, "ETDump: set_debug_buffer failed: 0x%x\n",
                     static_cast<unsigned>(r.error()));
        std::exit(2);
      }
    }
    gen->set_event_tracer_debug_level(to_et_level(opt_.debug_level));
    gen_ = gen.get();
    return gen;
#else
    return nullptr;
#endif
  }

  // Write the ETDump (and debug buffer) to disk. Returns false on an I/O
  // error. A no-op returning true when devtools are off. The tracer must still
  // be alive, i.e. the Module that owns it has not been destroyed yet.
  bool write() {
#ifdef SPYRE_DEVTOOLS
    if (gen_ == nullptr) {
      return true;
    }
    executorch::etdump::ETDumpResult res = gen_->get_etdump_data();
    if (res.buf == nullptr || res.size == 0) {
      std::fprintf(stderr, "ETDump: no data recorded\n");
      return false;
    }
    if (!write_file(opt_.etdump_path, res.buf, res.size)) {
      return false;
    }
    std::printf("ETDUMP: wrote %s (%zu bytes)\n", opt_.etdump_path.c_str(),
                res.size);
    // ETDumpGen does not own the returned buffer; it was malloc()ed.
    std::free(res.buf);
    if (!debug_buffer_.empty()) {
      const std::string path = opt_.etdump_path + ".debug.bin";
      if (!write_file(path, debug_buffer_.data(), debug_buffer_.size())) {
        return false;
      }
      std::printf("ETDUMP: wrote debug buffer %s (%zu bytes)\n", path.c_str(),
                  debug_buffer_.size());
    }
    gen_ = nullptr;
#endif
    return true;
  }

 private:
  static bool write_file(const std::string& path, const void* data,
                         size_t n) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
      std::fprintf(stderr, "ETDump: cannot open %s for writing\n",
                   path.c_str());
      return false;
    }
    const size_t w = std::fwrite(data, 1, n, f);
    const bool ok = (w == n) && std::fclose(f) == 0;
    if (!ok) {
      std::fprintf(stderr, "ETDump: short write to %s\n", path.c_str());
    }
    return ok;
  }

  DevtoolsOptions opt_;
  std::vector<uint8_t> debug_buffer_;
#ifdef SPYRE_DEVTOOLS
  executorch::etdump::ETDumpGen* gen_ = nullptr;  // owned by the Module
#endif
};

}  // namespace spyre_runner
