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
// BundledProgram (.bpte) verification for spyre_coverage_runner --bundled.
//
// Runs every bundled test case of "forward" on the Spyre device and verifies
// the outputs with ExecuTorch's own verifier (verify_method_outputs), next to
// the runner's manifest MATCH gate. Each case is checked at two tolerances:
//
//   gate     atol=0.1  rtol=0.02  the runner's manifest MATCH envelope, so the
//                                 two verdicts are about the same rule
//   default  atol=0.01 rtol=0.01  ExecuTorch's executor_runner defaults
//
// Output, per case i: "BUNDLED[i]: gate=pass|fail default=pass|fail", then
// "BUNDLED: cases=N gate=... default=..." over all cases.
//
// Known limitation: verify_method_outputs compares the full planned output
// shape. A bucketed (v3) delegate writes a smaller bucket's result into the
// front of the largest-bucket buffer, so every case except the largest bucket
// fails ("Method's output data mismatched the expected one") even when the
// values are right. The manifest gate compares only the logical prefix and is
// unaffected.
//
// Needs an ExecuTorch install built with EXECUTORCH_ENABLE_BUNDLE_IO (the
// SPYRE_DEVTOOLS=1 build), which provides libbundled_program.a. ExecuTorch
// does not install the higher-level BundledModule, so this uses the
// bundled_program API directly. Compiled only with SPYRE_DEVTOOLS.

#pragma once

#ifdef SPYRE_DEVTOOLS

#include <executorch/devtools/bundled_program/bundled_program.h>
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/extension/module/module.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace spyre_runner {

struct BundledVerdicts {
  bool ran = false;
  bool all_gate = true;
  bool all_default = true;
  size_t n_cases = 0;
};

// The manifest gate's envelope (spyre_coverage_runner.cpp kAtol/kRtol).
inline constexpr double kGateAtol = 1e-1, kGateRtol = 2e-2;
// ExecuTorch executor_runner's bundled-IO defaults.
inline constexpr double kDefaultAtol = 1e-2, kDefaultRtol = 1e-2;

// Runs all bundled test cases of "forward" in `bpte_path`. The bundle buffer
// must outlive the Module, so it is kept in `storage`. Returns ran=false on a
// load/parse error (printed to stderr).
inline BundledVerdicts run_bundled(const std::string& bpte_path,
                                   std::vector<uint8_t>* storage) {
  namespace bp = ::executorch::bundled_program;
  using ::executorch::extension::BufferDataLoader;
  using ::executorch::extension::Module;
  using ::executorch::runtime::Error;
  BundledVerdicts v;

  std::ifstream ifs(bpte_path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    std::fprintf(stderr, "cannot open %s\n", bpte_path.c_str());
    return v;
  }
  storage->resize(static_cast<size_t>(ifs.tellg()));
  ifs.seekg(0);
  ifs.read(reinterpret_cast<char*>(storage->data()),
           static_cast<std::streamsize>(storage->size()));
  void* const data = storage->data();

  if (!bp::is_bundled_program(data, storage->size())) {
    std::fprintf(stderr, "%s is not a BundledProgram\n", bpte_path.c_str());
    return v;
  }
  const void* program_data = nullptr;
  size_t program_len = 0;
  if (bp::get_program_data(data, storage->size(), &program_data,
                           &program_len) != Error::Ok) {
    std::fprintf(stderr, "get_program_data failed for %s\n", bpte_path.c_str());
    return v;
  }

  Module module(std::make_unique<BufferDataLoader>(program_data, program_len));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  auto method_res = module.method("forward");
#pragma GCC diagnostic pop
  if (!method_res.ok()) {
    std::fprintf(stderr, "load_method(forward) failed: 0x%x\n",
                 static_cast<unsigned>(method_res.error()));
    return v;
  }
  auto& method = *method_res.get();

  for (size_t i = 0;; ++i) {
    const Error in = bp::load_bundled_input(method, data, i);
    if (in == Error::InvalidArgument && i > 0) break;  // past the last case
    if (in != Error::Ok) {
      std::fprintf(stderr, "load_bundled_input(%zu) failed: 0x%x\n", i,
                   static_cast<unsigned>(in));
      if (i == 0) return v;
      break;
    }
    const Error ex = method.execute();
    if (ex != Error::Ok) {
      std::printf("BUNDLED[%zu]: run=fail (0x%x)\n", i,
                  static_cast<unsigned>(ex));
      v.all_gate = v.all_default = false;
      ++v.n_cases;
      continue;
    }
    // compute_method_output_error_stats is not used: in ExecuTorch v1.5.1 it
    // reads every output as fp32, so on fp16 outputs (all Spyre outputs) it
    // reports garbage max/mean (upstream fix: pytorch/executorch#22018, after
    // v1.5.1). verify_method_outputs is dtype-aware and is what decides.
    const bool gate = bp::verify_method_outputs(method, data, i, kGateRtol,
                                                kGateAtol) == Error::Ok;
    const bool dflt = bp::verify_method_outputs(method, data, i, kDefaultRtol,
                                                kDefaultAtol) == Error::Ok;
    std::printf("BUNDLED[%zu]: gate=%s default=%s\n", i, gate ? "pass" : "fail",
                dflt ? "pass" : "fail");
    v.all_gate = v.all_gate && gate;
    v.all_default = v.all_default && dflt;
    ++v.n_cases;
  }
  v.ran = v.n_cases > 0;
  std::printf("BUNDLED: cases=%zu gate=%s default=%s\n", v.n_cases,
              v.all_gate ? "pass" : "fail", v.all_default ? "pass" : "fail");
  return v;
}

}  // namespace spyre_runner

#endif  // SPYRE_DEVTOOLS
