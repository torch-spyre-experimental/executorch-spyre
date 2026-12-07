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
// ExecuTorch devtools profiling events emitted from inside the Spyre delegate.
//
// The delegate reports its own phases and kernels to the ExecuTorch
// EventTracer, so an ETDump shows them under the delegate's DELEGATE_CALL and
// the Inspector links each one back to the edge nodes it covers through the
// delegate's debug_handle_map (executorch/backends/spyre/devtools.py).
//
// Ids are strings and must match the AOT map exactly:
//   * phases (kPhase*) map to every node of the partition;
//   * kernels use the "debug_id" that preprocess wrote into each kernel's
//     header entry (k{k} or b{b}/k{k}); the runtime never builds names itself.
//
// Cost when off: every hook is a no-op when the tracer pointer is null, and
// ExecuTorch compiles the hooks out entirely without ET_EVENT_TRACER_ENABLED.
// Nothing here changes the existing EXECUTORCH_SPYRE_PROFILE log lines.
//
// Per-kernel times need EXECUTORCH_SPYRE_SYNC_EACH_KERNEL=1 (a device sync
// after each launchJobPlan); otherwise launchJobPlan only enqueues and the
// kernel rows would measure submission, so they are not emitted. Syncing each
// kernel serializes submission: treat those times as relative hotspots, not as
// production timings.

#pragma once

#include <executorch/runtime/core/event_tracer.h>
#include <executorch/runtime/core/event_tracer_hooks_delegate.h>
#include <executorch/runtime/platform/platform.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace executorch {
namespace backends {
namespace spyre {

// Delegate debug ids of the phases. Keep in sync with PHASE_IDS in
// executorch/backends/spyre/devtools.py (checked by a host test). kPhaseInit
// is reserved in the AOT map but not emitted: ExecuTorch v1.5.1 records
// init-time delegate events without an instruction id, so per-delegate init
// rows cannot be attributed (see SpyreBackend::init).
inline constexpr const char* kPhaseInit = "init";
inline constexpr const char* kPhaseH2d = "h2d";
inline constexpr const char* kPhaseAlloc = "alloc";
inline constexpr const char* kPhaseLaunchSubmit = "launch_submit";
inline constexpr const char* kPhaseDeviceSync = "device_sync";
inline constexpr const char* kPhaseD2h = "d2h";

// EXECUTORCH_SPYRE_SYNC_EACH_KERNEL: any non-empty value except "0".
inline bool sync_each_kernel_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("EXECUTORCH_SPYRE_SYNC_EACH_KERNEL");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

// Compact metadata attached to a phase event, decoded on the Python side by
// spyre_delegate_metadata_parser(). A short "key=value;..." ASCII string: the
// Inspector hands raw metadata back as text, and this stays readable in a raw
// ETDump dump. Only the fields that are set are written.
struct PhaseMetadata {
  int bucket = -1;                      // selected shape bucket
  std::vector<std::int64_t> shape_key;  // that bucket's dynamic dims
  long long n_h2d = -1;                 // inputs copied host->device this call
  long long n_cache_hit = -1;           // inputs served from the weight cache
  long long n_kernels = -1;             // kernels in the selected bucket

  std::string encode() const {
    std::string s;
    auto add = [&s](const char* k, const std::string& v) {
      if (!s.empty()) s += ';';
      s += k;
      s += '=';
      s += v;
    };
    if (bucket >= 0) add("bucket", std::to_string(bucket));
    if (!shape_key.empty()) {
      std::string v;
      for (std::size_t i = 0; i < shape_key.size(); ++i) {
        if (i) v += ',';
        v += std::to_string(shape_key[i]);
      }
      add("shape_key", v);
    }
    if (n_h2d >= 0) add("n_h2d", std::to_string(n_h2d));
    if (n_cache_hit >= 0) add("n_cache_hit", std::to_string(n_cache_hit));
    if (n_kernels >= 0) add("n_kernels", std::to_string(n_kernels));
    return s;
  }
};

// RAII scope over start/end_profiling_delegate for one named phase. A null
// tracer makes it inert. end() may be called early (e.g. to attach metadata);
// the destructor then does nothing, so an early return or an exception
// unwinding out of execute() still closes the event.
class PhaseScope {
 public:
  PhaseScope(::executorch::runtime::EventTracer* tracer, const char* name)
      : tracer_(tracer) {
    if (tracer_ != nullptr) {
      entry_ = ::executorch::runtime::event_tracer_start_profiling_delegate(
          tracer_, name, ::executorch::runtime::kUnsetDelegateDebugIntId);
      open_ = true;
    }
  }
  PhaseScope(const PhaseScope&) = delete;
  PhaseScope& operator=(const PhaseScope&) = delete;
  ~PhaseScope() { end(); }

  void end(const std::string& metadata = std::string()) {
    if (!open_) return;
    open_ = false;
    ::executorch::runtime::event_tracer_end_profiling_delegate(
        tracer_, entry_, metadata.empty() ? nullptr : metadata.data(),
        metadata.size());
  }

 private:
  ::executorch::runtime::EventTracer* tracer_ = nullptr;
  ::executorch::runtime::EventTracerEntry entry_{};
  bool open_ = false;
};

// Log one kernel that already ran, with explicit start/end ticks taken from
// ExecuTorch's own clock (pal_current_ticks), the same clock the phase events
// use. An empty debug id (a .pte exported before ids existed) is skipped: the
// AOT map has no entry for it, so the Inspector could not attribute it.
inline void log_kernel(::executorch::runtime::EventTracer* tracer,
                       const std::string& debug_id, et_timestamp_t start,
                       et_timestamp_t end, const std::string& metadata = "") {
  if (tracer == nullptr || debug_id.empty()) return;
  ::executorch::runtime::event_tracer_log_profiling_delegate(
      tracer, debug_id.c_str(), ::executorch::runtime::kUnsetDelegateDebugIntId,
      start, end, metadata.empty() ? nullptr : metadata.data(),
      metadata.size());
}

// Delegate debug id under which delegate output `index` is logged ("out{j}").
// Must match output_debug_id() in executorch/backends/spyre/devtools.py, whose
// AOT map gives every out{j} the partition's debug handles.
inline std::string output_debug_id(std::size_t index) {
  return "out" + std::to_string(index);
}

// True when the attached tracer wants delegate outputs: debug level
// `outputs` or `intermediates`. False (and free) with no tracer, and always
// false without ET_EVENT_TRACER_ENABLED.
inline bool want_outputs(::executorch::runtime::EventTracer* tracer) {
#ifdef ET_EVENT_TRACER_ENABLED
  return tracer != nullptr &&
         tracer->event_tracer_debug_level() >=
             ::executorch::runtime::EventTracerDebugLogLevel::kProgramOutputs;
#else
  (void)tracer;
  return false;
#endif
}

// Log one delegate output (an ExecuTorch CPU tensor, after D2H) into the
// ETDump debug buffer under output_debug_id(index). No-op unless
// want_outputs(tracer). ETDumpGen aborts if the debug buffer is full, so size
// it with the runner's --debug_buffer_size.
inline void log_output(::executorch::runtime::EventTracer* tracer,
                       std::size_t index,
                       const ::executorch::aten::Tensor& output) {
  if (!want_outputs(tracer)) return;
  const std::string id = output_debug_id(index);
  ::executorch::runtime::event_tracer_log_output_delegate(
      tracer, id.c_str(), ::executorch::runtime::kUnsetDelegateDebugIntId,
      output);
}

inline et_timestamp_t now_ticks() {
  return ::executorch::runtime::pal_current_ticks();
}

}  // namespace spyre
}  // namespace backends
}  // namespace executorch
