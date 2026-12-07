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
// Process-wide libaiupti kernel-record collector (devtools M6b, issue #20).
//
// Registers libaiupti's buffer callbacks and enables AIUPTI_ACTIVITY_KIND_CMPT
// on first use, then hands back the CMPT records of one forward:
//
//   collector.clear();            // before the first launch of a forward
//   ... launch kernels, synchronizeDevice ...
//   collector.take(&records);     // flush, then move out what arrived
//
// No torch.profiler / Kineto session is involved. This is the code shape the
// pod probe in scripts/devtools/aiupti_direct_probe/ exercised.
//
// Limitation, measured on the pod: while this collector is armed, starting
// torch.profiler in the same process raises ("Kineto Profiler on AIU got error
// from function enableAiuptiActivities"). The collector is therefore opt-in
// (EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS=1) and never starts on its own.
//
// Compiled only with SPYRE_HAS_AIUPTI (CMake option EXECUTORCH_SPYRE_AIUPTI);
// otherwise start() reports that the build lacks it.

#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "SpyreDeviceTime.h"

#ifdef SPYRE_HAS_AIUPTI
#include <libaiupti/aiupti_activity.h>

#include <cstdlib>
#endif

namespace executorch {
namespace backends {
namespace spyre {

class AiuptiCollector {
 public:
  static AiuptiCollector& instance() {
    static AiuptiCollector c;
    return c;
  }

  // Idempotent. True when records are being collected. On failure `error()`
  // says why; a failed start is not retried (one warning, then host-only).
  bool ensure_started() {
    std::lock_guard<std::mutex> g(mu_);
    if (attempted_) return started_;
    attempted_ = true;
#ifdef SPYRE_HAS_AIUPTI
    int rc = aiuptiActivityRegisterCallbacks(&on_request, &on_complete);
    if (rc != AIUPTI_SUCCESS) {
      error_ = "aiuptiActivityRegisterCallbacks failed: " + std::to_string(rc);
      return false;
    }
    rc = aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_CMPT);
    if (rc != AIUPTI_SUCCESS) {
      error_ = "aiuptiActivityEnable(CMPT) failed: " + std::to_string(rc);
      return false;
    }
    started_ = true;
#else
    error_ = "built without EXECUTORCH_SPYRE_AIUPTI";
#endif
    return started_;
  }

  const std::string& error() const { return error_; }

  // Drop anything collected so far (call right before a forward's first
  // launch).
  void clear() {
    std::lock_guard<std::mutex> g(mu_);
    records_.clear();
    dropped_baseline_ = dropped_now();
  }

  // Flush libaiupti, then move out the CMPT records collected since clear().
  // `dropped` gets the number of records libaiupti dropped in that window.
  // Returns false when the flush itself failed.
  bool take(std::vector<DeviceKernelRecord>* out, std::size_t* dropped) {
#ifdef SPYRE_HAS_AIUPTI
    if (aiuptiFlushAllActivities() != AIUPTI_SUCCESS) return false;
#endif
    std::lock_guard<std::mutex> g(mu_);
    *out = std::move(records_);
    records_.clear();
    const std::size_t now = dropped_now();
    *dropped = now >= dropped_baseline_ ? now - dropped_baseline_ : now;
    return true;
  }

 private:
  AiuptiCollector() = default;

#ifdef SPYRE_HAS_AIUPTI
  static constexpr std::size_t kBufSize = 1 << 20;

  static void on_request(std::uint8_t** buffer, std::size_t* size,
                         std::size_t* max_records) {
    *buffer = static_cast<std::uint8_t*>(std::malloc(kBufSize));
    *size = *buffer ? kBufSize : 0;
    *max_records = 0;
  }

  static void on_complete(std::uint8_t* buffer, std::size_t /*size*/,
                          std::size_t valid) {
    AiuptiCollector& self = instance();
    std::lock_guard<std::mutex> g(self.mu_);
    AIUpti_Activity* rec = nullptr;
    while (valid &&
           aiuptiActivityGetNextRecord(buffer, valid, &rec) == AIUPTI_SUCCESS &&
           rec) {
      if (rec->kind != AIUPTI_ACTIVITY_KIND_CMPT) continue;
      const auto* c = reinterpret_cast<const AIUpti_ActivityCompute*>(rec);
      DeviceKernelRecord r;
      r.correlation_id = c->correlation_id;
      r.start_ns = c->start;
      r.end_ns = c->end;
      r.estimated = c->timestamps_estimated != 0;
      self.records_.push_back(r);
    }
    std::free(buffer);
  }

  static std::size_t dropped_now() {
    std::size_t d = 0;
    aiuptiActivityGetNumDroppedRecords(&d);
    return d;
  }
#else
  static std::size_t dropped_now() { return 0; }
#endif

  std::mutex mu_;
  bool attempted_ = false;
  bool started_ = false;
  std::string error_;
  std::vector<DeviceKernelRecord> records_;
  std::size_t dropped_baseline_ = 0;
};

}  // namespace spyre
}  // namespace backends
}  // namespace executorch
