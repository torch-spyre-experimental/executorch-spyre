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
// Device-side kernel timestamps (devtools M6b, issue #20): the pure logic.
//
// libaiupti reports each kernel's device start/end in nanoseconds on
// CLOCK_REALTIME (measured on the pod image, see
// docs/devtools-device-timestamps.md). ExecuTorch's default PAL ticks come from
// a different clock (steady_clock, zeroed at et_pal_init). This header holds
// the two small, dependency-free pieces that connect them, so they can be
// tested on any host:
//
//   * the clock offset between CLOCK_REALTIME and the PAL ticks, and the
//     ns -> ticks conversion;
//   * the mapping from one forward's AIUPTI records to the delegate's kernels.
//
// The collector that actually talks to libaiupti is SpyreAiuptiCollector.h.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace executorch {
namespace backends {
namespace spyre {

// EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS: any non-empty value except "0". Takes
// effect only with a tracer attached and a build with EXECUTORCH_SPYRE_AIUPTI.
inline bool device_timestamps_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("EXECUTORCH_SPYRE_DEVICE_TIMESTAMPS");
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
  }();
  return on;
}

// One AIUPTI kernel (CMPT) record, reduced to what the mapping needs.
struct DeviceKernelRecord {
  std::uint32_t correlation_id = 0;
  std::uint64_t start_ns = 0;  // CLOCK_REALTIME, nanoseconds
  std::uint64_t end_ns = 0;
  bool estimated = false;  // libaiupti: timestamps_estimated != 0
};

// Offset (CLOCK_REALTIME ns minus PAL-ticks-as-ns) from one sample: a realtime
// reading taken between two tick readings. The tick midpoint is used, so the
// error is half the time the three reads took. `num`/`den` are the PAL ratio
// (ns = ticks * num / den).
inline std::int64_t clock_offset_ns(std::uint64_t realtime_ns,
                                    std::uint64_t ticks_before,
                                    std::uint64_t ticks_after,
                                    std::uint64_t num, std::uint64_t den) {
  const std::uint64_t lo = std::min(ticks_before, ticks_after);
  const std::uint64_t hi = std::max(ticks_before, ticks_after);
  const std::uint64_t mid = lo + (hi - lo) / 2;
  const auto mid_ns = static_cast<std::int64_t>(
      static_cast<unsigned __int128>(mid) * num / (den == 0 ? 1 : den));
  return static_cast<std::int64_t>(realtime_ns) - mid_ns;
}

// Convert a CLOCK_REALTIME timestamp to PAL ticks. Returns false (and leaves
// `ticks` untouched) when the instant precedes the PAL's zero, i.e. the offset
// is wrong or the record is from another process epoch.
inline bool realtime_ns_to_ticks(std::uint64_t realtime_ns,
                                 std::int64_t offset_ns, std::uint64_t num,
                                 std::uint64_t den, std::uint64_t* ticks) {
  const std::int64_t ns = static_cast<std::int64_t>(realtime_ns) - offset_ns;
  if (ns < 0) return false;
  *ticks = static_cast<std::uint64_t>(static_cast<unsigned __int128>(ns) * den /
                                      (num == 0 ? 1 : num));
  return true;
}

enum class DeviceMapStatus {
  kOk,
  kNoKernels,      // the bucket has no kernels: nothing to map
  kCountMismatch,  // records != kernels: no safe one-to-one mapping
  kEstimated,      // a record's timestamps are host estimates, not device time
  kBadSpan,        // end < start in some record
};

inline const char* to_string(DeviceMapStatus s) {
  switch (s) {
    case DeviceMapStatus::kOk:
      return "ok";
    case DeviceMapStatus::kNoKernels:
      return "no_kernels";
    case DeviceMapStatus::kCountMismatch:
      return "count_mismatch";
    case DeviceMapStatus::kEstimated:
      return "estimated";
    case DeviceMapStatus::kBadSpan:
      return "bad_span";
  }
  return "unknown";
}

// Map one forward's records onto its `n_kernels` kernels, in launch order.
// Kernels run in submission order on one stream, so sorting by device start
// recovers launch order. Only an exact one-to-one match is accepted: a
// JobPlan that produces several control-block records, or an unrelated kernel
// in the window, would make any other mapping a guess.
inline DeviceMapStatus order_records_by_launch(
    std::vector<DeviceKernelRecord> records, std::size_t n_kernels,
    std::vector<DeviceKernelRecord>* ordered) {
  if (n_kernels == 0) return DeviceMapStatus::kNoKernels;
  if (records.size() != n_kernels) return DeviceMapStatus::kCountMismatch;
  for (const auto& r : records) {
    if (r.estimated) return DeviceMapStatus::kEstimated;
    if (r.end_ns < r.start_ns) return DeviceMapStatus::kBadSpan;
  }
  std::stable_sort(
      records.begin(), records.end(),
      [](const DeviceKernelRecord& a, const DeviceKernelRecord& b) {
        return a.start_ns != b.start_ns ? a.start_ns < b.start_ns
                                        : a.correlation_id < b.correlation_id;
      });
  *ordered = std::move(records);
  return DeviceMapStatus::kOk;
}

}  // namespace spyre
}  // namespace backends
}  // namespace executorch
