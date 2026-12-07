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
// Host-only tests for runtime/SpyreDeviceTime.h (clock conversion and the
// one-to-one mapping of libaiupti records onto kernels). No ExecuTorch, torch
// or Spyre stack is needed.

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "runtime/SpyreDeviceTime.h"

namespace executorch {
namespace backends {
namespace spyre {
namespace {

// A PAL with 1 ns ticks (the ratio ExecuTorch's posix PAL reports).
constexpr std::uint64_t kNum = 1, kDen = 1;

DeviceKernelRecord rec(std::uint32_t corr, std::uint64_t s, std::uint64_t e,
                       bool est = false) {
  DeviceKernelRecord r;
  r.correlation_id = corr;
  r.start_ns = s;
  r.end_ns = e;
  r.estimated = est;
  return r;
}

TEST(SpyreDeviceTime, OffsetUsesTickMidpoint) {
  // Realtime read at 1000 ns; ticks read at 400 and 600 (midpoint 500).
  EXPECT_EQ(clock_offset_ns(1000, 400, 600, kNum, kDen), 500);
  // Order of the two tick reads does not matter.
  EXPECT_EQ(clock_offset_ns(1000, 600, 400, kNum, kDen), 500);
}

TEST(SpyreDeviceTime, OffsetAppliesRatio) {
  // 10 ticks at 2 ns each -> 20 ns midpoint.
  EXPECT_EQ(clock_offset_ns(100, 10, 10, 2, 1), 80);
}

TEST(SpyreDeviceTime, RealtimeToTicksRoundTrips) {
  const std::int64_t off = 5000;  // realtime = ticks + 5000
  std::uint64_t t = 0;
  ASSERT_TRUE(realtime_ns_to_ticks(5000 + 123, off, kNum, kDen, &t));
  EXPECT_EQ(t, 123u);
}

TEST(SpyreDeviceTime, RealtimeBeforePalZeroIsRejected) {
  std::uint64_t t = 777;
  EXPECT_FALSE(realtime_ns_to_ticks(10, 5000, kNum, kDen, &t));
  EXPECT_EQ(t, 777u);  // untouched
}

TEST(SpyreDeviceTime, OrdersRecordsByStartNotArrival) {
  std::vector<DeviceKernelRecord> out;
  const auto st = order_records_by_launch(
      {rec(7, 300, 400), rec(5, 100, 200), rec(6, 200, 300)}, 3, &out);
  ASSERT_EQ(st, DeviceMapStatus::kOk);
  ASSERT_EQ(out.size(), 3u);
  EXPECT_EQ(out[0].correlation_id, 5u);
  EXPECT_EQ(out[1].correlation_id, 6u);
  EXPECT_EQ(out[2].correlation_id, 7u);
}

TEST(SpyreDeviceTime, TieOnStartBreaksByCorrelation) {
  std::vector<DeviceKernelRecord> out;
  ASSERT_EQ(order_records_by_launch({rec(9, 50, 60), rec(4, 50, 70)}, 2, &out),
            DeviceMapStatus::kOk);
  EXPECT_EQ(out[0].correlation_id, 4u);
}

TEST(SpyreDeviceTime, RejectsNoKernels) {
  std::vector<DeviceKernelRecord> out;
  EXPECT_EQ(order_records_by_launch({}, 0, &out), DeviceMapStatus::kNoKernels);
}

TEST(SpyreDeviceTime, RejectsCountMismatchBothWays) {
  std::vector<DeviceKernelRecord> out;
  // Fewer records than kernels (a kernel produced no record) ...
  EXPECT_EQ(order_records_by_launch({rec(1, 0, 1)}, 2, &out),
            DeviceMapStatus::kCountMismatch);
  // ... and more (an unrelated record landed in the window).
  EXPECT_EQ(order_records_by_launch({rec(1, 0, 1), rec(2, 1, 2), rec(3, 2, 3)},
                                    2, &out),
            DeviceMapStatus::kCountMismatch);
}

TEST(SpyreDeviceTime, RejectsEstimatedTimestamps) {
  std::vector<DeviceKernelRecord> out;
  EXPECT_EQ(order_records_by_launch({rec(1, 0, 5, /*est=*/true)}, 1, &out),
            DeviceMapStatus::kEstimated);
}

TEST(SpyreDeviceTime, RejectsEndBeforeStart) {
  std::vector<DeviceKernelRecord> out;
  EXPECT_EQ(order_records_by_launch({rec(1, 10, 5)}, 1, &out),
            DeviceMapStatus::kBadSpan);
}

TEST(SpyreDeviceTime, StatusNamesAreStable) {
  // These strings appear in the runtime's ET_LOG line and in docs.
  EXPECT_STREQ(to_string(DeviceMapStatus::kOk), "ok");
  EXPECT_STREQ(to_string(DeviceMapStatus::kCountMismatch), "count_mismatch");
  EXPECT_STREQ(to_string(DeviceMapStatus::kEstimated), "estimated");
}

}  // namespace
}  // namespace spyre
}  // namespace backends
}  // namespace executorch
