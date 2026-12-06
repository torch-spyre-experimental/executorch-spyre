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
// Host-only tests for runtime/SpyreTracing.h against a recording fake
// EventTracer. Built with ET_EVENT_TRACER_ENABLED and ExecuTorch's runtime
// headers + PAL sources only (no torch, no Spyre stack); see the
// spyre_tracing_test target in ../CMakeLists.txt.

#include <executorch/runtime/core/evalue.h>
#include <executorch/runtime/platform/runtime.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "runtime/SpyreTracing.h"

namespace executorch {
namespace backends {
namespace spyre {
namespace {

using ::executorch::runtime::AllocatorID;
using ::executorch::runtime::ArrayRef;
using ::executorch::runtime::ChainID;
using ::executorch::runtime::DebugHandle;
using ::executorch::runtime::DelegateDebugIntId;
using ::executorch::runtime::EValue;
using ::executorch::runtime::EventTracer;
using ::executorch::runtime::EventTracerEntry;
using ::executorch::runtime::EventTracerFilterBase;
using ::executorch::runtime::LoggedEValueType;
using ::executorch::runtime::Result;

struct Recorded {
  std::string kind;  // "start" | "end" | "log" | "output"
  std::string name;
  DelegateDebugIntId int_id = 0;
  int64_t event_id = 0;
  et_timestamp_t start = 0, end = 0;
  std::string metadata;
};

class RecordingTracer : public EventTracer {
 public:
  std::vector<Recorded> events;

  EventTracerEntry start_profiling_delegate(const char* name,
                                            DelegateDebugIntId id) override {
    Recorded r;
    r.kind = "start";
    r.name = name ? name : "";
    r.int_id = id;
    r.event_id = next_id_;
    events.push_back(r);
    EventTracerEntry e{};
    e.event_id = next_id_++;
    return e;
  }
  void end_profiling_delegate(EventTracerEntry entry, const void* md,
                              size_t len) override {
    Recorded r;
    r.kind = "end";
    r.event_id = entry.event_id;
    if (md) r.metadata.assign(static_cast<const char*>(md), len);
    events.push_back(r);
  }
  void log_profiling_delegate(const char* name, DelegateDebugIntId id,
                              et_timestamp_t s, et_timestamp_t e,
                              const void* md, size_t len) override {
    Recorded r;
    r.kind = "log";
    r.name = name ? name : "";
    r.int_id = id;
    r.start = s;
    r.end = e;
    if (md) r.metadata.assign(static_cast<const char*>(md), len);
    events.push_back(r);
  }

  // Unused by SpyreTracing.h.
  void create_event_block(const char*) override {}
  EventTracerEntry start_profiling(const char*, ChainID, DebugHandle) override {
    return {};
  }
  void end_profiling(EventTracerEntry) override {}
  void track_allocation(AllocatorID, size_t) override {}
  AllocatorID track_allocator(const char*) override { return 0; }
  Result<bool> log_evalue(const EValue&, LoggedEValueType) override {
    return true;
  }
  Result<bool> log_intermediate_output_delegate(
      const char* name, DelegateDebugIntId id,
      const executorch::aten::Tensor& t) override {
    Recorded r;
    r.kind = "output";
    r.name = name ? name : "";
    r.int_id = id;
    r.start = t.numel();  // reuse: element count of the logged tensor
    events.push_back(r);
    return true;
  }
  Result<bool> log_intermediate_output_delegate(
      const char*, DelegateDebugIntId,
      const ArrayRef<executorch::aten::Tensor>) override {
    return true;
  }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId,
                                                const int&) override {
    return true;
  }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId,
                                                const bool&) override {
    return true;
  }
  Result<bool> log_intermediate_output_delegate(const char*, DelegateDebugIntId,
                                                const double&) override {
    return true;
  }
  void set_delegation_intermediate_output_filter(
      EventTracerFilterBase*) override {}

 private:
  int64_t next_id_ = 100;
};

class SpyreTracing : public ::testing::Test {
 protected:
  static void SetUpTestSuite() { ::executorch::runtime::runtime_init(); }
};

TEST_F(SpyreTracing, PhaseScopeEmitsStartAndEndWithStringId) {
  RecordingTracer t;
  {
    PhaseScope s(&t, kPhaseH2d);
  }
  ASSERT_EQ(t.events.size(), 2u);
  EXPECT_EQ(t.events[0].kind, "start");
  EXPECT_EQ(t.events[0].name, "h2d");
  // String ids only: the int id must be the "unset" sentinel, as ETDumpGen
  // requires exactly one of name / int id.
  EXPECT_EQ(t.events[0].int_id,
            ::executorch::runtime::kUnsetDelegateDebugIntId);
  EXPECT_EQ(t.events[1].kind, "end");
  EXPECT_EQ(t.events[1].event_id, t.events[0].event_id);
  EXPECT_TRUE(t.events[1].metadata.empty());
}

TEST_F(SpyreTracing, EarlyEndAttachesMetadataAndDestructorDoesNotDoubleEnd) {
  RecordingTracer t;
  {
    PhaseScope s(&t, kPhaseLaunchSubmit);
    s.end("bucket=1;n_kernels=3");
    s.end("ignored");  // second end is a no-op
  }
  ASSERT_EQ(t.events.size(), 2u);
  EXPECT_EQ(t.events[1].metadata, "bucket=1;n_kernels=3");
}

TEST_F(SpyreTracing, NullTracerIsInert) {
  PhaseScope s(nullptr, kPhaseD2h);
  s.end("x");
  log_kernel(nullptr, "k0", 1, 2);
  SUCCEED();
}

TEST_F(SpyreTracing, ScopeClosesOnEarlyReturn) {
  RecordingTracer t;
  auto f = [&](bool bail) -> int {
    PhaseScope s(&t, kPhaseAlloc);
    if (bail) return 1;
    s.end();
    return 0;
  };
  EXPECT_EQ(f(true), 1);
  ASSERT_EQ(t.events.size(), 2u);
  EXPECT_EQ(t.events[1].kind, "end");
}

TEST_F(SpyreTracing, NestedPhasesCloseInOrder) {
  RecordingTracer t;
  {
    PhaseScope outer(&t, kPhaseInit);
    {
      PhaseScope inner(&t, kPhaseH2d);
    }
  }
  ASSERT_EQ(t.events.size(), 4u);
  EXPECT_EQ(t.events[0].name, "init");
  EXPECT_EQ(t.events[1].name, "h2d");
  EXPECT_EQ(t.events[2].event_id, t.events[1].event_id);  // inner ends first
  EXPECT_EQ(t.events[3].event_id, t.events[0].event_id);
}

TEST_F(SpyreTracing, LogKernelUsesHeaderIdAndGivenTicks) {
  RecordingTracer t;
  const et_timestamp_t a = now_ticks();
  const et_timestamp_t b = now_ticks();
  EXPECT_LE(a, b);  // ExecuTorch's clock is monotonic
  log_kernel(&t, "b1/k0", a, b);
  ASSERT_EQ(t.events.size(), 1u);
  EXPECT_EQ(t.events[0].kind, "log");
  EXPECT_EQ(t.events[0].name, "b1/k0");
  EXPECT_EQ(t.events[0].int_id,
            ::executorch::runtime::kUnsetDelegateDebugIntId);
  EXPECT_EQ(t.events[0].start, a);
  EXPECT_EQ(t.events[0].end, b);
}

TEST_F(SpyreTracing, LogKernelSkipsMissingDebugId) {
  // A .pte exported before kernel debug ids existed: no AOT map entry, so the
  // event would be unattributable. It is dropped.
  RecordingTracer t;
  log_kernel(&t, "", 1, 2);
  EXPECT_TRUE(t.events.empty());
}

TEST_F(SpyreTracing, PhaseIdsMatchTheAotMap) {
  // Must equal PHASE_IDS in executorch/backends/spyre/devtools.py (the Python
  // side has the mirror test).
  const std::vector<std::string> ids = {kPhaseInit,       kPhaseH2d,
                                        kPhaseAlloc,      kPhaseLaunchSubmit,
                                        kPhaseDeviceSync, kPhaseD2h};
  EXPECT_EQ(ids,
            (std::vector<std::string>{"init", "h2d", "alloc", "launch_submit",
                                      "device_sync", "d2h"}));
}

TEST_F(SpyreTracing, OutputIdsMatchTheAotMap) {
  // Must equal output_debug_id() in executorch/backends/spyre/devtools.py.
  EXPECT_EQ(output_debug_id(0), "out0");
  EXPECT_EQ(output_debug_id(12), "out12");
}

TEST_F(SpyreTracing, LogOutputOnlyAtOutputsLevel) {
  float data[6] = {0, 1, 2, 3, 4, 5};
  ::executorch::aten::TensorImpl::SizesType sizes[2] = {2, 3};
  ::executorch::aten::TensorImpl::DimOrderType dim_order[2] = {0, 1};
  ::executorch::aten::TensorImpl::StridesType strides[2] = {3, 1};
  ::executorch::aten::TensorImpl impl(::executorch::aten::ScalarType::Float, 2,
                                      sizes, data, dim_order, strides);
  const ::executorch::aten::Tensor t(&impl);
  using ::executorch::runtime::EventTracerDebugLogLevel;

  RecordingTracer none;  // default level: kNoLogging
  EXPECT_FALSE(want_outputs(&none));
  log_output(&none, 0, t);
  EXPECT_TRUE(none.events.empty());

  for (auto level : {EventTracerDebugLogLevel::kProgramOutputs,
                     EventTracerDebugLogLevel::kIntermediateOutputs}) {
    RecordingTracer rec;
    rec.set_event_tracer_debug_level(level);
    EXPECT_TRUE(want_outputs(&rec));
    log_output(&rec, 1, t);
    ASSERT_EQ(rec.events.size(), 1u);
    EXPECT_EQ(rec.events[0].kind, "output");
    EXPECT_EQ(rec.events[0].name, "out1");
    EXPECT_EQ(rec.events[0].int_id,
              ::executorch::runtime::kUnsetDelegateDebugIntId);
    EXPECT_EQ(rec.events[0].start, 6);
  }

  EXPECT_FALSE(want_outputs(nullptr));
  log_output(nullptr, 0, t);  // must not crash
}

TEST(SpyreTracingMetadata, EncodesOnlySetFields) {
  PhaseMetadata m;
  EXPECT_EQ(m.encode(), "");
  m.bucket = 2;
  m.shape_key = {128, 4};
  m.n_h2d = 1;
  m.n_cache_hit = 4;
  EXPECT_EQ(m.encode(), "bucket=2;shape_key=128,4;n_h2d=1;n_cache_hit=4");
  PhaseMetadata k;
  k.bucket = 0;
  k.n_kernels = 3;
  EXPECT_EQ(k.encode(), "bucket=0;n_kernels=3");
}

}  // namespace
}  // namespace spyre
}  // namespace backends
}  // namespace executorch
