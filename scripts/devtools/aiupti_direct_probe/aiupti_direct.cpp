// Copyright 2026 The ExecuTorch-Spyre Authors.
// Licensed under the Apache License, Version 2.0.
//
// Issue #20 probe: collect AIUPTI kernel (CMPT) records by calling libaiupti
// directly, with no torch.profiler / Kineto session. This is the code shape a
// delegate-side collector would have. Built as a shared library and driven from
// Python by aiupti_direct_probe.py (the Python process supplies the device and
// launches the kernels).
//
// Build (in the pod):
//   g++ -O1 -std=c++17 -fPIC -shared aiupti_direct.cpp -o libaiupti_direct.so \
//       -I/opt/ibm/spyre/runtime/include -L/opt/ibm/spyre/runtime/lib -laiupti
//       \ -Wl,-rpath,/opt/ibm/spyre/runtime/lib

#include <libaiupti/aiupti_activity.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

constexpr size_t kBufSize = 1 << 20;

struct Rec {
  uint32_t correlation_id;
  uint64_t start, end;
  uint64_t cycles_ts[5];
  uint8_t estimated;
  char name[128];
};

std::mutex g_mu;
std::vector<Rec> g_recs;
size_t g_buffers_requested = 0, g_buffers_completed = 0, g_other_kinds = 0;
int g_last_status = 0;

void on_request(uint8_t** buffer, size_t* size, size_t* max_records) {
  std::lock_guard<std::mutex> g(g_mu);
  *buffer = static_cast<uint8_t*>(std::malloc(kBufSize));
  *size = kBufSize;
  *max_records = 0;
  ++g_buffers_requested;
}

void on_complete(uint8_t* buffer, size_t /*size*/, size_t valid) {
  std::lock_guard<std::mutex> g(g_mu);
  ++g_buffers_completed;
  AIUpti_Activity* rec = nullptr;
  while (valid &&
         aiuptiActivityGetNextRecord(buffer, valid, &rec) == AIUPTI_SUCCESS &&
         rec) {
    if (rec->kind == AIUPTI_ACTIVITY_KIND_CMPT) {
      const auto* c = reinterpret_cast<const AIUpti_ActivityCompute*>(rec);
      Rec r{};
      r.correlation_id = c->correlation_id;
      r.start = c->start;
      r.end = c->end;
      r.cycles_ts[0] = c->cycles_ts1;
      r.cycles_ts[1] = c->cycles_ts2;
      r.cycles_ts[2] = c->cycles_ts3;
      r.cycles_ts[3] = c->cycles_ts4;
      r.cycles_ts[4] = c->cycles_ts5;
      r.estimated = c->timestamps_estimated;
      std::strncpy(r.name, c->name, sizeof(r.name) - 1);
      g_recs.push_back(r);
    } else {
      ++g_other_kinds;
    }
  }
  std::free(buffer);
}

}  // namespace

extern "C" {

// Returns 0 on success, else the first failing AIUpti_ResultTypes + 100*step.
int aiupti_direct_start() {
  int rc = aiuptiActivityRegisterCallbacks(on_request, on_complete);
  if (rc != AIUPTI_SUCCESS) return 100 + rc;
  rc = aiuptiActivityEnable(AIUPTI_ACTIVITY_KIND_CMPT);
  if (rc != AIUPTI_SUCCESS) return 200 + rc;
  return 0;
}

int aiupti_direct_flush() {
  return static_cast<int>(aiuptiFlushAllActivities());
}

int aiupti_direct_stop() {
  return static_cast<int>(aiuptiActivityDisable(AIUPTI_ACTIVITY_KIND_CMPT));
}

void aiupti_direct_clear() {
  std::lock_guard<std::mutex> g(g_mu);
  g_recs.clear();
}

size_t aiupti_direct_count() {
  std::lock_guard<std::mutex> g(g_mu);
  return g_recs.size();
}

// One record per line: corr start end est ts1..ts5 name
// Returns bytes written (excluding NUL).
size_t aiupti_direct_dump(char* out, size_t cap) {
  std::lock_guard<std::mutex> g(g_mu);
  size_t n = 0;
  for (const auto& r : g_recs) {
    int w = std::snprintf(
        out + n, cap - n, "%u %llu %llu %u %llu %llu %llu %llu %llu %s\n",
        r.correlation_id, (unsigned long long)r.start,
        (unsigned long long)r.end, (unsigned)r.estimated,
        (unsigned long long)r.cycles_ts[0], (unsigned long long)r.cycles_ts[1],
        (unsigned long long)r.cycles_ts[2], (unsigned long long)r.cycles_ts[3],
        (unsigned long long)r.cycles_ts[4], r.name);
    if (w < 0 || static_cast<size_t>(w) >= cap - n) break;
    n += static_cast<size_t>(w);
  }
  return n;
}

// requested, completed, non-CMPT records seen, dropped
void aiupti_direct_stats(size_t* out4) {
  std::lock_guard<std::mutex> g(g_mu);
  out4[0] = g_buffers_requested;
  out4[1] = g_buffers_completed;
  out4[2] = g_other_kinds;
  size_t dropped = 0;
  aiuptiActivityGetNumDroppedRecords(&dropped);
  out4[3] = dropped;
}

}  // extern "C"
