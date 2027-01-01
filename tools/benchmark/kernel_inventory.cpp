// CUDA 13 CUPTI injection library. Collect launches, including graph nodes,
// without instrumenting serving code. See docs/BUILD.md.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace {
void check(CUptiResult status) {
  if (status == CUPTI_SUCCESS) return;
  const char* message = nullptr;
  cuptiGetResultString(status, &message);
  std::fprintf(stderr, "kernel inventory: %s\n", message ? message : "CUPTI error");
  std::abort();
}
void CUPTIAPI allocate(uint8_t** buffer, size_t* bytes, size_t* limit) {
  *bytes = 8 << 20;
  *limit = 0;
  *buffer = static_cast<uint8_t*>(std::malloc(*bytes));
  if (!*buffer) std::abort();
}
void CUPTIAPI consume(CUcontext context, uint32_t stream, uint8_t* buf, size_t, size_t valid) {
  char path[4096];
  if (std::snprintf(path, sizeof(path), "%s/%d.tsv", std::getenv("QVAC_GRID_TRACE_DIR"),
                    getpid()) >= static_cast<int>(sizeof(path))) std::abort();
  auto* file = std::fopen(path, "a");
  if (!file) std::abort();
  CUpti_Activity* record = nullptr;
  while (valid) {
    auto status = cuptiActivityGetNextRecord(buf, valid, &record);
    if (status == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
    check(status);
    if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
    auto* k = reinterpret_cast<CUpti_ActivityKernel10*>(record);
    std::fprintf(file, "%llu\t%llu\t%u\t%u\t%s\n", (unsigned long long)k->start,
                 (unsigned long long)k->end, k->deviceId, k->graphId, k->name);
  }
  size_t dropped = 0;
  check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped));
  if (dropped) std::fprintf(file, "DROPPED\t%zu\n", dropped);
  if (std::fclose(file)) std::abort();
  std::free(buf);
}
}  // namespace
extern "C" int InitializeInjection() {
  if (!std::getenv("QVAC_GRID_TRACE_DIR")) return 0;
  check(cuptiActivityRegisterCallbacks(allocate, consume));
  check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
  check(cuptiActivityFlushPeriod(250));
  std::atexit([] { cuptiActivityFlushAll(0); });
  return 1;
}
