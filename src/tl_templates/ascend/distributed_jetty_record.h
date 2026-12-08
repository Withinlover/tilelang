#pragma once

#include <stdint.h>

namespace tl::dist_p0 {

// Private AOT ABI v2. The launcher supplies one exclusively owned UBC_CTP
// Jetty and one registered allocation per rank. All window addresses must
// denote subranges of those allocations, never unrelated registrations.
constexpr uint32_t kMaxParams = 16;
struct JettyWindow {
  uint64_t local;
  uint64_t remote;
  uint64_t bytes;
};

struct Launch {
  uint64_t jetty_table;
  int32_t rank;
  int32_t world;
  JettyWindow windows[kMaxParams];
  int32_t outbound_peer;
};
static_assert(sizeof(JettyWindow) == 24 && sizeof(Launch) == 408);

} // namespace tl::dist_p0
