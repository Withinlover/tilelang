// Included in the host-only registration translation unit.
#include <ccu/ccu_launch.h>
#include <ccu/ccu_primitives.hpp>
#include <cstdio>
#include <exception>
#include <hccl/hccl_res.h>
#include <stdexcept>
#include <string>

namespace ccu = AscendC::ccu;

struct Args {
  uint32_t rank, world;
  const ChannelHandle *channels;
  char error[256];
};

static void Check(int rc, const char *where) {
  if (rc)
    throw std::runtime_error(std::string(where) + " status " +
                             std::to_string(rc));
}

#define CHECK_CCU(expr) Check(int(expr), #expr)

static ccu::Variable Scalar(uint64_t value) {
  ccu::Variable result;
  result = value;
  return result;
}

static ccu::Variable Bytes(ccu::Variable count) {
  ccu::Variable result;
  result = count + count;
  result += result;
  return result;
}

struct Buffer {
  ccu::Variable addr, token;
  explicit Buffer(uint32_t first) {
    CHECK_CCU(ccu::LoadArg(addr, first));
    CHECK_CCU(ccu::LoadArg(token, first + 1));
  }
};

template <typename T> static T At(const Buffer &buffer, uint64_t byteOffset) {
  T result;
  result.addr = buffer.addr;
  if (byteOffset)
    result.addr += Scalar(byteOffset);
  result.token = buffer.token;
  return result;
}

static ccu::Variable Offset(const Buffer &buffer, uint64_t bytes) {
  if (!bytes)
    return buffer.addr;
  ccu::Variable addr;
  addr = buffer.addr + Scalar(bytes);
  return addr;
}

static void Fence(const Args &args, uint16_t mask) {
  for (unsigned p = 0; p < args.world; ++p)
    if (p != args.rank)
      CHECK_CCU(ccu::NotifyRecord(args.channels[p], 0, mask));
  for (unsigned p = 0; p < args.world; ++p)
    if (p != args.rank)
      CHECK_CCU(ccu::NotifyWait(args.channels[p], 0, mask));
}

static void Program(CcuKernelArg opaque);

extern "C" int Register(Args *args, CcuInsHandle instance, uint32_t die,
                        const char *name, uint32_t expected,
                        CcuKernelHandle *kernel) {
  try {
    const void *params[] = {args};
    CHECK_CCU(HcommCcuKernelRegisterStart(instance));
    auto rc = HcommCcuKernelRegister(instance, die, name,
                                     reinterpret_cast<const void *>(&Program),
                                     params, 1, kernel);
    auto end = HcommCcuKernelRegisterEnd(instance);
    CHECK_CCU(rc);
    CHECK_CCU(end);
    if (*args->error)
      return -1;
    uint32_t count{};
    CHECK_CCU(HcommCcuGetTaskArgsNum(*kernel, &count));
    if (count != expected) {
      std::snprintf(args->error, sizeof(args->error),
                    "LoadArg layout: expected %u, got %u", expected, count);
      return -1;
    }
    return 0;
  } catch (const std::exception &e) {
    if (!*args->error)
      std::snprintf(args->error, sizeof(args->error), "%s", e.what());
    return -1;
  }
}
