// CANN 9.2. One dedicated HCCL domain per group. Handles belong to the domain.
#include <acl/acl.h>
#include <ccu/ccu_launch.h>
#include <ccu/ccu_res.h>
#include <cstdio>
#include <cstring>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hccl_ccu_res.h>
#include <vector>

struct Resources {
  HcclComm comm;
  aclrtStream stream;
  CcuInsHandle instance;
  ThreadHandle thread;
  uint32_t rank, world, die;
  ChannelHandle channels[256];
};

static thread_local char error[256];

static int Fail(const char *where, int rc) {
  std::snprintf(error, sizeof(error), "%s failed (status %d)", where, rc);
  return rc;
}

#define CHECK(expr)                                                            \
  do {                                                                         \
    int rc = int(expr);                                                        \
    if (rc)                                                                    \
      return Fail(#expr, rc);                                                  \
  } while (0)

extern "C" const char *LastError() { return error; }

static int Select(const Resources &r, unsigned peer, HcclChannelDesc &desc) {
  CommLink *links = nullptr;
  uint32_t count = 0;
  CHECK(HcclRankGraphGetLinks(r.comm, 0, r.rank, peer, &links, &count));
  for (unsigned i = 0; i < count; ++i) {
    auto &link = links[i];
    if (link.linkAttr.linkProtocol != COMM_PROTOCOL_UB_CTP)
      continue;
    EndpointAttrDieId die{};
    CHECK(HcclRankGraphGetEndpointInfo(r.comm, r.rank, &link.srcEndpointDesc,
                                       ENDPOINT_ATTR_DIE_ID, sizeof(die),
                                       &die));
    if (die != r.die)
      continue;
    desc.channelProtocol = COMM_PROTOCOL_UB_CTP;
    desc.remoteRank = peer;
    desc.localEndpoint = link.srcEndpointDesc;
    desc.remoteEndpoint = link.dstEndpointDesc;
    return 0;
  }
  return -1;
}

static int Connect(Resources &r) {
  std::vector<HcclChannelDesc> desc(r.world - 1);
  std::vector<ChannelHandle> handles(desc.size());
  for (r.die = 0; r.die < 2; ++r.die) {
    CHECK(HcclChannelDescInit(desc.data(), desc.size()));
    unsigned n = 0;
    for (unsigned p = 0; p < r.world; ++p) {
      if (p == r.rank)
        continue;
      int status = Select(r, p, desc[n]);
      if (status == -1)
        break;
      if (status)
        return status;
      ++n;
    }
    if (n != desc.size())
      continue;
    CHECK(HcclChannelAcquire(r.comm, COMM_ENGINE_CCU, desc.data(), n,
                             handles.data()));
    for (unsigned i = 0; i < n; ++i)
      r.channels[desc[i].remoteRank] = handles[i];
    return 0;
  }
  return Fail("no single die with UB_CTP links to all ranks", -1);
}

extern "C" int Open(Resources *r, const char *table, unsigned rank,
                    unsigned world) {
  const char *soc = aclrtGetSocName();
  if (!soc || !std::strstr(soc, "950"))
    return Fail("expected an Ascend 950 with CCU support", -1);
  CHECK(HcclCommInitClusterInfo(table, rank, &r->comm));
  CHECK(HcclGetRankId(r->comm, &r->rank));
  CHECK(HcclGetRankSize(r->comm, &r->world));
  if (r->rank != rank || r->world != world || world < 2 || world > 256)
    return Fail("HCCL rank/mesh mismatch", -1);
  if (int rc = Connect(*r))
    return rc;
  // The domain may create its own instance lazily under CCU_SCHED.
  uint32_t count = 0;
  CHECK(HcclCommQueryCcuIns(r->comm, &r->instance, &count));
  if (count != 1 || !r->instance)
    return Fail("no unique CCU instance", -1);
  CHECK(aclrtCreateStream(&r->stream));
  CHECK(HcclThreadAcquireWithStream(r->comm, COMM_ENGINE_CCU, r->stream, 0,
                                    &r->thread));
  return 0;
}

extern "C" int Close(Resources *r) {
  // CommDestroy also owns partially acquired channels, threads and kernels.
  if (r->comm) {
    CHECK(HcclCommDestroy(r->comm));
    r->comm = nullptr;
  }
  if (r->stream) {
    CHECK(aclrtDestroyStream(r->stream));
    r->stream = nullptr;
  }
  return 0;
}

extern "C" int Launch(Resources *r, CcuKernelHandle kernel, uint64_t *words,
                      uint32_t n) {
  CHECK(HcommCcuKernelLaunch(r->thread, kernel, words, n));
  CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
  return 0;
}

extern "C" int Allocate(void **ptr, const void *data, size_t bytes) {
  CHECK(aclrtMalloc(ptr, bytes, ACL_MEM_MALLOC_HUGE_ONLY));
  CHECK(aclrtMemcpy(*ptr, bytes, data, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  return 0;
}

extern "C" int Download(void *data, const void *ptr, size_t bytes) {
  CHECK(aclrtMemcpy(data, bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
  return 0;
}
