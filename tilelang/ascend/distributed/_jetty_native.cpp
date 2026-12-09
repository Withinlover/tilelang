// Experimental Host adapter for the private one-outbound-SQ Jetty ABI.
#include <acl/acl.h>
#if __has_include(<hccl/hccl.h>)
#include <hccl/hccl.h>
#else
extern "C" int HcclGetRootInfo(void*);
#endif
#include <hccl/hccl_types.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_channel.h>
#include <hccl/hccl_rank_graph.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>
#include "tl_templates/ascend/distributed_jetty_record.h"

namespace {
using tl::dist_p0::Launch;
using tl::dist_p0::kMaxParams;

constexpr char tag[] = "tilelang-jetty-host";

struct State {
  int device{};
  int rank{};
  int world{2};
  size_t capacity{};
  HcclComm comm{};
  HcclMemHandle registration{};
  std::array<HcclChannelDesc, 2> desc{};
  uint32_t num_peers{};
  int outbound_peer{-1};
  aclrtStream stream{};
  void *local{}, *remote{}, *table{}, *record{};
  aclrtBinHandle binary{};
  aclrtFuncHandle function{};
  aclrtBinHandle local_binary{};
  aclrtFuncHandle local_function{};
  std::array<uint64_t, kMaxParams + 1> bound_remote{};
  std::array<uint64_t, kMaxParams> bound_local{};
  size_t remote_count{}, local_count{};
  uint32_t local_blocks{};

};

int report(const char* operation, int status) {
  if (status) std::fprintf(stderr, "TileLang Jetty Host: %s failed (%d)\n", operation, status);
  return status;
}
#define TRY(expr) do { int rc = (expr); if (rc) return report(#expr, rc); } while (0)

int setup(State& s, const HcclRootInfo& root) {
  TRY(HcclCommInitRootInfo(s.world, &root, s.rank, &s.comm));
  TRY(aclrtCreateStream(&s.stream));
  TRY(aclrtMalloc(&s.local, s.capacity, ACL_MEM_MALLOC_HUGE_ONLY));
  TRY(aclrtMemset(s.local, s.capacity, 0, s.capacity));
  CommMem mem{COMM_MEM_TYPE_DEVICE, s.local, s.capacity};
  TRY(HcclCommMemReg(s.comm, tag, &mem, &s.registration));
  return 0;
}

// Check local connectivity on every rank before entering HcclChannelAcquire.
int prepare(State& s, int outgoing, int incoming) {
  if (s.num_peers || outgoing < 0 || outgoing >= s.world || outgoing == s.rank ||
      incoming < 0 || incoming >= s.world || incoming == s.rank) return -1;
  uint32_t* ids{};
  uint32_t count{};
  TRY(HcclRankGraphGetLayers(s.comm, &ids, &count));
  if (!ids || !count) return report("empty rank graph", -1);
  const std::vector<uint32_t> layers(ids, ids + count);
  const uint32_t peers[] = {static_cast<uint32_t>(outgoing), static_cast<uint32_t>(incoming)};
  const uint32_t num_peers = outgoing == incoming ? 1 : 2;
  auto& desc = s.desc;
  TRY(HcclChannelDescInit(desc.data(), num_peers));
  for (uint32_t j = 0; j < num_peers; ++j) {
    bool found = false;
    for (auto layer : layers) {
      CommLink* links{};
      uint32_t link_count{};
      TRY(HcclRankGraphGetLinks(s.comm, layer, s.rank, peers[j], &links, &link_count));
      for (uint32_t i = 0; i < link_count; ++i) {
        if (links[i].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP) continue;
        desc[j].localEndpoint = links[i].srcEndpointDesc;
        desc[j].remoteEndpoint = links[i].dstEndpointDesc;
        found = true;
        break;
      }
      if (found) break;
    }
    if (!found) {
      std::fprintf(stderr, "TileLang Jetty Host: no UBC_CTP link from rank %d to %u\n", s.rank, peers[j]);
      return -1;
    }
    desc[j].remoteRank = peers[j];
    desc[j].channelProtocol = COMM_PROTOCOL_UBC_CTP;
    desc[j].notifyNum = 2;
    desc[j].memHandles = &s.registration;
    desc[j].memHandleNum = 1;
  }
  s.num_peers = num_peers;
  return 0;
}

int connect_channels(State& s) {
  if (!s.num_peers || s.outbound_peer >= 0) return -1;
  // The incoming endpoint is reciprocal. Only the outgoing channel is exposed to the SQ.
  std::array<ChannelHandle, 2> channels{};
  TRY(HcclChannelAcquire(s.comm, COMM_ENGINE_AIV, s.desc.data(), s.num_peers, channels.data()));
  s.outbound_peer = s.desc[0].remoteRank;
  CommMem* remote{};
  char** tags{};
  uint32_t count = 0;
  TRY(HcclChannelGetRemoteMems(s.comm, channels[0], &count, &remote, &tags));
  for (uint32_t i = 0; remote && tags && i < count; ++i) {
    if (tags[i] && !std::strcmp(tags[i], tag) && remote[i].addr &&
        remote[i].size == s.capacity && remote[i].type == COMM_MEM_TYPE_DEVICE) {
      s.remote = remote[i].addr;
      break;
    }
  }
  if (!s.remote) return report("matching remote registration not found", -1);
  const uint64_t handle = static_cast<uint64_t>(channels[0]);
  TRY(aclrtMalloc(&s.table, sizeof(handle), ACL_MEM_MALLOC_HUGE_ONLY));
  TRY(aclrtMemcpy(s.table, sizeof(handle), &handle, sizeof(handle), ACL_MEMCPY_HOST_TO_DEVICE));
  TRY(aclrtMalloc(&s.record, sizeof(Launch), ACL_MEM_MALLOC_HUGE_ONLY));
  return 0;
}

int release(State& s) {
  if (s.local_binary) { TRY(aclrtBinaryUnLoad(s.local_binary)); s.local_binary = nullptr; }
  if (s.binary) { TRY(aclrtBinaryUnLoad(s.binary)); s.binary = nullptr; }
  if (s.comm) { TRY(HcclCommDestroy(s.comm)); s.comm = nullptr; }
  if (s.record) { TRY(aclrtFree(s.record)); s.record = nullptr; }
  if (s.table) { TRY(aclrtFree(s.table)); s.table = nullptr; }
  if (s.local) { TRY(aclrtFree(s.local)); s.local = nullptr; }
  if (s.stream) { TRY(aclrtDestroyStream(s.stream)); s.stream = nullptr; }
  return 0;
}

int check_device(State& s) {
  int device{};
  TRY(aclrtGetDevice(&device));
  return device == s.device ? 0 : report("current device differs from context", -1);
}

bool in_range(const State& s, uint64_t offset, uint64_t bytes) {
  return bytes && offset <= s.capacity && bytes <= s.capacity - offset;
}

int write_record(const State& s, const uint64_t* offsets, const uint64_t* sizes,
                 size_t count, uint64_t* args) {
  if (!offsets || !sizes || !count || count > kMaxParams) return -1;
  Launch launch{reinterpret_cast<uint64_t>(s.table), s.rank, s.world, {}, s.outbound_peer};
  for (size_t i = 0; i < count; ++i) {
    if (offsets[i] % 64 || !in_range(s, offsets[i], sizes[i])) return -1;
    args[i] = reinterpret_cast<uint64_t>(s.local) + offsets[i];
    launch.windows[i] = {args[i], reinterpret_cast<uint64_t>(s.remote) + offsets[i], sizes[i]};
  }
  args[count] = reinterpret_cast<uint64_t>(s.record);
  return report("write launch record", aclrtMemcpy(s.record, sizeof(launch), &launch,
                                                 sizeof(launch), ACL_MEMCPY_HOST_TO_DEVICE));
}
} // namespace

extern "C" int tl_jetty_root(void* out, size_t size) {
  HcclRootInfo root{};
  if (!out || size != sizeof(root)) return -1;
  TRY(HcclGetRootInfo(&root));
  std::memcpy(out, &root, size);
  return 0;
}

extern "C" int tl_jetty_open_world(int rank, int world, const void* root, size_t size, size_t capacity, State** out) {
  if (!root || !out || (world != 2 && world != 4 && world != 8) || rank < 0 || rank >= world || size != sizeof(HcclRootInfo) || !capacity) return -1;
  *out = nullptr;
  int device{};
  TRY(aclrtGetDevice(&device));
  auto* s = new (std::nothrow) State{};
  if (!s) return -1;
  *out = s;
  s->rank = rank;
  s->world = world;
  s->device = device;
  s->capacity = capacity;
  HcclRootInfo copy{};
  std::memcpy(&copy, root, size);
  return setup(*s, copy);
}

extern "C" int tl_jetty_prepare_channels(State* s, int outgoing, int incoming) {
  TRY(check_device(*s));
  return prepare(*s, outgoing, incoming);
}

extern "C" int tl_jetty_connect_channels(State* s) {
  TRY(check_device(*s));
  return connect_channels(*s);
}

extern "C" int tl_jetty_sync(State* s, int timeout_ms) {
  TRY(check_device(*s));
  return report("aclrtSynchronizeStreamWithTimeout", aclrtSynchronizeStreamWithTimeout(s->stream, timeout_ms));
}

extern "C" int tl_jetty_close(State* s) {
  TRY(check_device(*s));
  TRY(release(*s));
  delete s;
  return 0;
}

extern "C" int tl_jetty_copy(State* s, uint64_t offset, void* host, size_t bytes, int upload) {
  TRY(check_device(*s));
  if (!host || !in_range(*s, offset, bytes)) return -1;
  void* dev = static_cast<char*>(s->local) + offset;
  return upload ? report("copy H2D", aclrtMemcpy(dev, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE))
                : report("copy D2H", aclrtMemcpy(host, bytes, dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

extern "C" int tl_jetty_load(State* s, const void* bin, size_t size, const char* name) {
  TRY(check_device(*s));
  if (!s->record || s->binary || !bin || !size || !name) return -1;
  TRY(aclrtBinaryLoadFromData(bin, size, nullptr, &s->binary));
  int rc = aclrtBinaryGetFunction(s->binary, name, &s->function);
  if (rc) {
    if (!aclrtBinaryUnLoad(s->binary)) s->binary = nullptr;
    return report("aclrtBinaryGetFunction", rc);
  }
  return 0;
}

extern "C" int tl_jetty_launch(State* s, const uint64_t* offsets, const uint64_t* sizes, size_t count) {
  TRY(check_device(*s));
  if (!s->function || s->remote_count) return -1;
  std::array<uint64_t, kMaxParams + 1> args{};
  TRY(write_record(*s, offsets, sizes, count, args.data()));
  return report("aclrtLaunchKernelWithHostArgs",
      aclrtLaunchKernelWithHostArgs(s->function, 1, s->stream, nullptr,
                                  args.data(), (count + 1) * sizeof(uint64_t), nullptr, 0));
}

// Bind two trusted device binaries to the same registered arena and owned stream.
extern "C" int tl_jetty_bind_pair(State* s, const uint64_t* offsets, const uint64_t* sizes,
    size_t count, const void* image, size_t size, const char* symbol, uint32_t blocks,
    const uint64_t* local_offsets, const uint64_t* local_sizes, size_t count_local) {
  TRY(check_device(*s));
  if (!s->function || s->remote_count || s->local_binary || !image || !size || !symbol ||
      !blocks || blocks > 64 || !count_local || count_local > kMaxParams ||
      !local_offsets || !local_sizes) return -1;
  const auto base = reinterpret_cast<uint64_t>(s->local);
  TRY(write_record(*s, offsets, sizes, count, s->bound_remote.data()));
  for (size_t i = 0; i < count_local; ++i) {
    if (local_offsets[i] % 64 || !in_range(*s, local_offsets[i], local_sizes[i])) return -1;
    s->bound_local[i] = base + local_offsets[i];
  }
  TRY(aclrtBinaryLoadFromData(image, size, nullptr, &s->local_binary));
  TRY(aclrtBinaryGetFunction(s->local_binary, symbol, &s->local_function));
  s->remote_count = count;
  s->local_count = count_local;
  s->local_blocks = blocks;
  return 0;
}
extern "C" int tl_jetty_launch_pair(State* s) {
  TRY(check_device(*s));
  if (!s->remote_count || !s->local_count || !s->local_function) return -1;
  TRY(aclrtLaunchKernelWithHostArgs(s->function, 1, s->stream, nullptr,
       s->bound_remote.data(), (s->remote_count+1)*sizeof(uint64_t), nullptr, 0));
  return report("launch local epilogue", aclrtLaunchKernelWithHostArgs(s->local_function,
       s->local_blocks, s->stream, nullptr, s->bound_local.data(),
       s->local_count*sizeof(uint64_t), nullptr, 0));
}
