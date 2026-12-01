// Single-host runner for ag_gemm_mesh.py. Device list order is mesh rank order.
#include <acl/acl.h>
#include <hccl/hccl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>

#include "tl_templates/ascend/distributed_mesh_record.h"

#include <algorithm>
#include <array>
#include <barrier>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using tl::dist_p0_mesh::Launch;
constexpr int R = 4, Blocks = 32, M = Blocks * 64, K = 128, N = 128;
constexpr size_t InputBytes = M * K * sizeof(float);
constexpr float Canary = -98765.f;
constexpr size_t Pad = 32;

void require(bool cond, const char *msg) {
  if (!cond) throw std::runtime_error(msg);
}
void check(int status, const char *msg) {
  if (status != 0) throw std::runtime_error(std::string(msg) + ": " + std::to_string(status));
}
#define CHECK(expr) check(static_cast<int>(expr), #expr)

struct Gm {
  void *ptr{};
  explicit Gm(size_t bytes) { CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY)); }
  ~Gm() { aclrtFree(ptr); }
  Gm(const Gm &) = delete;
};
void h2d(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
void d2h(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}
struct Kernel {
  aclrtBinHandle bin{};
  aclrtFuncHandle fn{};
  Kernel(const std::string &dir, const char *name) {
    std::ifstream in(dir + "/" + name + ".aibin", std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), {}};
    require(bytes.size() >= 64 && bytes[0] == 0x7f && bytes[1] == 'E' &&
            bytes[2] == 'L' && bytes[3] == 'F' && bytes[16] == 2 && bytes[17] == 0,
            "missing executable AIBIN");
    CHECK(aclrtBinaryLoadFromData(bytes.data(), bytes.size(), nullptr, &bin));
    CHECK(aclrtBinaryGetFunction(bin, name, &fn));
  }
  ~Kernel() { if (bin) aclrtBinaryUnLoad(bin); }
  template<size_t S> void launch(aclrtStream stream, int blocks, std::array<void *, S> args) {
    CHECK(aclrtLaunchKernelWithHostArgs(fn, blocks, stream, nullptr, args.data(), sizeof(args), nullptr, 0));
    CHECK(aclrtSynchronizeStreamWithTimeout(stream, 10000));
  }
};

Launch source_windows(HcclComm comm, int rank) {
  Launch launch{};
  launch.rank = rank;
  launch.world = R;
  auto &window = launch.windows[0];
  void *local{};
  CHECK(HcclGetHcclBuffer(comm, &local, &window.bytes));
  require(local && window.bytes >= InputBytes, "invalid local HCCL buffer");
  window.local = reinterpret_cast<uint64_t>(local);

  uint32_t *layers{}, layer_count{};
  CHECK(HcclRankGraphGetLayers(comm, &layers, &layer_count));
  require(layers && layer_count, "empty HCCL rank graph");
  const std::vector<uint32_t> graph(layers, layers + layer_count);
  std::array<HcclChannelDesc, R - 1> desc{};
  std::array<ChannelHandle, R - 1> channels{};
  CHECK(HcclChannelDescInit(desc.data(), desc.size()));
  for (int i = 0; i < R - 1; ++i) {
    const int peer = (rank + i + 1) % R;
    auto &d = desc[i];
    d.remoteRank = peer;
    d.channelProtocol = COMM_PROTOCOL_UB_MEM;
    bool found = false;
    for (uint32_t layer : graph) {
      CommLink *links{};
      uint32_t count{};
      CHECK(HcclRankGraphGetLinks(comm, layer, rank, peer, &links, &count));
      require(links || !count, "invalid HCCL rank graph links");
      for (uint32_t j = 0; j < count; ++j) {
        if (links[j].linkAttr.linkProtocol != COMM_PROTOCOL_UB_MEM) continue;
        d.localEndpoint = links[j].srcEndpointDesc;
        d.remoteEndpoint = links[j].dstEndpointDesc;
        found = true;
        break;
      }
      if (found) break;
    }
    if (!found) throw std::runtime_error("no UB_MEM link to peer " + std::to_string(peer));
  }
  CHECK(HcclChannelAcquire(comm, COMM_ENGINE_AIV, desc.data(), desc.size(), channels.data()));
  for (int i = 0; i < R - 1; ++i) {
    void *ptr{};
    uint64_t bytes{};
    CHECK(HcclChannelGetHcclBuffer(comm, channels[i], &ptr, &bytes));
    const int peer = static_cast<int>(desc[i].remoteRank);
    require(ptr && bytes >= InputBytes, "invalid peer HCCL buffer");
    window.peer[peer] = reinterpret_cast<uint64_t>(ptr);
    window.bytes = std::min(window.bytes, bytes);
  }
  return launch;
}

template <typename T, typename Fill>
auto local_peer_windows(Launch &launch, size_t count, Fill fill) {
  std::array<std::unique_ptr<Gm>, R> backing{};
  auto &window = launch.windows[0];
  window.bytes = count * sizeof(T);
  std::vector<T> data(count);
  for (int rank = 0; rank < R; ++rank) {
    backing[rank] = std::make_unique<Gm>(window.bytes);
    if (rank == launch.rank) {
      window.local = reinterpret_cast<uint64_t>(backing[rank]->ptr);
    } else {
      fill(data.data(), rank);
      h2d(backing[rank]->ptr, data.data(), window.bytes);
      window.peer[rank] = reinterpret_cast<uint64_t>(backing[rank]->ptr);
    }
  }
  return backing;
}

void copy_probe(aclrtStream stream, const std::string &dir, Launch launch, std::barrier<> &barrier,
                bool local_only = false) {
  const int rank = launch.rank;
  const int transpose = rank % 2 * 2 + rank / 2;
  const int peer = (transpose + 2) % R;
  constexpr int S = Blocks * 8;
  constexpr size_t Bytes = S * sizeof(int32_t);
  constexpr int32_t Sentinel = -4321;
  std::array<int32_t, S> input{};
  std::array<int32_t, S + Pad> output{};
  output.fill(Sentinel);
  const auto fill = [](int32_t *data, int src) {
    for (int i = 0; i < S; ++i) data[i] = 100000 * (src + 1) + i;
  };
  std::array<std::unique_ptr<Gm>, R> backing{};
  if (local_only) backing = local_peer_windows<int32_t>(launch, S, fill);
  fill(input.data(), rank);
  auto *local = reinterpret_cast<void *>(launch.windows[0].local);
  Gm out(sizeof(output)), record(sizeof(launch));
  h2d(local, input.data(), Bytes);
  h2d(out.ptr, output.data(), sizeof(output));
  launch.windows[1] = {reinterpret_cast<uint64_t>(out.ptr), Bytes, {}};
  h2d(record.ptr, &launch, sizeof(launch));
  Kernel kernel(dir, "mesh_copy_kernel");
  barrier.arrive_and_wait();
  kernel.launch(stream, Blocks, std::array<void *, 3>{local, out.ptr, record.ptr});
  d2h(output.data(), out.ptr, sizeof(output));
  for (int i = 0; i < S; ++i) require(output[i] == 100000 * (peer + 1) + i, "mesh copy payload mismatch");
  for (size_t i = S; i < output.size(); ++i) require(output[i] == Sentinel, "mesh copy canary overwritten");
  std::printf("rank=%d mesh copy PASS (32 blocks, peer=%d)\n", rank, peer);
  barrier.arrive_and_wait(); // Keep every source intact until all remote reads finish.
}

// Small integers are exactly representable in FP32 and HF32, including the
// dot-product sums. Use rank- and row-varying, nonconstant dense inputs.
float a_value(int rank, int row, int col) {
  const uint32_t x = static_cast<uint32_t>((rank * M + row) * K + col) ^ 0x1234u;
  return static_cast<float>(static_cast<int>(((x * 0x9e3779b9u) >> 16) % 17) - 8);
}
float w_value(int rank, int col, int k) {
  const uint32_t x = static_cast<uint32_t>((rank * N + col) * K + k) ^ 0x5678u;
  return static_cast<float>(static_cast<int>(((x * 0x85ebca6bu) >> 18) % 11) - 5);
}

void ag_gemm(aclrtStream stream, const std::string &dir, Launch launch, std::barrier<> &barrier,
             int blocks, bool local_only = false) {
  const int rank = launch.rank;
  const size_t InboxBytes = (R - 1) * InputBytes;
  constexpr size_t S = R * M * N;
  std::vector<float> input(M * K), weights(N * K), output(S + Pad, Canary);
  const auto fill = [](float *data, int src) {
    for (int r = 0; r < M; ++r)
      for (int k = 0; k < K; ++k) data[r * K + k] = a_value(src, r, k);
  };
  std::array<std::unique_ptr<Gm>, R> backing{};
  if (local_only) backing = local_peer_windows<float>(launch, M * K, fill);
  fill(input.data(), rank);
  for (int c = 0; c < N; ++c)
    for (int k = 0; k < K; ++k) weights[c * K + k] = w_value(rank, c, k);
  Gm w(weights.size() * sizeof(float)), inbox(InboxBytes), out(output.size() * sizeof(float)), record(sizeof(launch));
  void *local = reinterpret_cast<void *>(launch.windows[0].local);
  h2d(local, input.data(), InputBytes);
  h2d(w.ptr, weights.data(), weights.size() * sizeof(float));
  h2d(out.ptr, output.data(), output.size() * sizeof(float));
  launch.windows[1] = {reinterpret_cast<uint64_t>(inbox.ptr), InboxBytes, {}};
  h2d(record.ptr, &launch, sizeof(launch));
  Kernel kernel(dir, blocks == Blocks ? "ag_gemm_mesh_kernel" : "ag_gemm_mesh_28_kernel");
  barrier.arrive_and_wait();
  kernel.launch(stream, blocks, std::array<void *, 5>{local, inbox.ptr, out.ptr, w.ptr, record.ptr});
  d2h(output.data(), out.ptr, output.size() * sizeof(float));
  for (int src = 0; src < R; ++src)
    for (int r = 0; r < M; ++r)
      for (int c = 0; c < N; ++c) {
        float want = 0;
        for (int k = 0; k < K; ++k) want += a_value(src, r, k) * weights[c * K + k];
        const float got = output[(src * M + r) * N + c];
        if (got != want) {
          std::fprintf(stderr, "rank=%d source=%d block=%d row=%d col=%d got=%g want=%g\n",
                       rank, src, r / 64, r, c, got, want);
          throw std::runtime_error("AllGather + GEMM mismatch");
        }
      }
  for (size_t i = S; i < output.size(); ++i) require(output[i] == Canary, "GEMM canary overwritten");
  std::printf("rank=%d AllGather + GEMM PASS (%zu exact FP32 elements, %d mixed blocks, 32 logical tiles per shard)\n", rank, S, blocks);
  barrier.arrive_and_wait();
}
int check_capacity(int device, int rank, bool mixed) {
  int64_t cube{}, vector{};
  CHECK(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cube));
  CHECK(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vector));
  std::printf("rank=%d capacity: AIC=%lld AIV=%lld\n", rank,
              static_cast<long long>(cube), static_cast<long long>(vector));
  require(vector >= Blocks, "device cannot launch the 32-block AIV probe");
  if (!mixed || (cube >= Blocks && vector >= 2 * Blocks)) return Blocks;
  require(cube >= 28 && vector >= 56, "device cannot launch the 28-block mixed kernel");
  return 28;
}

void local_probe(const std::string &dir, int device) {
  CHECK(aclInit(nullptr));
  CHECK(aclrtSetDevice(device));
  const int blocks = check_capacity(device, 0, true);
  aclrtStream stream{};
  CHECK(aclrtCreateStream(&stream));
  std::barrier barrier(1);
  std::puts("Single-device diagnostic: all peer windows are local GM; no HCCL or inter-device transfer");
  for (int rank = 0; rank < R; ++rank) {
    Launch launch{};
    launch.rank = rank;
    launch.world = R;
    copy_probe(stream, dir, launch, barrier, true);
    ag_gemm(stream, dir, launch, barrier, blocks, true);
  }
  CHECK(aclrtDestroyStream(stream));
  CHECK(aclFinalize());
}
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    if (argc == 4 && std::string(argv[3]) == "local") {
      local_probe(argv[1], std::stoi(argv[2]));
      return 0;
    }
    require(argc == 7, "usage: ag_gemm_mesh_runner <artifact-dir> <dev0> <dev1> <dev2> <dev3> <collective|copy|gemm|gemm28>");
    const std::string dir = argv[1], mode = argv[6];
    const bool run_gemm = mode == "gemm" || mode == "gemm28";
    require(mode == "collective" || mode == "copy" || run_gemm, "invalid mode");
    std::array<int32_t, R> devices{}, physical{};
    std::array<HcclComm, R> comms{};
    CHECK(aclInit(nullptr));
    for (int r = 0; r < R; ++r) {
      devices[r] = std::stoi(argv[r + 2]);
      require(devices[r] >= 0, "negative device ID");
      CHECK(aclrtGetPhyDevIdByUserDevId(devices[r], &physical[r]));
      require(std::find(physical.begin(), physical.begin() + r, physical[r]) == physical.begin() + r,
              "duplicate physical device");
      std::printf("rank=%d device=%d physical=%d\n", r, devices[r], physical[r]);
    }
    // CANN 9.1 refreshes the calling thread's device before InitAll.
    CHECK(aclrtSetDevice(devices[0]));
    CHECK(HcclCommInitAll(R, devices.data(), comms.data()));
    std::puts("4-rank HCCL InitAll PASS");
    std::barrier barrier(R);
    std::array<std::thread, R> workers;
    std::array<int, R> block_limits{};
    for (int rank = 0; rank < R; ++rank) workers[rank] = std::thread([&, rank] {
      try {
        CHECK(aclrtSetDevice(devices[rank]));
        int blocks = Blocks;
        if (mode != "collective") {
          block_limits[rank] = check_capacity(devices[rank], rank, run_gemm);
          barrier.arrive_and_wait();
          blocks = mode == "gemm28" ? 28 : *std::min_element(block_limits.begin(), block_limits.end());
        }
        uint32_t actual_rank{}, actual_size{};
        CHECK(HcclGetRankId(comms[rank], &actual_rank));
        CHECK(HcclGetRankSize(comms[rank], &actual_size));
        require(actual_rank == static_cast<uint32_t>(rank) && actual_size == R, "communicator rank order disagrees with mesh");
        aclrtStream stream{};
        CHECK(aclrtCreateStream(&stream));
        if (mode == "collective") {
          const int32_t value = rank + 1;
          int32_t result = 0;
          Gm in(sizeof(value)), out(sizeof(result));
          h2d(in.ptr, &value, sizeof(value));
          barrier.arrive_and_wait();
          CHECK(HcclAllReduce(in.ptr, out.ptr, 1, HCCL_DATA_TYPE_INT32, HCCL_REDUCE_SUM, comms[rank], stream));
          CHECK(aclrtSynchronizeStreamWithTimeout(stream, 10000));
          d2h(&result, out.ptr, sizeof(result));
          require(result == 10, "baseline allreduce mismatch");
          std::printf("rank=%d HCCL AllReduce PASS\n", rank);
          barrier.arrive_and_wait();
        } else {
          auto launch = source_windows(comms[rank], rank);
          std::printf("rank=%d UB_MEM windows ready for all peers\n", rank);
          copy_probe(stream, dir, launch, barrier);
          if (run_gemm) ag_gemm(stream, dir, launch, barrier, blocks);
        }
        CHECK(aclrtDestroyStream(stream));
      } catch (const std::exception &e) {
        std::fprintf(stderr, "rank=%d: %s\n", rank, e.what());
        std::fflush(nullptr);
        std::_Exit(1);
      }
    });
    for (auto &w : workers) w.join();
    for (int rank = 0; rank < R; ++rank) {
      CHECK(aclrtSetDevice(devices[rank]));
      CHECK(HcclCommDestroy(comms[rank]));
    }
    CHECK(aclFinalize());
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
