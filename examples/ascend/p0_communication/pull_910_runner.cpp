// Two-rank, single-node CANN 9.1 AIV UB_MEM smoke and overlap A/B.
#include <acl/acl.h>
#include <hccl/hccl_comm.h>
#include <hccl/hccl.h>
#include <hccl/hccl_res.h>
#include <hccl/hccl_rank_graph.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <csignal>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int M = 2048, K = 128;
int N = 256, tile_rows = 256;
bool sweep = false, official_shape = false;
constexpr int official_k = 256;
constexpr size_t official_bytes = M * official_k * sizeof(uint16_t);
constexpr const char *official_variants[]{"pull_serial", "interleaved", "local_first",
                                         "native_serial", "native_local_first"};
constexpr const char *variants[]{"serial", "overlap", "prefetch", "comm", "local"};
constexpr int diagnostic_begin = 3, variant_count = 5;
constexpr size_t ITER = 24;
constexpr size_t kBytes = M * K * sizeof(float);

struct Window { uint64_t local, remote, bytes; };
struct Record { int32_t rank, world; Window windows[16]; };
static_assert(sizeof(Window) == 24 && sizeof(Record) == 392);

struct Shared {
  pthread_barrier_t barrier;
  HcclRootInfo root;
  int32_t physical[2];
  double elapsed[2][variant_count][ITER];
};
Shared *shared = nullptr;

void check(int rc, const char *what) {
  if (rc != 0)
    throw std::runtime_error(std::string(what) + ": " + std::to_string(rc));
}
#define CHECK(expr) check(static_cast<int>(expr), #expr)
void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}

void rendezvous() {
  const int rc = pthread_barrier_wait(&shared->barrier);
  require(rc == 0 || rc == PTHREAD_BARRIER_SERIAL_THREAD, "shared rank barrier failed");
}

struct Gm {
  void *ptr{};
  explicit Gm(size_t bytes) { CHECK(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY)); }
  ~Gm() { if (ptr) aclrtFree(ptr); }
  Gm(const Gm &) = delete;
};

struct Kernel {
  std::vector<char> image;
  aclrtBinHandle bin{};
  aclrtFuncHandle fn{};
  Kernel(const std::string &dir, const char *name) {
    std::ifstream in(dir + "/" + name + ".aibin", std::ios::binary);
    image.assign(std::istreambuf_iterator<char>(in), {});
    require(image.size() > 4 && image[0] == 0x7f && image[1] == 'E' &&
            image[2] == 'L' && image[3] == 'F', "missing executable aibin");
    CHECK(aclrtBinaryLoadFromData(image.data(), image.size(), nullptr, &bin));
    CHECK(aclrtBinaryGetFunction(bin, name, &fn));
  }
  ~Kernel() { if (bin) aclrtBinaryUnLoad(bin); }
  template <size_t n> void launch(aclrtStream s, std::array<void *, n> args) {
    CHECK(aclrtLaunchKernelWithHostArgs(fn, 1, s, nullptr, args.data(),
                                       sizeof(args), nullptr, 0));
  }
};

void h2d(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
}
void d2h(void *dst, const void *src, size_t bytes) {
  CHECK(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
}

void probe_copy(aclrtStream s, const std::string &dir, int rank, void *local, void *peer) {
  Kernel f(dir, "pull_copy_910_p0_kernel");
  Gm dst(256), rec(sizeof(Record));
  std::array<int32_t, 64> input, out;
  for (size_t i = 0; i < input.size(); ++i) input[i] = (rank + 1) * 10000 + i;
  out.fill(-91);
  h2d(local, input.data(), sizeof(input));
  h2d(dst.ptr, out.data(), sizeof(out));
  Record record{rank, 2, {}};
  record.windows[0] = {reinterpret_cast<uint64_t>(local), reinterpret_cast<uint64_t>(peer), 256};
  record.windows[1] = {reinterpret_cast<uint64_t>(dst.ptr), 0, 256};
  h2d(rec.ptr, &record, sizeof(record));
  rendezvous();
  f.launch(s, std::array<void *, 3>{local, dst.ptr, rec.ptr});
  CHECK(aclrtSynchronizeStreamWithTimeout(s, 10000));
  d2h(out.data(), dst.ptr, sizeof(out));
  for (int i = 0; i < 64; ++i) {
    const int want = (i >= 16 && i < 32) ? ((2 - rank) * 10000 + i - 8) : -91;
    require(out[i] == want, "remote copy payload or destination canary mismatch");
  }
  std::printf("rank=%d pull_copy exact 16 elements and all canaries PASS\n", rank);
  rendezvous();
}

float value(int rank, int row, int col, bool dense) {
  if (!dense) {
    if (col == 0) return rank + 1;
    if (col == 1) return row / tile_rows + 1;
    if (col == 2) return row % tile_rows + 1;
    return ((rank * 11 + row * 3 + col * 5) % 31 - 15) / 8.0f;
  }
  // Integer hash then dyadic values; the FP32 reference is exact here.
  uint32_t code = static_cast<uint32_t>(row) * 747796405u
                  + static_cast<uint32_t>(col) * 2891336453u
                  + static_cast<uint32_t>(rank) * 218347753u;
  code ^= code >> 16;
  return (static_cast<int>(code % 127) - 63) / 64.0f;
}

void bench(aclrtStream s, const std::string &dir, int rank, void *local, void *peer, bool profile) {
  const size_t inbox_bytes = 2 * tile_rows * K * sizeof(float);
  Gm inbox(inbox_bytes), out(2 * M * N * sizeof(float)),
      weight(N * K * sizeof(float)), rec(sizeof(Record));
  std::unique_ptr<Kernel> kernel[variant_count];
  const int checked_variants = sweep ? diagnostic_begin : 2;
  const int timed_variants = sweep ? variant_count : 2;
  if (sweep) {
    const std::string prefix = "ag_gemm_pull_910_m" + std::to_string(tile_rows) + "_n" + std::to_string(N) + "_";
    for (int v = 0; v < timed_variants; ++v)
      kernel[v] = std::make_unique<Kernel>(dir, (prefix + variants[v] + "_kernel").c_str());
  } else {
    kernel[0] = std::make_unique<Kernel>(dir, "ag_gemm_pull_910_serial_p0_kernel");
    kernel[1] = std::make_unique<Kernel>(dir, "ag_gemm_pull_910_p0_kernel");
  }
  Record record{rank, 2, {}};
  record.windows[0] = {reinterpret_cast<uint64_t>(local), reinterpret_cast<uint64_t>(peer), kBytes};
  record.windows[1] = {reinterpret_cast<uint64_t>(inbox.ptr), 0, inbox_bytes};
  h2d(rec.ptr, &record, sizeof(record));
  const std::array<void *, 5> args{local, inbox.ptr, out.ptr, weight.ptr, rec.ptr};

  std::vector<float> a(M * K), w(N * K), actual(2 * M * N), reference(2 * M * N);
  for (bool dense : {false, true}) {
    for (int m = 0; m < M; ++m)
      for (int k = 0; k < K; ++k)
        a[m * K + k] = value(rank, m, k, dense);
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < K; ++k)
        w[n * K + k] = dense ? value(rank, n + M, k, true) : float(k == n % K);
    h2d(local, a.data(), kBytes);
    h2d(weight.ptr, w.data(), w.size() * sizeof(float));
    for (int p = 0; p < 2; ++p)
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          float sum = 0;
          if (!dense) sum = value(p, m, n % K, false);
          else for (int k = 0; k < K; ++k)
            sum += value(p, m, k, true) * w[n * K + k];
          reference[(p * M + m) * N + n] = sum;
        }
    rendezvous();
    for (int v = 0; v < checked_variants; ++v) {
      std::fill(actual.begin(), actual.end(), std::numeric_limits<float>::quiet_NaN());
      h2d(out.ptr, actual.data(), actual.size() * sizeof(float));
      kernel[v]->launch(s, args);
      CHECK(aclrtSynchronizeStreamWithTimeout(s, 10000));
      d2h(actual.data(), out.ptr, actual.size() * sizeof(float));
      float error = 0;
      for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - reference[i]) > 1e-4f) {
          std::fprintf(stderr, "rank=%d variant=%d dense=%d index=%zu actual=%g expected=%g\n",
                       rank, v, dense, i, actual[i], reference[i]);
          throw std::runtime_error("AG+GEMM mismatch");
        }
        error = std::max(error, std::abs(actual[i] - reference[i]));
      }
      std::printf("rank=%d %s %s PASS n=%zu max_abs=%g\n",
                  rank, variants[v], dense ? "dense" : "fingerprint",
                  actual.size(), error);
    }
    // Keep the input immutable until both ranks finish reading it.
    rendezvous();
  }

  if (profile) {
    for (int v = 0; v < checked_variants; ++v) {
      rendezvous();
      kernel[v]->launch(s, args);
      CHECK(aclrtSynchronizeStreamWithTimeout(s, 10000));
    }
    rendezvous();
    return;
  }
  aclrtEvent start{}, end{};
  CHECK(aclrtCreateEventExWithFlag(&start, ACL_EVENT_TIME_LINE));
  CHECK(aclrtCreateEventExWithFlag(&end, ACL_EVENT_TIME_LINE));
  for (int i = -4; i < static_cast<int>(ITER); ++i) {
    for (int j = 0; j < timed_variants; ++j) {
      const int v = sweep ? ((i + 4 + j) % timed_variants) : j ^ ((i + 4) & 1);
      rendezvous();
      CHECK(aclrtRecordEvent(start, s));
      constexpr int batch = 8;
      for (int rep = 0; rep < batch; ++rep) {
        if (v == 3) kernel[v]->launch(s, std::array<void *, 3>{local, inbox.ptr, rec.ptr});
        else if (v == 4) kernel[v]->launch(s, std::array<void *, 4>{local, out.ptr, weight.ptr, rec.ptr});
        else kernel[v]->launch(s, args);
      }
      CHECK(aclrtRecordEvent(end, s));
      CHECK(aclrtSynchronizeStreamWithTimeout(s, 10000));
      float ms = 0;
      CHECK(aclrtEventElapsedTime(&ms, start, end));
      require(std::isfinite(ms) && ms > 0, "invalid ACL event timing");
      if (i >= 0) shared->elapsed[rank][v][i] = ms * 1000 / batch;
    }
  }
  CHECK(aclrtDestroyEvent(end));
  CHECK(aclrtDestroyEvent(start));
  rendezvous();
}

// Use the same dyadic inputs and FP16-output contract as the ACLNN comparison.
using Half = aclFloat16;
static_assert(sizeof(Half) == sizeof(uint16_t));
float official_a(int rank, int m, int k) {
  return ((13 * rank + 7 * m + 11 * k + m / 32) % 31 - 15) / 16.0f;
}
float official_b(int rank, int n, int k, bool dense) {
  if (!dense) return float(k == (n + rank * 17) % official_k);
  return ((17 * rank + 3 * n + 5 * k + n / 8) % 29 - 14) / 16.0f;
}

void bench_official_shape(aclrtStream s, const std::string &dir, int rank, void *local, void *peer) {
  Gm inbox(official_bytes), out(2 * M * N * sizeof(Half)),
      weight(N * official_k * sizeof(Half)), rec(sizeof(Record));
  std::unique_ptr<Kernel> kernels[variant_count];
  for (int v = 0; v < variant_count; ++v) {
    const std::string name = "ag_gemm_fp16_n" + std::to_string(N) + "_" + official_variants[v] + "_kernel";
    kernels[v] = std::make_unique<Kernel>(dir, name.c_str());
  }
  Record record{rank, 2, {}};
  record.windows[1] = {reinterpret_cast<uint64_t>(local), reinterpret_cast<uint64_t>(peer), official_bytes};
  record.windows[3] = {reinterpret_cast<uint64_t>(inbox.ptr), 0, official_bytes};
  h2d(rec.ptr, &record, sizeof(record));
  // A/A_wire and Inbox/Inbox_wire share the exact allocation and storage bytes.
  const std::array<void *, 7> args{local, local, inbox.ptr, inbox.ptr, out.ptr, weight.ptr, rec.ptr};
  std::vector<Half> a(M * official_k), b(N * official_k), reference(2 * M * N), actual(2 * M * N);
  for (int m = 0; m < M; ++m)
    for (int k = 0; k < official_k; ++k) a[m * official_k + k] = aclFloatToFloat16(official_a(rank, m, k));
  h2d(local, a.data(), official_bytes);
  for (bool dense : {false, true}) {
    for (int n = 0; n < N; ++n)
      for (int k = 0; k < official_k; ++k) b[n * official_k + k] = aclFloatToFloat16(official_b(rank, n, k, dense));
    h2d(weight.ptr, b.data(), b.size() * sizeof(Half));
    for (int p = 0; p < 2; ++p)
      for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
          float acc = 0;
          if (dense) {
            for (int k = 0; k < official_k; ++k) acc += official_a(p, m, k) * official_b(rank, n, k, true);
          } else {
            acc = official_a(p, m, (n + rank * 17) % official_k);
          }
          reference[(p * M + m) * N + n] = aclFloatToFloat16(acc);
        }
    for (int v = 0; v < variant_count; ++v) {
      // Check all outputs, including untouched rows or stale tiles.
      std::fill(actual.begin(), actual.end(), static_cast<Half>(0x7e00));
      h2d(out.ptr, actual.data(), actual.size() * sizeof(Half));
      rendezvous();
      kernels[v]->launch(s, args);
      CHECK(aclrtSynchronizeStreamWithTimeout(s, 10000));
      d2h(actual.data(), out.ptr, actual.size() * sizeof(Half));
      for (size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != reference[i] && ((actual[i] | reference[i]) & 0x7fff) != 0) {
          std::fprintf(stderr, "rank=%d variant=%s index=%zu actual=%g expected=%g\n",
                       rank, official_variants[v], i, double(aclFloat16ToFloat(actual[i])), double(aclFloat16ToFloat(reference[i])));
          throw std::runtime_error("matched FP16 AG+GEMM mismatch");
        }
      }
      std::printf("rank=%d %s %s PASS n=%zu max_abs=0\n",
                  rank, official_variants[v], dense ? "dense" : "fingerprint", actual.size());
    }
  }

  aclrtEvent start{}, end{};
  CHECK(aclrtCreateEventExWithFlag(&start, ACL_EVENT_TIME_LINE));
  CHECK(aclrtCreateEventExWithFlag(&end, ACL_EVENT_TIME_LINE));
  for (int i = -4; i < static_cast<int>(ITER); ++i) {
    for (int j = 0; j < variant_count; ++j) {
      const int round = i + 4;
      const int position = (round / variant_count) % 2 == 0 ? j : variant_count - 1 - j;
      const int v = (round + position) % variant_count;
      rendezvous();
      CHECK(aclrtRecordEvent(start, s));
      constexpr int batch = 8;
      for (int rep = 0; rep < batch; ++rep) kernels[v]->launch(s, args);
      CHECK(aclrtRecordEvent(end, s));
      CHECK(aclrtSynchronizeStreamWithTimeout(s, 10000));
      float ms = 0;
      CHECK(aclrtEventElapsedTime(&ms, start, end));
      require(std::isfinite(ms) && ms > 0, "invalid ACL event timing");
      if (i >= 0) shared->elapsed[rank][v][i] = ms * 1000 / batch;
    }
  }
  CHECK(aclrtDestroyEvent(end));
  CHECK(aclrtDestroyEvent(start));
  rendezvous();
}

void run_rank(int rank, int device, const std::string &dir, const std::string &mode) {
  try {
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(device));
    CHECK(aclrtGetPhyDevIdByUserDevId(device, &shared->physical[rank]));
    rendezvous();
    require(shared->physical[0] != shared->physical[1], "two ranks resolved to the same physical device");
    std::printf("rank=%d user_device=%d physical_device=%d\n", rank, device, shared->physical[rank]);
    if (rank == 0) CHECK(HcclGetRootInfo(&shared->root));
    rendezvous();

    HcclComm comm{};
    CHECK(HcclCommInitRootInfo(2, &shared->root, rank, &comm));
    if (mode == "collective") {
      aclrtStream stream{};
      CHECK(aclrtCreateStream(&stream));
      {
        const int32_t input = rank + 1;
        int32_t result = 0;
        Gm send(sizeof(input)), recv(sizeof(result));
        h2d(send.ptr, &input, sizeof(input));
        rendezvous();
        CHECK(HcclAllReduce(send.ptr, recv.ptr, 1, HCCL_DATA_TYPE_INT32,
                            HCCL_REDUCE_SUM, comm, stream));
        CHECK(aclrtSynchronizeStreamWithTimeout(stream, 10000));
        d2h(&result, recv.ptr, sizeof(result));
        require(result == 3, "HCCL AllReduce baseline mismatch");
        std::printf("rank=%d HCCL AllReduce expected=3 actual=%d PASS\n", rank, result);
      }
      rendezvous();
      CHECK(aclrtDestroyStream(stream));
      CHECK(HcclCommDestroy(comm));
      CHECK(aclFinalize());
      return;
    }
    HcclChannelDesc d{};
    CHECK(HcclChannelDescInit(&d, 1));
    d.remoteRank = 1 - rank;
    d.channelProtocol = COMM_PROTOCOL_UB_MEM;
    uint32_t *layer_data{}, layer_count{};
    CHECK(HcclRankGraphGetLayers(comm, &layer_data, &layer_count));
    require(layer_data && layer_count > 0, "empty HCCL topology");
    const std::vector<uint32_t> layers(layer_data, layer_data + layer_count);
    bool selected = false;
    for (uint32_t layer : layers) {
      CommLink *links{};
      uint32_t count{};
      CHECK(HcclRankGraphGetLinks(comm, layer, rank, 1 - rank, &links, &count));
      require(links || count == 0, "invalid HCCL topology");
      for (uint32_t i = 0; i < count; ++i) {
        const auto &link = links[i];
        std::printf("rank=%d layer=%u link=%u protocol=%d endpoint_protocol=%d/%d\n",
                    rank, layer, i, link.linkAttr.linkProtocol,
                    link.srcEndpointDesc.protocol, link.dstEndpointDesc.protocol);
        if (!selected && link.linkAttr.linkProtocol == COMM_PROTOCOL_UB_MEM) {
          d.localEndpoint = link.srcEndpointDesc;
          d.remoteEndpoint = link.dstEndpointDesc;
          selected = true;
        }
      }
      if (selected) break;
    }
    require(selected, "no UB_MEM peer link in HCCL rank graph");
    ChannelHandle channel{};
    CHECK(HcclChannelAcquire(comm, COMM_ENGINE_AIV, &d, 1, &channel));
    void *local{}, *peer{};
    uint64_t local_bytes{}, peer_bytes{};
    CHECK(HcclGetHcclBuffer(comm, &local, &local_bytes));
    CHECK(HcclChannelGetHcclBuffer(comm, channel, &peer, &peer_bytes));
    const auto required_bytes = official_shape ? official_bytes : kBytes;
    require(local && peer && local_bytes >= required_bytes && peer_bytes >= required_bytes,
            "invalid or undersized HCCL buffers");
    std::printf("rank=%d UB_MEM local_bytes=%lu remote_bytes=%lu\n",
                rank, static_cast<unsigned long>(local_bytes), static_cast<unsigned long>(peer_bytes));
    aclrtStream stream{};
    CHECK(aclrtCreateStream(&stream));
    probe_copy(stream, dir, rank, local, peer);
    if (official_shape) bench_official_shape(stream, dir, rank, local, peer);
    else if (mode != "copy") bench(stream, dir, rank, local, peer, mode == "profile");
    rendezvous();
    CHECK(aclrtDestroyStream(stream));
    CHECK(HcclCommDestroy(comm));
    CHECK(aclFinalize());
  } catch (const std::exception &e) {
    std::fprintf(stderr, "rank %d: %s\n", rank, e.what());
    std::fflush(nullptr);
    std::_Exit(1);  // Do not leave a peer stuck on the host barrier.
  }
}
}  // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  try {
    require(argc >= 5, "usage: pull_910_runner <aibin-dir> <user-id0> <user-id1> <collective|copy|bench|profile|sweep|official_shape> [tile_rows] [N]");
    sweep = std::string(argv[4]) == "sweep";
    official_shape = std::string(argv[4]) == "official_shape";
    require(argc == (sweep ? 7 : official_shape ? 6 : 5),
            "sweep needs tile_rows and N; official_shape needs N");
    if (official_shape) {
      N = std::stoi(argv[5]);
      require(N == 128 || N == 256, "unsupported matched FP16 shape");
      std::printf("official_shape rank_M=%d K=%d N=%d dtype=FP16 blockDim=1\n", M, official_k, N);
    }
    if (sweep) {
      tile_rows = std::stoi(argv[5]);
      N = std::stoi(argv[6]);
      constexpr int supported_cols[]{16, 32, 64, 128, 192, 256, 384, 512};
      require((tile_rows == 64 || tile_rows == 128 || tile_rows == 256) &&
              std::find(std::begin(supported_cols), std::end(supported_cols), N) != std::end(supported_cols) &&
              tile_rows * N <= 65536, "unsupported sweep shape");
      std::printf("sweep M=%d K=%d N=%d tile_rows=%d tiles=%d bytes_per_Get=%zu\n",
                  M, K, N, tile_rows, M / tile_rows, tile_rows * K * sizeof(float));
    }
    const int device0 = std::stoi(argv[2]), device1 = std::stoi(argv[3]);
    const std::string dir = argv[1], mode = argv[4];
    require(device0 >= 0 && device1 >= 0 && device0 != device1, "need distinct explicit device IDs");
    require(mode == "collective" || mode == "copy" || mode == "bench" || mode == "profile" || sweep || official_shape, "invalid run mode");
    // Independent rank processes own independent device mappings. Fork before
    // aclInit; the parent owns no device runtime state.
    void *memory = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    require(memory != MAP_FAILED, "cannot allocate shared rank state");
    shared = new (memory) Shared{};
    pthread_barrierattr_t attr{};
    CHECK(pthread_barrierattr_init(&attr));
    CHECK(pthread_barrierattr_setpshared(&attr, PTHREAD_PROCESS_SHARED));
    CHECK(pthread_barrier_init(&shared->barrier, &attr, 2));
    CHECK(pthread_barrierattr_destroy(&attr));
    pid_t pids[2]{};
    for (int rank = 0; rank < 2; ++rank) {
      pids[rank] = fork();
      if (pids[rank] == 0) {
        run_rank(rank, rank ? device1 : device0, dir, mode);
        std::fflush(nullptr);
        std::_Exit(0);
      }
      if (pids[rank] < 0) {
        if (rank == 1) { kill(pids[0], SIGTERM); waitpid(pids[0], nullptr, 0); }
        throw std::runtime_error("cannot start rank process");
      }
    }
    for (int remaining = 2; remaining; --remaining) {
      int status = 0;
      pid_t ended;
      do { ended = waitpid(-1, &status, 0); } while (ended < 0 && errno == EINTR);
      require(ended > 0, "cannot reap rank child");
      if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (remaining == 2) {
          const pid_t peer = ended == pids[0] ? pids[1] : pids[0];
          kill(peer, SIGTERM);
          while (waitpid(peer, nullptr, 0) < 0 && errno == EINTR) {}
        }
        return 1;
      }
    }
    if (mode == "bench" || sweep || official_shape) {
      const int n = sweep || official_shape ? variant_count : 2;
      const auto *names = official_shape ? official_variants : variants;
      std::array<double, ITER> times[variant_count];
      for (size_t i = 0; i < ITER; ++i) {
        std::printf("paired round=%zu", i);
        for (int v = 0; v < n; ++v) {
          times[v][i] = std::max(shared->elapsed[0][v][i], shared->elapsed[1][v][i]);
          std::printf(" %s_us=%.3f", names[v], times[v][i]);
        }
        std::printf("\n");
      }
      double medians[variant_count]{};
      for (int v = 0; v < n; ++v) {
        auto &t = times[v];
        std::sort(t.begin(), t.end());
        medians[v] = (t[ITER / 2 - 1] + t[ITER / 2]) / 2;
      }
      const double serial = medians[0], overlap = medians[1];
      if (official_shape) {
        std::printf("official_shape p50 us: pull_serial %.3f interleaved %.3f local_first %.3f "
                    "native_serial %.3f native_local_first %.3f\n",
                    medians[0], medians[1], medians[2], medians[3], medians[4]);
      } else if (sweep) {
        std::printf("sweep p50 us: serial %.3f overlap %.3f prefetch %.3f comm %.3f local %.3f; isolated comm/local %.4f\n",
                    serial, overlap, medians[2], medians[3], medians[4], medians[3] / medians[4]);
      }
      if (!official_shape) std::printf("max-rank p50: serial %.3f us, overlap %.3f us; ratio %.4fx\n",
                  serial, overlap, serial / overlap);
    }
    CHECK(pthread_barrier_destroy(&shared->barrier));
    CHECK(munmap(shared, sizeof(Shared)));
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
