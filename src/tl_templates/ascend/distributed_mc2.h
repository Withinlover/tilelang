#pragma once

#include <adv_api/hccl/hccl.h>
#include <adv_api/kernel_tiling.h>
#include "dcache_bypass.h"
#include "distributed_mesh_record.h"
#include "kernel_operator.h"

namespace tl::dist_v3 {

// Borrowed from the framework for the duration of the launch. The tiling
// record is one Mc2InitTiling followed by a Mc2CcTiling for each prepare.
struct Launch {
  uint64_t context;
  uint64_t init_tiling;
  uint64_t gm[16];
  ::tl::dist_mesh::Launch mesh;
};
static_assert(sizeof(::tl::dist_mesh::Launch) == 2312);
static_assert(sizeof(Launch) == 2456);

struct Region {
  uint32_t index;
  uint32_t width;
  uint64_t offset;
  uint64_t count;
};

struct Remote {
  Region region;
  int32_t peer;
};

struct GatherLayout {
  uint32_t ranks;
  uint64_t count;
  uint64_t stride;
  uint64_t repeat;
};

class Context {
public:
  __aicore__ explicit Context(__gm__ const Launch* launch, int world = 0)
      : launch_(launch), active_(AscendC::GetBlockIdx() == 0) {
    Require(world == 0 || (launch_->mesh.world != 0 && launch_->mesh.world == world));
    // Only block 0 holds the HCCL handle and drives the collective.
    if (!active_)
      return;
    Require(launch_->context != 0 && launch_->init_tiling != 0);
    // InitV2 consumes scalar-local tiling.
    auto gm = reinterpret_cast<__gm__ const uint64_t*>(launch_->init_tiling);
    Require(launch_->init_tiling % sizeof(uint64_t) == 0);
    for (size_t i = 0; i < kTilingWords; ++i)
      tiling_[i] = gm[i];
    hccl_.InitV2(reinterpret_cast<GM_ADDR>(launch_->context), tiling_);
    Require(hccl_.GetRankDim() == TL_MC2_WORLD);
  }

  __aicore__ int Rank() {
    // The mesh Launch record carries the communicator rank to every block, so
    // auxiliary AIV traffic on non-zero blocks addresses the same peer table.
    return launch_->mesh.world ? launch_->mesh.rank : (active_ ? hccl_.GetRankId() : 0);
  }
  __aicore__ int WorldSize() const {
    return launch_->mesh.world ? launch_->mesh.world : TL_MC2_WORLD;
  }

  template <bool commit = false>
  __aicore__ int32_t AllGather(Region x, Region y, AscendC::HcclDataType dtype, GatherLayout layout) {
    if (!active_)
      return 0;
    Require(issued_ < kMaxRequests);
    CheckLayout(x.count, y.count, layout);
    if constexpr (commit)
      AscendC::PipeBarrier<PIPE_ALL>();
    SelectTiling();
    const auto k = static_cast<uint8_t>(layout.repeat);
    return Track(hccl_.template AllGather<commit>(Address(x), Address(y), layout.count, dtype, layout.stride, k), k,
                 commit ? k : 0);
  }

  __aicore__ int32_t AllReduce(Region x, Region y, AscendC::HcclDataType dtype, AscendC::HcclReduceOp op, uint8_t k) {
    if (!active_)
      return 0;
    SelectTiling();
    return Track(hccl_.template AllReduce<false>(Address(x), Address(y), x.count / k, dtype, op, k), k);
  }

  __aicore__ int32_t ReduceScatter(Region x, Region y, AscendC::HcclDataType dtype, AscendC::HcclReduceOp op, uint8_t k) {
    if (!active_)
      return 0;
    SelectTiling();
    return Track(hccl_.template ReduceScatter<false>(Address(x), Address(y), y.count / k, dtype, op, y.count, k), k);
  }

  __aicore__ int32_t AllToAll(Region x, Region y, AscendC::HcclDataType dtype, uint64_t count, uint8_t k) {
    if (!active_)
      return 0;
    SelectTiling();
    return Track(hccl_.template AlltoAll<false>(Address(x), Address(y), count, dtype, count * k, k), k);
  }

  __aicore__ int32_t AllToAllV(Region x, Region y, AscendC::HcclDataType dtype, Region sc, Region sd, Region rc, Region rd, uint8_t k) {
    if (!active_)
      return 0;
    SelectTiling();
    // AlltoAllV takes scalar-local arrays, unlike AlltoAllvWrite's GM_ADDR.
    uint64_t sends[TL_MC2_WORLD], from[TL_MC2_WORLD], receives[TL_MC2_WORLD], to[TL_MC2_WORLD];
    for (int i = 0; i < TL_MC2_WORLD; ++i) {
      sends[i] = Entry(sc, i);
      from[i] = Entry(sd, i);
      receives[i] = Entry(rc, i);
      to[i] = Entry(rd, i);
      Require(from[i] <= x.count && sends[i] <= (x.count - from[i]) / k);
      Require(to[i] <= y.count && receives[i] <= (y.count - to[i]) / k);
      for (int j = 0; j < i; ++j)
        Require(!receives[i] || !receives[j] || to[j] + receives[j] * k <= to[i] || to[i] + receives[i] * k <= to[j]);
    }
    return Track(hccl_.template AlltoAllV<false>(Address(x), sends, from, dtype, Address(y), receives, to, dtype, k), k);
  }

  __aicore__ int32_t AllToAllVWrite(Region x, Region offsets, Region sizes, uint64_t remote, uint64_t local) {
    if (!active_)
      return 0;
    SelectTiling();
    for (int i = 0; i < TL_MC2_WORLD; ++i) {
      auto start = Entry(offsets, i);
      auto size = i == Rank() ? local : Entry(sizes, i);
      Require(start <= x.count * x.width && size <= x.count * x.width - start);
    }
    return Track(hccl_.template AlltoAllvWrite<false>(Address(x), Address(offsets), Address(sizes), remote, local), 1);
  }

  __aicore__ void Commit(int32_t id) {
    if (!active_)
      return;
    Require(id >= 0 && id < issued_);
    auto& request = requests_[id];
    Require(request.committed < request.repeat);
    AscendC::PipeBarrier<PIPE_ALL>();
    hccl_.Commit(request.handle);
    ++request.committed;
  }

  __aicore__ void Wait(int32_t id) {
    // gm[15] is a zeroed host-allocated release flag shared by this rank's blocks.
    auto flag = reinterpret_cast<__gm__ uint32_t*>(launch_->gm[15]);
    if (!active_) {
      Require(flag != nullptr);
      auto start = asc_get_system_cycle();
      while (::tl::read_gm_bypass_dcache(flag) == 0)
        Require(asc_get_system_cycle() - start < 10000000000LL);
      return;
    }
    Require(id == next_wait_ && id < issued_);
    auto& request = requests_[id];
    Require(request.waited < request.committed);
    Require(hccl_.Wait(request.handle) == 0);
    if (++request.waited == request.repeat)
      ++next_wait_;
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
    AscendC::SetFlag<AscendC::HardEvent::S_MTE2>(7);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE2>(7);
    if (flag != nullptr)
      ::tl::write_gm_bypass_dcache(flag, 1u);
  }

  __aicore__ void Finish() {
    if (!active_)
      return;
    // Finalizing an uncommitted request can hang the server.
    Require(next_wait_ == issued_);
    hccl_.Finalize();
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  // AIV window operations can be combined with MC2 tasks on the same rank.
  template <typename T>
  __aicore__ void Pull(Remote src, __ubuf__ T* dst) {
    Require(src.peer >= 0 && src.peer < WorldSize() && src.peer != Rank());
    auto gm = MeshAddress(src.region, src.peer);
    uint64_t bytes = src.region.count * src.region.width;
    Require(bytes && bytes <= UINT32_MAX && !(bytes % 32) &&
            !(reinterpret_cast<uint64_t>(gm) % 32) &&
            !(reinterpret_cast<uint64_t>(dst) % 32));
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ int8_t*>(dst),
                         reinterpret_cast<__gm__ int8_t*>(gm),
                         static_cast<uint32_t>(bytes));
  }

  __aicore__ uint64_t ReadSignal(Region slot) {
    Require(IsSignal(slot) && slot.width == 8 && slot.count == 1);
    return ::tl::read_gm_bypass_dcache(
        reinterpret_cast<__gm__ uint64_t*>(MeshAddress(slot)));
  }

  __aicore__ void Poll(Region slot, uint64_t epoch) {
    Require(IsSignal(slot) && slot.width == 8 && slot.count == 1 && epoch);
    auto flag = reinterpret_cast<__gm__ uint64_t*>(MeshAddress(slot));
    auto start = asc_get_system_cycle();
    while (::tl::read_gm_bypass_dcache(flag) != epoch)
      Require(asc_get_system_cycle() - start < 1000000000LL);
  }

private:
  __aicore__ static void Require(bool ok) {
    if (!ok)
      trap();
  }

  __aicore__ int32_t Track(AscendC::HcclHandle work, uint8_t repeat, uint8_t committed = 0) {
    Require(work >= 0);
    Require(issued_ < kMaxRequests);
    requests_[issued_] = {work, repeat, committed, 0};
    return issued_++;
  }

  __aicore__ void CheckLayout(uint64_t input, uint64_t output, GatherLayout& layout) {
    // Check runtime scalars before narrowing repeat or multiplying counts.
    Require(layout.ranks >= 2 && hccl_.GetRankDim() == layout.ranks);
    Require(layout.repeat > 0 && layout.repeat <= 255);
    Require(layout.count > 0 && layout.count <= input / layout.repeat);
    const uint64_t total = layout.count * layout.repeat;
    if (layout.stride == 0 && layout.repeat > 1)
      layout.stride = total;
    const uint64_t pitch = layout.stride ? layout.stride : total;
    Require(pitch >= total && output >= total && pitch <= (output - total) / (layout.ranks - 1));
  }

  // The host marks alloc_signal in the unused self peer entry.
  __aicore__ bool IsSignal(Region r) const {
    Require(r.index < 16);
    int rank = launch_->mesh.world ? launch_->mesh.rank : 0;
    return launch_->mesh.windows[r.index].peer[rank] == 1;
  }

  __aicore__ GM_ADDR MeshAddress(Region r, int peer = -1) const {
    Require(r.index < 16 && r.width != 0);
    auto& window = launch_->mesh.windows[r.index];
    uint64_t capacity = window.bytes / r.width;
    Require(r.offset <= capacity && r.count <= capacity - r.offset);
    uint64_t base = window.local;
    if (peer != -1) {
      int world = launch_->mesh.world ? launch_->mesh.world : TL_MC2_WORLD;
      int rank = launch_->mesh.world ? launch_->mesh.rank : 0;
      Require(peer >= 0 && peer < world && peer != rank);
      base = window.peer[peer];
      Require(base != 0);
    }
    return reinterpret_cast<GM_ADDR>(base + r.offset * r.width);
  }

  __aicore__ void SelectTiling() {
    Require(next_ < TL_MC2_TASKS);
    Require(hccl_.SetCcTilingV2(sizeof(Mc2InitTiling) + next_ * sizeof(Mc2CcTiling)) == 0);
    ++next_;
  }

  __aicore__ uint64_t Entry(Region table, int i) const {
    return ::tl::read_gm_bypass_dcache(reinterpret_cast<__gm__ uint64_t*>(Address(table)) + i);
  }

  __aicore__ GM_ADDR Address(Region region) const {
    Require(region.index < 16 && region.width != 0 && launch_->gm[region.index] != 0);
    return reinterpret_cast<GM_ADDR>(launch_->gm[region.index] + region.offset * region.width);
  }

  struct Request {
    AscendC::HcclHandle handle;
    uint8_t repeat;
    uint8_t committed;
    uint8_t waited;
  };
  static constexpr int32_t kMaxRequests = 63;
  Request requests_[kMaxRequests];
  int32_t issued_ = 0;
  int32_t next_wait_ = 0;
  static constexpr size_t kTilingBytes = sizeof(Mc2InitTiling) + TL_MC2_TASKS * sizeof(Mc2CcTiling);
  static_assert(kTilingBytes % sizeof(uint64_t) == 0);
  static constexpr size_t kTilingWords = kTilingBytes / sizeof(uint64_t);
  uint32_t next_ = 0;
  bool active_;
  uint64_t tiling_[kTilingWords];
  static constexpr AscendC::HcclServerConfig kAiv0 = {AscendC::CoreType::ON_AIV, 0};
#if defined(TL_MC2_CCU)
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_CCU, kAiv0> hccl_;
#else
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_AICPU, kAiv0> hccl_;
#endif
  __gm__ const Launch* launch_;
};

} // namespace tl::dist_v3
