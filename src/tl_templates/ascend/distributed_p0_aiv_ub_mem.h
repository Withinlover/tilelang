#pragma once

#include "tl_templates/ascend/gemm.h"

// Private Pull-only AOT ABI for the HCCL AIV UB_MEM backend. This is
// intentionally not interchangeable with the AIN team/window ABI.
namespace tl {
namespace dist_p0 {

// The simple 9.1 benchmark uses barriers within Cube instead of the
// original reusable L0 mutex protocol. AIV and Cube can still run in parallel.
template <int M, int K, int N, int TILE_K_SUB, bool TRANS_B, typename InT,
          typename AccumT>
__aicore__ inline void GemmConservative(__cc__ AccumT *acc, __cbuf__ InT *a,
                                      __cbuf__ InT *b, int clear, int offset,
                                      int unit) {
  ascend_gemm_l1<M, K, N, TILE_K_SUB, TRANS_B, InT, AccumT, false>(
      acc, a, b, clear, offset, unit);
}

constexpr uint32_t kMaxParams = 16;

struct Window {
  uint64_t local;
  uint64_t remote;
  uint64_t bytes;
};

struct Launch {
  int32_t rank;
  int32_t world;
  Window windows[kMaxParams];
};
static_assert(sizeof(Window) == 24 && sizeof(Launch) == 392);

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

struct Work {
  uint64_t sequence;
};

// One AIV issuer. UB [0, 128 KiB) and EVENT_ID0 are private to this
// restricted export (no TileLang UB allocation or VF). One in-flight work.
class Context {
public:
  __aicore__ explicit Context(__gm__ const Launch *launch) : launch_(launch) {}
  __aicore__ int32_t Rank() const { return launch_->rank; }
  __aicore__ int32_t WorldSize() const { return launch_->world; }

  __aicore__ Work Get(Remote src, Region dst) {
    if ASC_IS_AIV {
      Require(!pending_ && sequence_ != UINT64_MAX && WorldSize() == 2 &&
              (Rank() == 0 || Rank() == 1) && src.peer == 1 - Rank());
      Require(src.region.width == 4 && dst.width == 4 && src.region.count == dst.count);
      CheckRegion(src.region, true);
      CheckRegion(dst, false);
      bytes_ = dst.count * dst.width;
      // P0 starts with 32-byte-aligned offsets and byte lengths; the ABI
      // rejects unsupported alignment instead of rounding into adjacent data.
      Require(bytes_ <= kScratchBytes && (bytes_ & 31) == 0 &&
              ((src.region.offset * 4) & 31) == 0 && ((dst.offset * 4) & 31) == 0);
      auto &remote = launch_->windows[src.region.index];
      auto &local = launch_->windows[dst.index];
      auto dst_addr = local.local + dst.offset * 4;
      pending_ = true;
      if (bytes_ != 0) {
        asc_copy_gm2ub_align(Scratch(),
                            reinterpret_cast<__gm__ int8_t *>(remote.remote + src.region.offset * 4),
                            static_cast<uint32_t>(bytes_));
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        // Queue the local store without draining it on the Scalar pipe.
        asc_copy_ub2gm_align(reinterpret_cast<__gm__ int8_t *>(dst_addr), Scratch(),
                            static_cast<uint32_t>(bytes_));
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      }
    }
    return {++sequence_};
  }

  __aicore__ void Wait(Work work) {
    if ASC_IS_AIV {
      Require(work.sequence > 0 && work.sequence <= sequence_);
      if (!pending_ || work.sequence != sequence_)
        return;
      if (bytes_ != 0)
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
      pending_ = false;
    }
  }

  __aicore__ void Finish() const { Require(!pending_); }

private:
  static constexpr uint64_t kScratchBytes = 128ULL << 10;

  __aicore__ static void Require(bool valid) {
    if (!valid)
      trap();
  }

  __aicore__ void CheckRegion(Region r, bool remote) const {
    Require(r.index < kMaxParams && r.width == 4);
    auto &window = launch_->windows[r.index];
    const uint64_t address = remote ? window.remote : window.local;
    const uint64_t capacity = window.bytes / r.width;
    Require(address != 0 && (address & 31) == 0 && r.offset <= capacity &&
            r.count <= capacity - r.offset && window.bytes <= UINT64_MAX - address);
  }

  __aicore__ static __ubuf__ int8_t *Scratch() {
    return reinterpret_cast<__ubuf__ int8_t *>(0);
  }

  __gm__ const Launch *launch_;
  uint64_t sequence_ = 0;
  uint64_t bytes_ = 0;
  bool pending_ = false;
};

}  // namespace dist_p0
}  // namespace tl
