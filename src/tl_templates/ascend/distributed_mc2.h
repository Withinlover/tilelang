#pragma once

#include <adv_api/hccl/hccl.h>
#include <adv_api/kernel_tiling.h>

namespace tl::dist_p0 {

// Experimental private MC2 ABI, not compatible with the AIN or Jetty record.
// The Host must supply the engine's live context and the matching AllGather
// tiling data. Compilation alone does not establish that those can be bound.
struct Launch {
  uint64_t context;
  uint64_t init_tiling;
  uint64_t gm[16];
};

struct Region {
  uint32_t index;
  uint32_t width;
  uint64_t offset;
  uint64_t count;
};

class Context {
public:
  __aicore__ explicit Context(__gm__ const Launch* launch) : launch_(launch) {
    Require(launch_->context != 0 && launch_->init_tiling != 0);
    // InitV2 consumes scalar-local tiling, unlike the legacy Init API.
    auto gm = reinterpret_cast<__gm__ const uint64_t*>(launch_->init_tiling);
    Require(launch_->init_tiling % sizeof(uint64_t) == 0);
    for (size_t i = 0; i < kTilingWords; ++i)
      tiling_[i] = gm[i];
    hccl_.InitV2(reinterpret_cast<GM_ADDR>(launch_->context), tiling_);
    Require(hccl_.SetCcTilingV2(sizeof(Mc2InitTiling)) == 0);
    Require(hccl_.GetRankDim() == 2);
  }

  __aicore__ int32_t AllGather(Region x, Region y, AscendC::HcclDataType dtype) {
    Require(x.count > 0 && y.count == 2 * x.count && x.width == y.width);
    auto work = hccl_.template AllGather<false>(Address(x), Address(y), x.count, dtype, 0, 1);
    Require(work >= 0);
    return work;
  }

  __aicore__ void Commit(int32_t work) { hccl_.Commit(static_cast<AscendC::HcclHandle>(work)); }

  __aicore__ void Wait(int32_t work) { Require(hccl_.Wait(static_cast<AscendC::HcclHandle>(work)) == 0); }

  __aicore__ void Finish() { hccl_.Finalize(); }

private:
  __aicore__ static void Require(bool ok) {
    if (!ok)
      trap();
  }

  __aicore__ GM_ADDR Address(Region region) const {
    Require(region.index < 16 && region.width == 4 && launch_->gm[region.index] != 0);
    return reinterpret_cast<GM_ADDR>(launch_->gm[region.index] + region.offset * region.width);
  }

  static constexpr size_t kTilingBytes = sizeof(Mc2InitTiling) + sizeof(Mc2CcTiling);
  static_assert(kTilingBytes % sizeof(uint64_t) == 0);
  static constexpr size_t kTilingWords = kTilingBytes / sizeof(uint64_t);
  uint64_t tiling_[kTilingWords];
  static constexpr AscendC::HcclServerConfig kAiv0 = {AscendC::CoreType::ON_AIV, 0};
#if defined(TL_MC2_CCU)
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_CCU, kAiv0> hccl_;
#else
  AscendC::Hccl<AscendC::HCCL_SERVER_TYPE_AICPU, kAiv0> hccl_;
#endif
  __gm__ const Launch* launch_;
};

} // namespace tl::dist_p0
