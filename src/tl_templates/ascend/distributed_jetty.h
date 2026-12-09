#pragma once

#include "distributed_jetty_record.h"
#include "jetty/hcomm_jetty.h"
#include "dcache_bypass.h"

namespace tl::dist_p0 {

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
  uint32_t seq;
  int32_t peer;
  uint8_t kind;
  Region local;
  bool acquired;
};

class Context {
public:
  __aicore__ explicit Context(__gm__ const Launch *launch) : launch_(launch) {
    Require((WorldSize() == 2 || WorldSize() == 4 || WorldSize() == 8) && Rank() >= 0 && Rank() < WorldSize() &&
            OutboundPeer() >= 0 && OutboundPeer() < WorldSize() && OutboundPeer() != Rank() &&
            launch_->jetty_table != 0);
    pipe_.InitBuffer(peer_buf_, sizeof(AscendC::HcommJettyPeerInfo));
    pipe_.InitBuffer(jetty_buf_, sizeof(AscendC::HcommJettyInfo));
    pipe_.InitBuffer(sqe_buf_, AscendC::HcommJetty::kNumMaxSqeBytes);
  }

  __aicore__ int32_t Rank() const { return launch_->rank; }
  __aicore__ int32_t WorldSize() const { return launch_->world; }
  __aicore__ int32_t OutboundPeer() const { return launch_->outbound_peer; }

  __aicore__ Work EnqueueWrite(Region src, Remote dst) {
    CheckTransfer(src, dst.region);
    auto work = Begin(dst.peer, kWrite, src);
    if (src.count != 0) {
      auto peer = Peer();
      auto jetty = Jetty();
      Require(jetty.template Write<kTimeout, false>(
                  peer, Address(dst.region, true), Address(src, false),
                  src.count * src.width) == 0);
      staged_ = true;
    }
    return work;
  }

  __aicore__ Work EnqueueRead(Remote src, Region dst) {
    CheckTransfer(src.region, dst);
    auto work = Begin(src.peer, kRead, dst);
    if (dst.count != 0) {
      auto peer = Peer();
      auto jetty = Jetty();
      // This uses the same exclusive SQ and the same completion counters as
      // Write. The SDK's direct Jetty API currently exposes only writes.
      PostRead(jetty, peer, Address(src.region, true), Address(dst, false),
               static_cast<uint32_t>(dst.count * dst.width));
      staged_ = true;
    }
    return work;
  }

  __aicore__ Work EnqueueSignal(Remote flag, uint64_t generation) {
    Require(flag.region.width == 8 && flag.region.count == 1 && generation != 0);
    auto work = Begin(flag.peer, kSignal, flag.region);
    auto peer = Peer();
    auto jetty = Jetty();
    Require(jetty.template WriteValue<kTimeout, uint64_t, false>(
                peer, Address(flag.region, true), generation) == 0);
    staged_ = true;
    return work;
  }

  __aicore__ void Publish(Work work) {
    PublishBatch(work);
  }

  template <typename... Requests>
  __aicore__ void PublishBatch(Requests... requests) {
    static_assert(sizeof...(Requests) > 0 && sizeof...(Requests) <= kMaxBatch);
    uint32_t through = published_;
    (CheckNext(requests, through), ...);
    Require(through == issued_);
    if (staged_) {
      Jetty().RingDoorbell();
      pending_ = true;
      staged_ = false;
    }
    published_ = through;
  }

  __aicore__ void WaitTransport(Work work) {
    CheckPublished(work);
    DrainThrough(work.seq);
  }

  __aicore__ void WaitCompletion(Work &work) {
    WaitTransport(work);
    if (work.kind == kRead && !work.acquired) {
      Acquire(work.local);
      work.acquired = true;
    }
  }

  template <typename... Requests>
  __aicore__ void Release(Remote flag, Requests... requests) {
    // Every token is checked, even when one CQ drain covers all of them.
    uint32_t through = 0;
    (RequireWriteDependency(flag, requests, through), ...);
    DrainThrough(through);
    // This bridge is experimental until the target's ordered Write/WriteValue
    // plus receiver acquire pass a warmed-cache on-device litmus test.
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
  }

  __aicore__ uint64_t ReadSignal(Region slot) const {
    Require(slot.width == 8 && slot.count == 1);
    auto addr = reinterpret_cast<__gm__ uint64_t *>(Address(slot, false));
    return ::tl::read_gm_bypass_dcache(addr);
  }

  __aicore__ void Quiet(int32_t peer) {
    Require(peer == -1 || peer == OutboundPeer());
    DrainThrough(published_);
  }

  __aicore__ void PollGeneration(Region slot, uint64_t generation) const {
    Require(generation != 0);
    int64_t start = asc_get_system_cycle();
    while (ReadSignal(slot) != generation)
      Require(asc_get_system_cycle() - start <= kTimeout);
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
  }

  __aicore__ void Acquire(Region region) const {
    if (region.count == 0)
      return;
    auto address = Address(region, false);
    uint64_t bytes = region.count * region.width;
    // Clean-and-invalidate is safe only on exclusively owned clean inbound
    // lines. Do not apply it to a partly owned cache line, or to mixed AIC/AIV.
    Require((reinterpret_cast<uint64_t>(address) & (kDCacheLine - 1)) == 0 &&
            (bytes & (kDCacheLine - 1)) == 0);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::GlobalTensor<uint8_t> range;
    range.SetGlobalBuffer(address);
    for (uint64_t offset = 0; offset < bytes; offset += kDCacheLine) {
      AscendC::DataCacheCleanAndInvalid<uint8_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                                      AscendC::DcciDst::CACHELINE_OUT>(range[offset]);
    }
    AscendC::DataSyncBarrier<AscendC::MemDsbT::DDR>();
  }

  __aicore__ void Finish() {
    Require(published_ == issued_);
    DrainThrough(published_);
  }

private:
  static constexpr int64_t kTimeout = 100000000;
  static constexpr uint64_t kDCacheLine = AscendC::CACHE_LINE_SIZE;
  static constexpr uint32_t kMaxBatch = 8;
  static constexpr uint8_t kRead = 0, kWrite = 1, kSignal = 2;

  __aicore__ static void Require(bool ok) {
    if (!ok)
      trap();
  }

  __aicore__ GM_ADDR Address(Region region, bool remote) const {
    Require(region.index < kMaxParams && (region.width == 4 || region.width == 8));
    const auto &window = launch_->windows[region.index];
    uint64_t base = remote ? window.remote : window.local;
    uint64_t capacity = window.bytes / region.width;
    Require(base != 0 && base % region.width == 0 && region.offset <= capacity &&
            region.count <= capacity - region.offset);
    return reinterpret_cast<GM_ADDR>(base + region.offset * region.width);
  }

  __aicore__ static void CheckTransfer(Region src, Region dst) {
    Require(src.width == 4 && dst.width == 4 && src.count == dst.count &&
            src.count <= UINT32_MAX / src.width);
  }

  __aicore__ Work Begin(int32_t peer, uint8_t kind, Region local) {
    Require(peer == OutboundPeer() && issued_ != UINT32_MAX);
    // Drain only before opening a batch. Even a full batch plus prior
    // outstanding writes occupies at most 15 entries in the >=16-entry SQ.
    if (issued_ == published_ && issued_ - completed_ >= kMaxBatch)
      DrainThrough(issued_);
    Require(issued_ - published_ < kMaxBatch && issued_ - completed_ < 2 * kMaxBatch - 1);
    return Work{++issued_, peer, kind, local, false};
  }

  __aicore__ void CheckNext(Work work, uint32_t &through) const {
    Require(work.peer == OutboundPeer() && work.seq == through + 1 &&
            work.seq <= issued_);
    through = work.seq;
  }

  __aicore__ void CheckPublished(Work work) const {
    Require(work.seq > 0 && work.seq <= published_ && work.peer == OutboundPeer());
  }

  __aicore__ void RequireWriteDependency(Remote flag, Work work, uint32_t &through) const {
    CheckPublished(work);
    Require(work.kind == kWrite && work.peer == flag.peer);
    through = work.seq > through ? work.seq : through;
  }

  __aicore__ void DrainThrough(uint32_t seq) {
    Require(issued_ == published_);
    if (seq <= completed_)
      return;
    Require(seq <= published_);
    if (pending_) {
      Require(Jetty().template Drain<kTimeout>() == 0);
      pending_ = false;
    }
    completed_ = published_;
  }

  __aicore__ AscendC::HcommPeer Peer() {
    return AscendC::HcommPeer(reinterpret_cast<__ubuf__ AscendC::HcommJettyPeerInfo *>(
                                  peer_buf_.Get<uint8_t>().GetPhyAddr()),
                              reinterpret_cast<GM_ADDR>(launch_->jetty_table), 0);
  }

  __aicore__ AscendC::HcommJetty Jetty() {
    auto jetty = AscendC::HcommJetty(JettyInfo(), Sqe(),
                                   reinterpret_cast<GM_ADDR>(launch_->jetty_table), 0);
    auto *info = JettyInfo();
    Require(info->numWqebbBytes == 64 && info->sqDepth >= 16 && info->cqDepth >= 16);
    return jetty;
  }

  __aicore__ __ubuf__ AscendC::HcommJettyInfo *JettyInfo() {
    return reinterpret_cast<__ubuf__ AscendC::HcommJettyInfo *>(
        jetty_buf_.Get<uint8_t>().GetPhyAddr());
  }

  __aicore__ __ubuf__ uint8_t *Sqe() {
    return reinterpret_cast<__ubuf__ uint8_t *>(sqe_buf_.Get<uint8_t>().GetPhyAddr());
  }

  __aicore__ void PostRead(AscendC::HcommJetty &jetty, const AscendC::HcommPeer &peer,
                          GM_ADDR remote, GM_ADDR local, uint32_t bytes) {
    // Wire layout follows the pinned asc-comm Jetty WRITE builder and its
    // UBC_CTP READ builder: remote VA in the header, LOCAL destination in SGE.
    // This is a version-bound adapter, not a portable CANN interface.
    auto *info = JettyInfo();
    static_assert(sizeof(AscendC::HcommUrmaSqeCtx) == 48);
    static_assert(sizeof(AscendC::HcommUrmaSgeCtx) == 16);
    uint32_t head = static_cast<uint32_t>(info->packedHead);
    auto *words = reinterpret_cast<__ubuf__ uint64_t *>(Sqe());
    auto *remote_meta = peer.peerInfo;
    auto owner = (head & info->sqDepth) == 0 ? uint64_t{1} : uint64_t{0};
    words[0] = (static_cast<uint64_t>(AscendC::HcommJettyPackSqeFlag(
                    AscendC::URMA_DEFAULT_CFG)) << 16U) |
               (1U << 28U) | (1U << 29U) | (owner << 31U) |
               (static_cast<uint64_t>(AscendC::HcommUrmaOpCode::READ) << 40U);
    words[1] = remote_meta->tpIdNumSgesRemoteTokenId | (1U << 24U);
    words[2] = remote_meta->remoteEid[0];
    words[3] = remote_meta->remoteEid[1];
    words[4] = remote_meta->remoteTokenValueUdf;
    words[5] = reinterpret_cast<uint64_t>(remote);
    words[6] = bytes;
    words[7] = reinterpret_cast<uint64_t>(local);
    auto entry = info->sqBaseAddr + 64ULL * (head & (info->sqDepth - 1U));
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    ::tl::cann::copy_ub2gm_align(reinterpret_cast<GM_ADDR>(entry), Sqe(), 1, 64,
                                    static_cast<::tl::cann::store_l2_cache_mode>(4), 0, 0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    jetty.AdvanceSq(1);
  }

  __gm__ const Launch *launch_;
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECOUT> peer_buf_, jetty_buf_, sqe_buf_;
  uint32_t issued_{0}, published_{0}, completed_{0};
  bool staged_{false}, pending_{false};
};

} // namespace tl::dist_p0
