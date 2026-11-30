#pragma once

#include "ain/ain.h"

namespace tl {
namespace dist_p0 {

// Native AOT ABI. Each registered parameter refers to its own window, at
// offset zero; unused ordinary kernel parameters have zero table entries.
// These fields contain DEVICE handles, not host-side wrapper objects.
struct Window {
  uint64_t handle;
  uint64_t bytes;
};

constexpr uint32_t kMaxParams = 16;
struct Launch {
  uint64_t team;
  int32_t rank;
  int32_t world;
  Window windows[kMaxParams];
};

static_assert(sizeof(Window) == 16 && sizeof(Launch) == 272);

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
  uint32_t peer;
  bool has_io;
};

// One AIV issuer, one outstanding Work, context zero, UB_CTP.
class Context {
public:
  __aicore__ explicit Context(__gm__ const Launch *launch) : launch_(launch) {}

  __aicore__ int32_t Rank() const { return launch_->rank; }
  __aicore__ int32_t WorldSize() const { return launch_->world; }

  __aicore__ Work Put(Region src, Remote dst) {
    CheckData(src, dst.region);
    auto work = Begin(dst.peer, src.count != 0);
    if (work.has_io) {
      AscendC::Ain ain(0);
      uint64_t end = PutPrefix(ain, work.peer, src, dst.region);
      ain.Put(Team(), work.peer, Handle(dst.region), Offset(dst.region) + end,
              Handle(src), Offset(src) + end, Bytes(src) - end,
              AscendC::AinRemoteNone{}, Scratch());
    }
    return work;
  }

  __aicore__ Work Get(Remote src, Region dst) {
    CheckData(src.region, dst);
    auto work = Begin(src.peer, dst.count != 0);
    if (work.has_io) {
      AscendC::Ain ain(0);
      uint64_t remaining = Bytes(dst);
      uint64_t end = 0;
      while (remaining > kMaxTransferBytes) {
        ain.Get(Team(), work.peer, Handle(dst), Offset(dst) + end,
                Handle(src.region), Offset(src.region) + end, kMaxTransferBytes, Scratch());
        Drain(ain, work.peer);
        end += kMaxTransferBytes;
        remaining -= kMaxTransferBytes;
      }
      ain.Get(Team(), work.peer, Handle(dst), Offset(dst) + end,
              Handle(src.region), Offset(src.region) + end, remaining, Scratch());
    }
    return work;
  }

  __aicore__ Work PutSignal(Region src, Remote dst, Remote flag, uint64_t increment) {
    CheckData(src, dst.region);
    CheckSignal(flag.region);
    Require(increment > 0 && dst.peer == flag.peer);
    auto work = Begin(dst.peer, true);
    auto action = AscendC::AinSignalAdd{Handle(flag.region), Offset(flag.region), increment};
    AscendC::Ain ain(0);
    if (src.count == 0) {
      // A zero-byte Put is illegal. Publish the counted event exactly once.
      ain.Signal(Team(), work.peer, action, Scratch());
    } else {
      uint64_t end = PutPrefix(ain, work.peer, src, dst.region);
      // Only the final segment carries the signal; earlier segments are drained.
      ain.Put(Team(), work.peer, Handle(dst.region), Offset(dst.region) + end,
              Handle(src), Offset(src) + end, Bytes(src) - end, action, Scratch());
    }
    return work;
  }

  __aicore__ Work Signal(Remote flag, uint64_t increment) {
    CheckSignal(flag.region);
    Require(increment > 0);
    auto work = Begin(flag.peer, true);
    AscendC::Ain(0).Signal(
        Team(), work.peer,
        AscendC::AinSignalAdd{Handle(flag.region), Offset(flag.region), increment}, Scratch());
    return work;
  }

  __aicore__ void Wait(Work work) {
    Require(work.sequence > 0 && work.sequence <= sequence_);
    // Since Begin forbids a second pending Work, all earlier sequences are
    // already complete. Re-waiting never drains a newer request.
    if (!pending_ || work.sequence != sequence_)
      return;
    if (work.has_io) {
      AscendC::Ain ain(0);
      Drain(ain, work.peer);
    }
    pending_ = false;
  }

  // Observe the flag only. This does not order an ordinary payload load,
  // including an AIC MTE2 load reached via a local AIV-to-AIC flag. A payload
  // acquire, if supported, needs its own platform contract and lowering.
  __aicore__ void PollRelaxed(Region flag, uint64_t threshold) {
    CheckSignal(flag);
    AscendC::Ain(0).WaitSignal(Team(), Handle(flag), Offset(flag), threshold,
                             64, AscendC::AIN_MEMORY_ORDER_RELAX);
  }

  __aicore__ void Finish() const { Require(!pending_); }

private:
  static constexpr uint64_t kMaxTransferBytes = 256ULL << 20;

  template <typename Ain>
  __aicore__ void Drain(Ain &ain, uint32_t peer) const {
    AscendC::ChannelHandle channel{0U};
    ain.FlushAsync(Team(), peer, &channel);
    ain.Wait(channel);
  }

  template <typename Ain>
  __aicore__ uint64_t PutPrefix(Ain &ain, uint32_t peer, Region src, Region dst) const {
    uint64_t end = 0;
    while (Bytes(src) - end > kMaxTransferBytes) {
      ain.Put(Team(), peer, Handle(dst), Offset(dst) + end,
              Handle(src), Offset(src) + end, kMaxTransferBytes,
              AscendC::AinRemoteNone{}, Scratch());
      Drain(ain, peer);
      end += kMaxTransferBytes;
    }
    return end;
  }

  __aicore__ static void Require(bool condition) {
    if (!condition)
      trap();
  }

  __aicore__ Work Begin(int32_t peer, bool has_io) {
    Require(!pending_ && sequence_ != UINT64_MAX && peer >= 0 &&
            peer < WorldSize() && peer != Rank() && Rank() >= 0 &&
            Rank() < WorldSize() && launch_->team != 0);
    pending_ = true;
    return {++sequence_, static_cast<uint32_t>(peer), has_io};
  }

  __aicore__ AscendC::HcommTeamHandle Team() const {
    return reinterpret_cast<AscendC::HcommTeamHandle>(launch_->team);
  }

  __aicore__ AscendC::HcclCommSymWindow Handle(Region r) const {
    return reinterpret_cast<AscendC::HcclCommSymWindow>(launch_->windows[r.index].handle);
  }

  __aicore__ static uint64_t Offset(Region r) { return r.offset * r.width; }
  __aicore__ static uint64_t Bytes(Region r) { return r.count * r.width; }

  __aicore__ void CheckRegion(Region r) const {
    Require(r.index < kMaxParams && (r.width == 4 || r.width == 8));
    uint64_t capacity = launch_->windows[r.index].bytes / r.width;
    Require(launch_->windows[r.index].handle != 0 && r.offset <= capacity &&
            r.count <= capacity - r.offset);
  }

  __aicore__ void CheckData(Region lhs, Region rhs) const {
    CheckRegion(lhs);
    CheckRegion(rhs);
    Require(lhs.width == 4 && rhs.width == lhs.width && lhs.count == rhs.count);
  }

  __aicore__ void CheckSignal(Region r) const {
    CheckRegion(r);
    Require(r.width == 8 && r.count == 1 && launch_->team != 0);
  }

  __aicore__ static AscendC::AinDescriptorUbuf Scratch() {
    // First 512 UB bytes are dedicated to AIN. Restricted P0 codegen rejects
    // TileLang UB allocations and VF execution; nothing else owns this range.
    return {reinterpret_cast<__ubuf__ uint8_t *>(0), 512U, 0U};
  }

  __gm__ const Launch *launch_;
  uint64_t sequence_ = 0;
  bool pending_ = false;
};

} // namespace dist_p0
} // namespace tl
