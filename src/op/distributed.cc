/*!
 * \file tl/op/distributed.cc
 * \brief Frontend-only logical communication intrinsics for the Ascend spike.
 */
#include <tvm/ir/op.h>
#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
using tirx::CallEffectKind;
using tirx::TCallEffectKind;
using tirx::TScriptPrinterName;

// No native lowering is registered at the frontend milestone. In particular,
// Ready/ACK operations are observable even if their result or payload is empty.
#define TL_DIST_OP(Name, Arity, Effect)                                         \
  TVM_REGISTER_OP("tl.distributed." Name)                                       \
      .set_attr<TScriptPrinterName>("TScriptPrinterName", "ascend_dist_" Name)   \
      .set_num_inputs(Arity)                                                    \
      .set_attr<TCallEffectKind>("TCallEffectKind",                             \
                                 Integer(CallEffectKind::Effect))

TL_DIST_OP("rank", 0, kPure);
TL_DIST_OP("world_size", 0, kPure);
TL_DIST_OP("remote", 2, kPure);
// Post-frontend descriptor: (GM base pointer, element offset, count, mask).
TL_DIST_OP("region", 4, kPure);
TL_DIST_OP("put", 2, kOpaque);
TL_DIST_OP("get", 2, kOpaque);
TL_DIST_OP("wait", 1, kOpaque);
TL_DIST_OP("put_signal", 4, kOpaque);
TL_DIST_OP("signal", 2, kOpaque);
TL_DIST_OP("wait_until", 2, kOpaque);

// Stage 1: generation signal with explicit request dependencies.
TL_DIST_OP("signal_epoch", -1, kOpaque);
TL_DIST_OP("wait_signal", -1, kOpaque);
// Stage 2: a communication plan with an explicit release join and acquire.
TL_DIST_OP("plan_read", 2, kOpaque);
TL_DIST_OP("plan_write", 2, kOpaque);
TL_DIST_OP("plan_wait", 1, kOpaque);
TL_DIST_OP("plan_publish", -1, kOpaque);
TL_DIST_OP("plan_receive", -1, kOpaque);
// Stage 3: target commands. Enqueue / doorbell / CQ waits remain distinct.
TL_DIST_OP("jetty_read", 2, kOpaque);
TL_DIST_OP("jetty_write", 2, kOpaque);
TL_DIST_OP("jetty_commit", 1, kOpaque);
TL_DIST_OP("jetty_wait", 1, kOpaque);
TL_DIST_OP("jetty_release", -1, kOpaque);
TL_DIST_OP("jetty_signal", 2, kOpaque);
TL_DIST_OP("jetty_poll", 2, kOpaque);
TL_DIST_OP("jetty_acquire", 1, kOpaque);

#undef TL_DIST_OP
} // namespace tl
} // namespace tvm
