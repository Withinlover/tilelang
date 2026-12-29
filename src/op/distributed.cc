/*!
 * \file tl/op/distributed.cc
 * \brief Mesh and MC2 communication intrinsics for Ascend.
 */
#include <tvm/ir/op.h>
#include <tvm/tirx/op_attr_types.h>

namespace tvm {
namespace tl {
using tirx::CallEffectKind;
using tirx::TCallEffectKind;
using tirx::TScriptPrinterName;

// Communication operations describe observable effects even if the result or
// payload is empty. Be conservative about descriptor motion.
#define TL_DIST_OP(Name, Arity, Effect)                                        \
  TVM_REGISTER_OP("tl.distributed." Name)                                      \
      .set_attr<TScriptPrinterName>("TScriptPrinterName", "ascend_dist_" Name) \
      .set_num_inputs(Arity)                                                   \
      .set_attr<TCallEffectKind>("TCallEffectKind",                            \
                                 Integer(CallEffectKind::Effect))

TL_DIST_OP("rank", 0, kPure);
TL_DIST_OP("world_size", 0, kPure);
TL_DIST_OP("remote", 2, kPure);
// Post-frontend descriptor: (GM base pointer, element offset, count, mask).
TL_DIST_OP("region", 4, kPure);
// Implicit launch context for lowered device helpers, never a kernel parameter.
TL_DIST_OP("context", 0, kPure);

// Standalone CCU operations are consumed by compile_ccu. Transfers
// produce local completion tokens. Peer notifications use logical string keys.
TL_DIST_OP("ccu_local_copy", 2, kOpaque);
TL_DIST_OP("ccu_read", 3, kOpaque);
TL_DIST_OP("ccu_write", 3, kOpaque);
TL_DIST_OP("ccu_read_reduce", 4, kOpaque);
TL_DIST_OP("ccu_local_reduce", 3, kOpaque);
TL_DIST_OP("ccu_write_reduce", 4, kOpaque);
TL_DIST_OP("ccu_barrier", 0, kOpaque);
TL_DIST_OP("ccu_route", 2, kPure);
TL_DIST_OP("ccu_wait", 1, kOpaque);
TL_DIST_OP("ccu_wait_all", -1, kOpaque);
TL_DIST_OP("ccu_signal", 2, kOpaque);
TL_DIST_OP("ccu_wait_peer", 2, kOpaque);
TL_DIST_OP("ccu_send_value", 3, kOpaque);
TL_DIST_OP("ccu_recv_value", 2, kOpaque);

// Native CCU API. Resource bindings and control scopes survive until CCU
// lowering.
TL_DIST_OP("ccu_raw_Variable", -1, kOpaque);
TL_DIST_OP("ccu_raw_Address", 1, kOpaque);
TL_DIST_OP("ccu_raw_Event", 0, kOpaque);
TL_DIST_OP("ccu_raw_CcuBuffer", 0, kOpaque);
TL_DIST_OP("ccu_raw_LocalAddr", 1, kOpaque);
TL_DIST_OP("ccu_raw_RemoteAddr", 2, kOpaque);
TL_DIST_OP("ccu_raw_Array", 2, kOpaque);
TL_DIST_OP("ccu_raw_GetResByChannel", 2, kOpaque);
TL_DIST_OP("ccu_raw_LoadArg", 2, kOpaque);
TL_DIST_OP("ccu_raw_Load", 3, kOpaque);
TL_DIST_OP("ccu_raw_Store", 3, kOpaque);
TL_DIST_OP("ccu_raw_LocalCopy", 5, kOpaque);
TL_DIST_OP("ccu_raw_LocalReduce", 6, kOpaque);
TL_DIST_OP("ccu_raw_Read", 6, kOpaque);
TL_DIST_OP("ccu_raw_ReadReduce", 7, kOpaque);
TL_DIST_OP("ccu_raw_Write", 6, kOpaque);
TL_DIST_OP("ccu_raw_WriteReduce", 7, kOpaque);
TL_DIST_OP("ccu_raw_EventRecord", 2, kOpaque);
TL_DIST_OP("ccu_raw_EventWait", 2, kOpaque);
TL_DIST_OP("ccu_raw_LocalNotifyRecord", 2, kOpaque);
TL_DIST_OP("ccu_raw_LocalNotifyWait", 2, kOpaque);
TL_DIST_OP("ccu_raw_NotifyRecord", 3, kOpaque);
TL_DIST_OP("ccu_raw_NotifyWait", 3, kOpaque);
TL_DIST_OP("ccu_raw_WriteVariableWithNotify", 5, kOpaque);
TL_DIST_OP("ccu_raw_CCU_IF", 1, kOpaque);
TL_DIST_OP("ccu_raw_CCU_ELSE", 0, kOpaque);
TL_DIST_OP("ccu_raw_CCU_WHILE", 1, kOpaque);
TL_DIST_OP("ccu_raw_CCU_DO", 1, kOpaque);
TL_DIST_OP("ccu_raw_Loop", 3, kOpaque);
TL_DIST_OP("ccu_raw_LoopGroup", -1, kOpaque);
TL_DIST_OP("ccu_raw_Func", -1, kOpaque);
TL_DIST_OP("ccu_raw_CallFunc", -1, kOpaque);
// Internal syntax for indexing, scalar updates and closing lexical scopes.
TL_DIST_OP("ccu_raw_item", 2, kOpaque);
TL_DIST_OP("ccu_raw_assign", 2, kOpaque);
TL_DIST_OP("ccu_raw_end", 0, kOpaque);

// Fixed-count collectives end in ranks, count, stride, repeat, commit.
// AllReduce and ReduceScatter also carry the reduction op after src and dst.
TL_DIST_OP("mc2_all_gather", 7, kOpaque);
TL_DIST_OP("mc2_all_reduce", 8, kOpaque);
TL_DIST_OP("mc2_reduce_scatter", 8, kOpaque);
TL_DIST_OP("mc2_all_to_all", 7, kOpaque);
TL_DIST_OP("mc2_all_to_all_varlen", 9,
           kOpaque); // src, dst, four tables, ranks, repeat, commit
TL_DIST_OP("mc2_all_to_all_v_write", 7,
           kOpaque); // src, two tables, offset, size, ranks, commit
TL_DIST_OP("mc2_commit", 1, kOpaque);
TL_DIST_OP("mc2_wait", 1, kOpaque);

TL_DIST_OP("v3_pull", 2, kOpaque);
TL_DIST_OP("v3_read_signal", 1, kOpaque);

#undef TL_DIST_OP
} // namespace tl
} // namespace tvm
