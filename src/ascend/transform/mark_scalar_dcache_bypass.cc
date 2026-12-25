/*!
 * \file mark_scalar_dcache_bypass.cc
 * \brief Rewrite scalar BufferLoad/BufferStore on global buffers that have
 * writes (scalar stores, MTE copies or communication) into explicit
 * ascend_read/write_gm_bypass_dcache Call nodes.
 *
 * Read-only inputs use dcache unless another agent may publish to them.
 */

#include <unordered_set>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "../../../3rdparty/tvm/src/tirx/transform/ir_utils.h"
#include "ascend/op/builtin.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;
constexpr const char *kPeerWrites = "tl.comm.peer_writes";

/*!
 * \brief Check whether a Var points to a global-memory buffer.
 */
bool IsGlobalBufferVar(const Var &var) {
  std::string scope = GetPtrStorageScope(var);
  return scope == "global";
}

/*!
 * \brief Collect the set of global-buffer data Vars that have writes.
 *
 * Walks the PrimFunc body and records:
 *  - BufferStore to a global buffer
 *  - MTE copy ops (ascend_copy_ubuf_to_gm / ascend_copy_matrix_cc_to_gm)
 *    whose destination is a global buffer.
 */
VarSet CollectGlobalWriteBufferVars(const PrimFunc &f) {
  VarSet write_vars;
  // The mesh analysis records storage identities for the entire function,
  // including remote destinations that are locally read-only. This also
  // protects views and loads before a wait.
  const auto peer_writes = f->GetAttr<Array<Var>>(kPeerWrites);
  if (peer_writes) {
    for (const Var &var : peer_writes.value())
      write_vars.insert(var);
  }

  bool unknown_writes = false;
  PostOrderVisit(f->body, [&](const ObjectRef &n) {
    if (const auto *store = n.as<BufferStoreNode>()) {
      if (IsGlobalBufferVar(store->buffer->data)) {
        write_vars.insert(store->buffer->data);
      }
    }
    if (const auto *call = n.as<CallNode>()) {
      // Device-local and MC2 waits do not identify the published payload.
      // For V3, absence of the annotation means coverage was not proved.
      if (const auto *op = call->op.as<OpNode>()) {
        unknown_writes |=
            call->op.same_as(ascend_ubmem_wait_until_local_impl()) ||
            op->name == "tl.distributed.mc2_wait" ||
            (!peer_writes &&
             (call->op.same_as(ascend_comm_read_impl()) ||
              call->op.same_as(ascend_comm_wait_flag_impl()) ||
              call->op.same_as(ascend_comm_write_impl()) ||
              call->op.same_as(ascend_comm_write_value_impl()) ||
              call->op.same_as(ascend_comm_write_with_notify_impl())));
      }
      if (!call->op.same_as(ascend_copy_ubuf_to_gm()) &&
          !call->op.same_as(ascend_copy_matrix_cc_to_gm())) {
        return;
      }
      // First arg is tvm_access_ptr(TypeAnnotation, data_var, offset, ...)
      if (call->args.empty())
        return;
      const auto *access_ptr = call->args[0].as<CallNode>();
      if (!access_ptr || !access_ptr->op.same_as(builtin::tvm_access_ptr())) {
        return;
      }
      if (access_ptr->args.size() < 2)
        return;
      const auto *data_var = access_ptr->args[1].as<VarNode>();
      if (!data_var)
        return;
      if (IsGlobalBufferVar(GetRef<Var>(data_var))) {
        write_vars.insert(GetRef<Var>(data_var));
      }
    }
  });

  if (unknown_writes) {
    PostOrderVisit(f->body, [&](const ObjectRef &n) {
      if (const auto *load = n.as<BufferLoadNode>()) {
        if (IsGlobalBufferVar(load->buffer->data))
          write_vars.insert(load->buffer->data);
      }
    });
  }
  return write_vars;
}

} // namespace

class ScalarDcacheBypassRewriter : public StmtExprMutator {
public:
  explicit ScalarDcacheBypassRewriter(VarSet bypass_vars)
      : bypass_vars_(std::move(bypass_vars)) {}

  static PrimFunc Rewrite(PrimFunc f) {
    auto write_vars = CollectGlobalWriteBufferVars(f);
    if (f->GetAttr<Array<Var>>(kPeerWrites))
      f = tvm::WithoutAttr(std::move(f), kPeerWrites);
    if (write_vars.empty()) {
      // No global buffers have writes → nothing to do.
      return f;
    }
    ScalarDcacheBypassRewriter rewriter(std::move(write_vars));
    f.CopyOnWrite()->body = rewriter(f->body);
    return f;
  }

private:
  VarSet bypass_vars_;
  bool inside_vf_{false};

  bool ShouldBypass(const Buffer &buffer) const {
    if (inside_vf_)
      return false;
    if (!IsGlobalBufferVar(buffer->data))
      return false;
    return bypass_vars_.count(buffer->data) > 0;
  }

  PrimExpr MakeAddressOf(PrimExpr load) const {
    return Call(DataType::Handle(), tirx::builtin::address_of(), {load});
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    bool is_vf = (op->name_hint == "SIMT_VF" || op->name_hint == "SIMD_VF");
    if (is_vf)
      inside_vf_ = true;
    Stmt ret = StmtExprMutator::VisitStmt_(op);
    if (is_vf)
      inside_vf_ = false;
    return ret;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    // Keep the address base intact. Its indices can still load a DMA result.
    if (op->op.same_as(tirx::builtin::address_of())) {
      if (const auto *base = op->args[0].as<BufferLoadNode>()) {
        PrimExpr addr = StmtExprMutator::VisitExpr_(base);
        if (!addr.same_as(op->args[0]))
          return Call(op->dtype, op->op, {addr}, op->annotations, op->span);
      }
      return GetRef<PrimExpr>(op);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    if (op->indices.size() == 1 && op->dtype.is_scalar() &&
        ShouldBypass(op->buffer)) {
      ICHECK(!op->predicate.defined())
          << "ScalarDcacheBypass: predicated buffer load not implemented";
      // Replace with: ascend_read_gm_bypass_dcache(address_of(BufferLoad))
      return Call(op->dtype, ascend_read_gm_bypass_dcache(),
                  {MakeAddressOf(StmtExprMutator::VisitExpr_(op))});
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    if (op->indices.size() == 1 && op->buffer->dtype.is_scalar() &&
        ShouldBypass(op->buffer)) {
      ICHECK(!op->predicate.defined())
          << "ScalarDcacheBypass: predicated buffer store not implemented";
      ICHECK(op->value.dtype().is_scalar())
          << "ScalarDcacheBypass: vector-valued buffer store not implemented";
      // Replace with:
      //   Evaluate(ascend_write_gm_bypass_dcache(address_of(BufferLoad),
      //                                           value))
      auto addr = MakeAddressOf(
          BufferLoad(op->buffer, {VisitExpr(op->indices[0])}, op->predicate));
      auto call = Call(DataType::Void(), ascend_write_gm_bypass_dcache(),
                       {addr, VisitExpr(op->value)});
      return Evaluate(call);
    }
    return StmtExprMutator::VisitStmt_(op);
  }
};

using namespace tirx::transform;

tvm::transform::Pass MarkScalarDcacheBypass() {
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    return ScalarDcacheBypassRewriter::Rewrite(f);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.MarkScalarDcacheBypass", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.MarkScalarDcacheBypass",
                        MarkScalarDcacheBypass);
}

} // namespace tl
} // namespace tvm
