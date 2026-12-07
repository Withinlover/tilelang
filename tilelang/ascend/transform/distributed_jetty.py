"""Lower peer-level communication through shared channel TIR to the Jetty target.

The passes run on the device PrimFunc after ordinary Ascend lowering.
Explicit Jetty work enters target TIR directly, and is verified before
automatic publication is inserted into the same physical queue.
"""

from tvm import arith, ir, tirx

from .distributed_p0 import _op_name, _PREFIX


def _call(name, dtype, args, span=None, annotations=None):
    return tirx.Call(dtype, ir.Op.get(_PREFIX + name), list(args), annotations, span)


def _rewrite_call(node, name):
    return _call(name, node.dtype, node.args, node.span, node.annotations)


def _stmt(name, *args, span=None):
    return tirx.Evaluate(_call(name, "void", args, span))


def _name(node):
    return _op_name(node).removeprefix(_PREFIX)


_DESCRIPTORS = {"region", "remote", "rank", "world_size"}
_TRANSFER = {"get": "hcomm_read", "put": "hcomm_write"}
_HCOMM_SUBMIT = {"hcomm_read": "jetty_read", "hcomm_write": "jetty_write", "hcomm_notify": "jetty_signal"}
_HCOMM_EFFECTS = {
    "hcomm_wait_visible": "jetty_wait",
    "hcomm_wait_transport": "jetty_wait_transport",
    "hcomm_release": "jetty_release",
    "hcomm_poll": "jetty_poll",
    "hcomm_quiet": "jetty_quiet",
    "hcomm_acquire": "jetty_acquire",
}
_STAGED = set(_HCOMM_SUBMIT.values())
_EXPLICIT_JETTY = _STAGED | {"jetty_commit_batch", "jetty_wait_transport", "jetty_release", "jetty_poll", "jetty_acquire"}
_TARGET_JETTY = _EXPLICIT_JETTY | {"jetty_commit", "jetty_wait", "jetty_quiet", "jetty_read_signal"}


def verify_jetty_peers(func: tirx.PrimFunc, world_size: int) -> None:
    """Check that each logical rank uses its single outgoing channel."""
    peer_ops = {_PREFIX + op for op in ("remote", "hcomm_quiet", "jetty_quiet")}
    # The image is shared. Substitute rank only in the proof, never in the result.
    for rank in range(world_size):
        analyzer = arith.Analyzer()
        expected = (rank + 1) % world_size

        def check(node):
            name = _op_name(node)
            if name == _PREFIX + "rank":
                return tirx.const(rank, node.dtype)
            if isinstance(node, tirx.Bind) and str(node.var.dtype) == "int32":
                analyzer.bind(node.var, node.value)
            if name in peer_ops:
                peer = analyzer.simplify(node.args[-1])
                if name.endswith("_quiet") and analyzer.can_prove(peer == -1):
                    return
                if not analyzer.can_prove(peer == expected):
                    raise ValueError(f"Jetty cannot prove peer {peer} is the successor {expected} for rank {rank}")

        tirx.stmt_functor.ir_transform(func.body, None, check, ["tirx.Call", "tirx.Bind"])


def _verify_stage(body, allowed, stage):
    def visit(node):
        name = _op_name(node)
        if name.startswith(_PREFIX) and _name(node) not in allowed:
            raise ValueError(f"{stage}: unsupported or misplaced communication op {_name(node)}")

    tirx.stmt_functor.post_order_visit(body, visit)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerDistributedToHcomm")
def lower_distributed_to_hcomm(func, _mod, _ctx):
    """Expand peer/window protocols into the shared channel effects."""

    def rewrite(node):
        if isinstance(node, tirx.Bind):
            call = node.value
            name = _name(call)
            if name in _TRANSFER:
                return tirx.Bind(node.var, _rewrite_call(call, _TRANSFER[name]), call.span)
            if name == "signal_epoch":
                slot, epoch, *deps = call.args
                notify = tirx.Bind(node.var, _call("hcomm_notify", call.dtype, (slot, epoch), call.span), call.span)
                if deps:
                    return tirx.SeqStmt([_stmt("hcomm_release", slot, *deps, span=call.span), notify])
                return notify
        if isinstance(node, tirx.Evaluate):
            call = node.value
            name = _name(call)
            if name == "wait":
                return tirx.Evaluate(_rewrite_call(call, "hcomm_wait_visible"), call.span)
            if name == "wait_signal":
                slot, epoch, *payloads = call.args
                poll = _stmt("hcomm_poll", slot, epoch, span=call.span)
                return tirx.SeqStmt([poll, *(_stmt("hcomm_acquire", r, span=call.span) for r in payloads)]) if payloads else poll
        return None

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.Bind", "tirx.Evaluate"])
    _verify_stage(body, _DESCRIPTORS | _HCOMM_SUBMIT.keys() | _HCOMM_EFFECTS.keys() | _EXPLICIT_JETTY | {"hcomm_read_signal"}, "Hcomm TIR")
    return func.with_body(body)


def _verify_explicit_batches(body):
    """Keep each explicit batch a contiguous, closed schedule on the P0 SQ.

    A new auto-submit cannot ring a doorbell between one of these staged WQEs
    and its commit: ringing the doorbell publishes the entire staged prefix.
    """
    verified = set()
    resolved = {}

    def visit(node):
        if not isinstance(node, tirx.SeqStmt):
            return
        staged = []
        for stmt in node.seq:
            if isinstance(stmt, tirx.Bind) and _name(stmt.value) in _STAGED:
                staged.append(stmt)
            elif isinstance(stmt, tirx.Evaluate) and _name(stmt.value) == "jetty_commit_batch":
                args = stmt.value.args
                if len(args) != 1 or not isinstance(args[0], tirx.IntImm) or args[0].value != 0:
                    raise ValueError("Jetty commit must name EP2 queue slot 0")
                if not 1 <= len(staged) <= 8:
                    raise ValueError("Jetty commit requires a non-empty batch of at most eight requests")
                resolved[stmt.value] = [bind.var for bind in staged]
                verified.update(x.value for x in staged)
                verified.add(stmt.value)
                staged.clear()
            elif staged:
                raise ValueError("Jetty staged requests require a contiguous enqueue/commit batch in one block")
        if staged:
            raise ValueError("Jetty staged requests require a matching commit in the same block")

    tirx.stmt_functor.post_order_visit(body, visit)

    def check(node):
        if _name(node) in _STAGED | {"jetty_commit_batch"} and node not in verified:
            raise ValueError("Jetty staged requests and commit must be statements in the same block")

    tirx.stmt_functor.post_order_visit(body, check)
    return resolved


@tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerDistributedHcommToJetty")
def lower_distributed_hcomm_to_jetty(func, _mod, _ctx):
    """Select Jetty execution for channel TIR and retain user commit boundaries."""
    resolved = _verify_explicit_batches(func.body)

    def rewrite(node):
        if isinstance(node, tirx.Bind):
            op = _HCOMM_SUBMIT.get(_name(node.value))
            if op is not None:
                return tirx.SeqStmt(
                    [
                        tirx.Bind(node.var, _rewrite_call(node.value, op), node.value.span),
                        _stmt("jetty_commit", node.var, span=node.value.span),
                    ]
                )
        if isinstance(node, tirx.Evaluate):
            if node.value in resolved:
                return _stmt("jetty_commit_batch", *resolved[node.value], span=node.value.span)
            op = _HCOMM_EFFECTS.get(_name(node.value))
            if op is not None:
                return tirx.Evaluate(_rewrite_call(node.value, op), node.value.span)
        return None

    def lower_expr(node):
        if _name(node) == "hcomm_read_signal":
            return _rewrite_call(node, "jetty_read_signal")
        return rewrite(node)

    body = tirx.stmt_functor.ir_transform(func.body, None, lower_expr, ["tirx.Bind", "tirx.Evaluate", "tirx.Call"])
    _verify_stage(body, _DESCRIPTORS | _TARGET_JETTY, "Jetty target TIR")
    return func.with_body(body).with_attr("tl.distributed.jetty", True)
