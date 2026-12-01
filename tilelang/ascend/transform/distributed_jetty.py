"""Plan TD operations, then legalize the plan to a two-rank AIV Jetty.

Run after ordinary Ascend lowering, on a single device PrimFunc. This pilot
does not infer a queue topology or allow opaque legacy AIN polling.
"""

from tvm import ir, tirx

from .distributed_p0 import _op_name, _PREFIX


def _call(name, dtype, args, span=None):
    return tirx.Call(dtype, ir.Op.get(_PREFIX + name), list(args), span=span)


def _rewrite_call(node, name):
    return _call(name, node.dtype, node.args, node.span)


_PLAN = {
    "get": "plan_read",
    "put": "plan_write",
    "wait": "plan_wait",
    "signal_epoch": "plan_publish",
    "wait_signal": "plan_receive",
}


@tirx.transform.prim_func_pass(opt_level=0, name="tl.PlanDistributedJetty")
def plan_distributed_jetty(func, _mod, _ctx):
    """The plan keeps region effects and all dependency tokens explicit."""

    def rewrite(node):
        name = _op_name(node)
        if not name.startswith(_PREFIX):
            return None
        op = name.removeprefix(_PREFIX)
        if op in {"region", "remote", "rank", "world_size"}:
            return None
        if op not in _PLAN:
            raise ValueError(f"Jetty does not accept legacy or unplanned TD op {op}")
        return _rewrite_call(node, _PLAN[op])

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.Call"])
    return func.with_body(body)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerDistributedJetty")
def lower_distributed_jetty(func, _mod, _ctx):
    """P0: publish each enqueue immediately; CQ completion is distinct."""

    def stmt(name, *args):
        return tirx.Evaluate(_call("jetty_" + name, "void", args))

    def rewrite(node):
        if isinstance(node, tirx.Bind):
            name = _op_name(node.value).removeprefix(_PREFIX)
            call = node.value
            if name in {"plan_read", "plan_write"}:
                op = "jetty_read" if name == "plan_read" else "jetty_write"
                return tirx.SeqStmt([tirx.Bind(node.var, _rewrite_call(call, op)), stmt("commit", node.var)])
            if name == "plan_publish":
                slot, epoch, *deps = call.args
                # Release is a distinct target command, not a generic CQ wait.
                return tirx.SeqStmt(
                    [
                        *([stmt("release", slot, *deps)] if deps else []),
                        tirx.Bind(node.var, _call("jetty_signal", call.dtype, (slot, epoch), call.span)),
                        stmt("commit", node.var),
                    ]
                )
        if isinstance(node, tirx.Evaluate):
            name = _op_name(node.value).removeprefix(_PREFIX)
            if name == "plan_wait":
                return tirx.Evaluate(_rewrite_call(node.value, "jetty_wait"))
            if name == "plan_receive":
                slot, epoch, *payloads = node.value.args
                seq = [stmt("poll", slot, epoch), *(stmt("acquire", region) for region in payloads)]
                return tirx.SeqStmt(seq) if len(seq) > 1 else seq[0]
        return None

    body = tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.Bind", "tirx.Evaluate"])

    def check(node):
        if _op_name(node).startswith(_PREFIX + "plan_"):
            raise ValueError("Jetty plans require statement-position communication and bound requests")

    tirx.stmt_functor.post_order_visit(body, check)
    return func.with_body(body).with_attr("tl.distributed.jetty", True)
