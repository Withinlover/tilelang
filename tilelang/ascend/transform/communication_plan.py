"""Check static AIV communication sites and describe the verified device plan."""

from contextlib import contextmanager
from contextvars import ContextVar

from tvm import DataType, ir, tirx

from .distributed import _COMM_OPS, _name, _op_name, preserves_order

_TEAM = {
    "tl.ascend_team_get": "tl.ascend_comm_read",
    "tl.ascend_team_put": "tl.ascend_comm_write",
    "tl.ascend_team_put_value": "tl.ascend_comm_write_value",
    "tl.ascend_team_put_with_notify": "tl.ascend_comm_write_with_notify",
    "tl.ascend_team_flush": "tl.ascend_comm_commit",
    "tl.ascend_team_drain": "tl.ascend_comm_drain",
    "tl.ascend_team_wait": "tl.ascend_comm_wait_flag",
}
_LOWER = {name.removesuffix("_impl"): name for name in _COMM_OPS}
_AIV = set(_TEAM) | set(_LOWER) | set(_COMM_OPS) | {"tl.distributed.v3_pull", "tl.distributed.v3_read_signal"}
_STAGES = ContextVar("ascend_communication_stages", default=None)


@contextmanager
def capture_stages():
    """Collect only serializable summaries for this single-kernel compilation."""
    stages = {}
    token = _STAGES.set(stages)
    try:
        yield stages
    finally:
        _STAGES.reset(token)


def _sites(body, *, observe=None):
    """Keep lexical occurrences, including separate uses of a shared Call."""
    sites = []
    guards, loops, cores = [], [], ["vector"]
    types = ["tirx.Call", "tirx.IfThenElse", "tirx.For", "tirx.While"]
    addresses = set()
    if observe is not None:
        types.extend(["tirx.SBlock", "tirx.AttrStmt", "tirx.BufferLoad"])

    def walk(stmt):
        tirx.stmt_functor.ir_transform(stmt, enter, leave, types)

    def enter(node):
        if observe is not None and _op_name(node) == "tirx.address_of":
            addresses.add(node.args[0].id_)
        if isinstance(node, tirx.IfThenElse):
            walk(tirx.Evaluate(node.condition))
            guards.append(node.condition)
            walk(node.then_case)
            if node.else_case is not None:
                guards[-1] = tirx.Not(node.condition)
                walk(node.else_case)
            guards.pop()
            return node
        if isinstance(node, tirx.While):
            if observe is not None:
                observe(node, None, guards, loops, cores[-1])
            walk(tirx.Evaluate(node.condition))
            guards.append(node.condition)
            walk(node.body)
            guards.pop()
            return node
        if isinstance(node, tirx.For):
            loops.append((node.loop_var, node.min, node.extent, node.step))
            if observe is not None and node.kind != tirx.ForKind.SERIAL:
                observe(node, None, guards, loops, cores[-1])
        if isinstance(node, tirx.SBlock) and node.name_hint in ("CUBE", "VECTOR"):
            cores.append(node.name_hint.lower())

    def leave(node):
        if isinstance(node, tirx.For):
            loops.pop()
        elif isinstance(node, tirx.SBlock) and node.name_hint in ("CUBE", "VECTOR"):
            cores.pop()
        elif isinstance(node, tirx.BufferLoad):
            if node.id_ not in addresses and node.buffer.scope() == "global":
                observe(node, None, guards, loops, cores[-1])
        elif isinstance(node, (tirx.Call, tirx.AttrStmt)):
            index = None
            if _op_name(node) in _AIV:
                index = len(sites)
                sites.append((node, tuple(guards), tuple(loops)))
            if observe is not None:
                observe(node, index, guards, loops, cores[-1])

    walk(body)
    return sites


def snapshot(mod):
    return {gv.name_hint: _sites(f.body) for gv, f in mod.functions.items() if isinstance(f, tirx.PrimFunc) and preserves_order(f)}


def check_stage(before, mod, stage):
    """Compare adjacent passes only. Unrolling between boundaries can change site counts."""
    after = snapshot(mod)
    if before.keys() != after.keys():
        raise ValueError(f"{stage} changed the set of ordered communication functions")
    for func, original in before.items():
        current = after[func]
        if len(original) != len(current):
            raise ValueError(f"{func}: {stage} changed communication site count from {len(original)} to {len(current)}")
        for i, ((src, *scope), (dst, *new_scope)) in enumerate(zip(original, current)):
            name = _op_name(src)
            args = list(src.args)
            if stage == "expanded" and name in _TEAM:
                name = _TEAM[name]
                if name == "tl.ascend_comm_drain":
                    args.append(tirx.const(1, "int32"))
                args.append(tirx.Call("handle", ir.Op.get("tl.distributed.context"), []))
            elif stage == "lowered":
                name = _LOWER.get(name, name)
            if _op_name(dst) != name or src.dtype != dst.dtype:
                raise ValueError(f"{func}: {stage} changed communication site #{i}, expected {name}, got {_op_name(dst)}")
            if not ir.structural_equal(args, dst.args):
                raise ValueError(f"{func}: {stage} changed communication site #{i} ({name}) operands")
            if not ir.structural_equal(scope, new_scope):
                raise ValueError(f"{func}: {stage} changed communication site #{i} ({name}) control flow")
        stages = _STAGES.get()
        if stages is not None:
            if stage == "expanded":
                stages["prepared"] = [str(_op_name(call)) for call, *_ in original]
            stages[stage] = [str(_op_name(call)) for call, *_ in current]


def _check_export(sites, calls, commits, drains):
    """Allow exactly two operand changes at export, batch tail and drain handoff."""
    if len(sites) != len(calls):
        raise ValueError("AIV export changed the communication site count")
    # Each explicit batch has exactly one tail. Reconstruct it from the
    # matched requests, independently of the rewritten device modes.
    last_request = {commit: request for request, commit in commits.items()}
    tails = set(last_request.values())
    read_drains = {done for request, done in drains.items() if _name(request) == "v3_read"}
    for i, (op, _, _) in enumerate(sites):
        original = calls[i]
        expected = list(original.args)
        if original in tails:
            expected[4] = tirx.const(2, "int32")
        if _name(original) == "v3_drain":
            expected[3] = tirx.const(int(original in read_drains), "int32")
        if not original.op.same_as(op.op) or not ir.structural_equal(expected, op.args):
            raise ValueError(f"AIV export changed communication site #{i} ({_name(original)}) or its completion mode")


def describe_sites(body, calls, commits, drains, unresolved, analyzer):
    """Read rewritten device operands and link requests using the verifier's actual matches."""
    indices = {op: i for i, op in enumerate(calls)}
    sites = _sites(body)
    _check_export(sites, calls, commits, drains)

    def scalar(expr):
        value = analyzer.simplify(expr)
        # TVM's expression printer can return an FFI String subclass. Keep
        # native Python values only, including when the artifact is copied.
        return int(value) if isinstance(value, tirx.IntImm) else str(value)[:]

    def region(arg, access):
        base, offset, count, _ = arg.args
        dtype = base.type_annotation.element_type.dtype
        width = DataType(dtype).bits // 8
        return dict(buffer=base.name, dtype=str(dtype), access=access, byte_offset=scalar(offset * width), nbytes=scalar(count * width))

    allocations = {}

    def ub_pointer(ptr):
        load = ptr.args[0]
        buf = load.buffer
        offset = buf.offset_of(load.indices)[0]
        index = allocations.setdefault(buf.data, len(allocations))
        return dict(
            buffer=buf.data.name or f"ub_{index}",
            allocation=index,
            scope=str(buf.scope()),
            byte_offset=scalar(offset * (DataType(buf.dtype).bits // 8)),
        )

    result = []
    for i, (op, guards, loops) in enumerate(sites):
        original = calls[i]
        name = _name(op)
        args = op.args
        kind = {"v3_wait": "wait_until", "v3_read_signal": "atomic_load"}.get(name, name.removeprefix("v3_"))
        site = dict(id=i, kind=kind, protocol="ub_mem" if kind == "pull" else "ub_ctp")
        if original in unresolved:
            site["unresolved_accesses"] = unresolved[original]
        if op.span is not None:
            site["source"] = dict(file=str(op.span.source_name.name), line=int(op.span.line))
        site["guards"] = [scalar(cond) for cond in guards]
        site["loops"] = [
            dict(var=var.name, min=scalar(lo), extent=scalar(n), step=1 if step is None else scalar(step)) for var, lo, n, step in loops
        ]
        if kind == "pull":
            remote, peer = args[0].args
            site.update(peer=scalar(peer), remote=region(remote, "read"))
            site["local"] = dict(**ub_pointer(args[1]), access="write", nbytes=site["remote"]["nbytes"])
        elif kind in ("wait_until", "atomic_load"):
            site["signal"] = region(args[0], "read")
            if kind == "wait_until":
                site["epoch"] = scalar(args[1])
        else:
            site.update(workspace=ub_pointer(args[0]), lane=scalar(args[1]))
            if kind in ("commit", "drain"):
                site["peer"] = scalar(args[2])
                if kind == "drain":
                    site["reads"] = bool(int(args[3]))
            else:
                remote, peer = args[2].args
                site.update(peer=scalar(peer), remote=region(remote, "read" if kind == "read" else "write"))
                site["commit_id"] = indices[commits[original]] if original in commits else None
                site["drain_id"] = indices[drains[original]]
                site["mode"] = ("staged", "immediate", "tail")[int(args[4])] if kind in ("read", "write") else "immediate"
                if kind == "write_value":
                    site["value"] = scalar(args[3])
                else:
                    site["local"] = region(args[3], "write" if kind == "read" else "read")
                if kind == "write_notify":
                    site.update(signal=region(args[4].args[0], "write"), epoch=scalar(args[5]))
        result.append(site)
    return tuple(result)
