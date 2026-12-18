"""Validate collective layouts and a statically ordered MC2 schedule."""

from dataclasses import dataclass

import tvm
from tvm import arith, tirx

from .distributed import _name

_COMMIT = "mc2_commit"
_WAIT = "mc2_wait"


def _layout(op, world):
    """Validate one prepare and return (repeat, auto_commit)."""
    name = _name(op)
    analyzer = arith.Analyzer()

    def count(region):
        n = analyzer.simplify(region.args[2])
        if not isinstance(n, tirx.IntImm) or n.value <= 0:
            raise ValueError("MC2 requires positive static region sizes")
        return n.value

    args = op.args
    if name == "mc2_all_gather":
        nx, ny = count(args[0]), count(args[1])
        ranks = analyzer.simplify(args[2])
        if not isinstance(ranks, tirx.IntImm) or not 2 <= ranks.value <= 0xFFFFFFFF:
            raise ValueError("MC2 AllGather requires static ranks")
        if ranks.value != world:
            raise ValueError(f"Invalid mc2_all_gather layout for {world} ranks")
        repeat, stride, commit = args[5], args[4], args[6]
        if not isinstance(commit, tirx.IntImm) or str(commit.dtype) != "bool":
            raise ValueError("MC2 AllGather commit must be constant")
        if all(isinstance(v, tirx.IntImm) for v in (args[3], args[4], args[5])):
            sent, pitch, rounds = args[3].value, stride.value, repeat.value
            if sent <= 0 or not 1 <= rounds <= 255 or pitch < 0:
                raise ValueError(f"Invalid mc2_all_gather layout for {world} ranks and repeat={rounds}")
            total = sent * rounds
            effective_pitch = pitch or total
            if total > nx or effective_pitch < total or ny < (ranks.value - 1) * effective_pitch + total:
                raise ValueError(f"Invalid mc2_all_gather layout for {world} ranks and repeat={rounds}")
            return rounds, bool(commit.value)
        return repeat, bool(commit.value)

    nx = count(args[0])
    if name == "mc2_all_to_all_v_write":
        if any(count(t) != world for t in args[1:3]):
            raise ValueError("MC2 byte tables require one entry per rank")
        return 1, False
    ny, k = count(args[1]), int(args[-1])
    if not 1 <= k <= 255:
        raise ValueError("Invalid MC2 repeat")
    if name == "mc2_all_to_all_varlen":
        if any(count(t) != world for t in args[2:6]):
            raise ValueError("MC2 count and displacement tables require one entry per rank")
    else:
        src = world if name in {"mc2_reduce_scatter", "mc2_all_to_all"} else 1
        dst = world if name in {"mc2_all_gather", "mc2_all_to_all"} else 1
        if nx % (src * k) or nx * dst != ny * src or (name == "mc2_all_to_all" and nx != world * k * int(args[2])):
            raise ValueError(f"Invalid {name} layout for {world} ranks and repeat={k}")
    return k, False


@dataclass
class _Request:
    repeat: object
    committed: object
    waited: object
    auto_commit: bool


def _is_static(value):
    return isinstance(value, int) or isinstance(value, tirx.IntImm)


def _static_value(value):
    return value if isinstance(value, int) else int(value.value)


def _expr(value):
    if isinstance(value, int):
        return tirx.const(value, "int64")
    if isinstance(value, tirx.IntImm):
        return tirx.const(int(value.value), "int64")
    if value.dtype == "int64":
        return value
    return tirx.Cast("int64", value)


def _add(a, b):
    if _is_static(a) and _is_static(b):
        return _static_value(a) + _static_value(b)
    return arith.Analyzer().simplify(_expr(a) + _expr(b))


def _le(a, b):
    if _is_static(a) and _is_static(b):
        return _static_value(a) <= _static_value(b)
    return arith.Analyzer().can_prove(_expr(a) <= _expr(b)) or _same(a, b)


def _same(a, b):
    if _is_static(a) and _is_static(b):
        return _static_value(a) == _static_value(b)
    left, right = arith.Analyzer().simplify(_expr(a)), arith.Analyzer().simplify(_expr(b))
    if isinstance(left, tirx.IntImm) and isinstance(right, tirx.IntImm):
        return left.value == right.value
    if arith.Analyzer().can_prove(left == right):
        return True

    def bare(expr):
        checked = tvm.ir.Op.get("tl.ascend_checked_uint64")
        while isinstance(expr, tirx.Cast) or (
            isinstance(expr, tirx.Call) and expr.op.same_as(checked)
        ):
            expr = expr.value if isinstance(expr, tirx.Cast) else expr.args[0]
        return expr

    return tvm.ir.structural_equal(bare(left), bare(right))


def _is_call(stmt, names):
    return isinstance(stmt, (tirx.Bind, tirx.Evaluate)) and _name(stmt.value) in names


def _contains_mc2(stmt):
    found = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op):
            if node.op.name.startswith("tl.distributed.mc2_"):
                found.append(node)

    tirx.stmt_functor.post_order_visit(stmt, visit)
    return bool(found)


def _loop_steps(loop):
    """Expand a serial commit/wait loop for one live request into counted steps."""
    if not isinstance(loop, tirx.For) or loop.kind != tirx.ForKind.SERIAL:
        return []
    body = list(loop.body.seq) if isinstance(loop.body, tirx.SeqStmt) else [loop.body]
    if not body or not all(_is_call(stmt, {_COMMIT, _WAIT}) for stmt in body):
        return []
    token = body[0].value.args[0]
    if any(stmt.value.args[0] != token for stmt in body):
        return []
    return [(stmt, loop.extent) for stmt in body]


def _block_steps(block):
    steps = []
    for stmt in block.seq:
        if isinstance(stmt, tirx.For):
            loop = _loop_steps(stmt)
            if loop:
                steps.extend(loop)
            elif _contains_mc2(stmt):
                return None
        elif _is_call(stmt, {_COMMIT, _WAIT}):
            steps.append((stmt, None))
        elif isinstance(stmt, tirx.Bind) and _name(stmt.value).startswith("mc2_"):
            steps.append((stmt, None))
        elif _contains_mc2(stmt):
            return None
    return steps


def _collect_blocks(node, nested, blocks):
    if isinstance(node, tirx.SeqStmt):
        if not nested:
            blocks.append(node)
            for child in node.seq:
                _collect_blocks(child, False, blocks)
    elif isinstance(node, tirx.For):
        _collect_blocks(node.body, node.kind != tirx.ForKind.THREAD_BINDING, blocks)
    elif isinstance(node, tirx.While):
        _collect_blocks(node.body, True, blocks)
    elif isinstance(node, tirx.IfThenElse):
        _collect_blocks(node.then_case, True, blocks)
        if node.else_case is not None:
            _collect_blocks(node.else_case, True, blocks)
    elif hasattr(node, "block"):
        _collect_blocks(node.block, nested, blocks)
    elif hasattr(node, "body"):
        _collect_blocks(node.body, nested, blocks)


def verify_mc2_protocol(body, world):
    """Return the ordered prepare list for host-side tiling and group agreement."""
    plan, verified, calls, blocks = [], set(), set(), []

    def find_calls(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, tvm.ir.Op):
            if node.op.name.startswith("tl.distributed.mc2_"):
                calls.add(node)

    _collect_blocks(body, False, blocks)
    tirx.stmt_functor.post_order_visit(body, find_calls)

    for block in blocks:
        steps = _block_steps(block)
        if not steps:
            continue
        live, order = {}, []
        for stmt, extent in steps:
            call = stmt.value
            kind = _name(call)
            verified.add(call)
            if kind not in {_COMMIT, _WAIT}:
                if not isinstance(stmt, tirx.Bind):
                    raise ValueError("MC2 preparation requires a Work binding")
                repeat, auto_commit = _layout(call, world)
                live[stmt.var] = _Request(repeat, repeat if auto_commit else 0, 0, auto_commit)
                order.append(stmt.var)
                plan.append(kind)
                if len(plan) > 63:
                    raise ValueError("MC2 supports up to 63 requests in one launch")
                continue
            work = call.args[0]
            if work not in live:
                raise ValueError("MC2 Prepare -> Commit -> Wait must use the same live Work in one block")
            request = live[work]
            amount = 1 if extent is None else extent
            if kind == _COMMIT:
                if request.auto_commit or not _le(_add(request.committed, amount), request.repeat):
                    raise ValueError(
                        "MC2 Work needs exactly repeat commits and waits in the same block for every round"
                    )
                request.committed = _add(request.committed, amount)
            else:
                if not order or order[0] != work:
                    raise ValueError("MC2 Prepare -> Commit -> Wait must wait in request order")
                if not _le(_add(request.waited, amount), request.committed):
                    raise ValueError(
                        "MC2 Prepare -> Commit -> Wait round count must match repeat and cannot wait before commit"
                    )
                request.waited = _add(request.waited, amount)
                if _same(request.waited, request.repeat):
                    order.pop(0)
                    del live[work]
        for request in live.values():
            if not (_same(request.committed, request.repeat) and _same(request.waited, request.repeat)):
                raise ValueError("MC2 Work needs exactly repeat commits and waits in the same block for every round")
        if order:
            raise ValueError("MC2 Prepare -> Commit -> Wait must complete every request in one block")

    if calls != verified:
        raise ValueError("MC2 calls must be unconditional and statically unrolled")
    if not plan:
        raise ValueError("MC2 requires Prepare -> Commit -> Wait in one block")
    return tuple(plan)
