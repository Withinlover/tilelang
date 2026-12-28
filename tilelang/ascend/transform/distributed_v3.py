"""Check CommRW completion domains in straight-line TIR before device export."""

from tvm import DataType, arith, ir, tirx

from .distributed import _MANUAL_SYNC_OPS, _name, _op_name

_DATA = {"v3_read", "v3_write", "v3_write_notify", "v3_write_value"}
_CONTROL = {"v3_commit", "v3_drain"}
_CTP = _DATA | _CONTROL
# Read/write operands are (workspace, lane, remote, local, mode, context).
_MODE = 4
# Drain operands are (workspace, lane, peer, reads, context).
_DRAIN_READS = 3
_PUBLIC = {"v3_write_notify": "write", "v3_write_value": "write", "v3_wait": "wait_until", "v3_read_signal": "atomic_load"}


def _lane_count(kernel, analyzer):
    """Prove one issuer per SQ. Only 32 static bx values are possible.

    Specialize block predicates (including bx == 0 and bx < N). When
    a predicate depends on runtime data, check both paths conservatively.
    """
    blocks = int(kernel.attrs["thread_extent"]["blockIdx.x"])
    if not 1 <= blocks <= 32:
        raise ValueError("CommRW supports 1 to 32 blocks")
    bindings = []

    def find_block(node):
        if isinstance(node, tirx.AttrStmt) and node.attr_key == "thread_extent" and node.node.thread_tag == "blockIdx.x":
            bindings.append(node.node.var)

    tirx.stmt_functor.post_order_visit(kernel.body, find_block)
    if blocks > 1 and len(bindings) != 1:
        raise ValueError("Expected one CommRW block binding")
    lanes = 1

    def specialize(expr, bx, env):
        vmap = dict(env)
        if bindings:
            vmap[bindings[0]] = tirx.const(bx, "int32")
        if vmap:
            expr = tirx.stmt_functor.substitute(expr, vmap)
        return analyzer.simplify(expr)

    def check(stmt, active, env):
        if not active:
            return
        nonlocal lanes
        if isinstance(stmt, tirx.SeqStmt):
            local_env = dict(env)
            for item in stmt.seq:
                if isinstance(item, tirx.Bind):
                    local_env[item.var] = tirx.stmt_functor.substitute(item.value, local_env) if local_env else item.value
                    check(tirx.Evaluate(item.value), active, local_env)
                else:
                    check(item, active, local_env)
            return
        if isinstance(stmt, tirx.IfThenElse):
            yes, no = [], []
            for bx in active:
                cond = specialize(stmt.condition, bx, env)
                if not isinstance(cond, tirx.IntImm) or int(cond):
                    yes.append(bx)
                if not isinstance(cond, tirx.IntImm) or not int(cond):
                    no.append(bx)
            check(stmt.then_case, yes, env)
            if stmt.else_case is not None:
                check(stmt.else_case, no, env)
            return

        def visit(node):
            nonlocal lanes
            if isinstance(node, (tirx.SeqStmt, tirx.IfThenElse)):
                check(node, active, env)
                return node
            if isinstance(node, tirx.Call) and _name(node) in _CTP:
                for bx in active:
                    lane = specialize(node.args[1], bx, env)
                    if not isinstance(lane, tirx.IntImm) or int(lane) != bx:
                        raise ValueError("CommRW requires a single SQ owner per lane: use lane=bx or guard lane 0 with bx == 0")
                lanes = max(lanes, max(active) + 1)
            return None

        tirx.stmt_functor.ir_transform(stmt, visit, None, ["tirx.SeqStmt", "tirx.IfThenElse", "tirx.Call"])

    check(kernel.body, range(blocks), {})
    return lanes


def _local_region(op):
    """Only the local GM operand stays live. Inline values are sampled at issue."""
    base, offset, count, _ = op.args[3].args
    width = DataType(base.type_annotation.element_type.dtype).bits // 8
    return base, offset * width, count * width


def _check_local_access(stmt, outstanding, analyzer):
    """Check byte ranges on the split kernel, including scalar DCache bypass and MTE copies."""
    live = [(*_local_region(op), _name(op)) for op in outstanding if _name(op) != "v3_write_value"]
    if not live:
        return

    def position(expr):
        value = analyzer.simplify(expr)
        return int(value) if isinstance(value, tirx.IntImm) else value

    def check(base, start, size, writes, rows=None, stride=None):
        for data, offset, length, kind in live:
            # A put can share its immutable source with other readers.
            if not data.same_as(base) or (not writes and kind != "v3_read"):
                continue
            end = offset + length
            first = start
            row = 0
            if rows is not None and not analyzer.can_prove(rows == 1):
                # Find the first DMA row whose end is past the live start.
                # A flat element count includes gaps and misses later rows.
                row = tirx.max(0, (offset - start - size) // stride + 1)
                first = start + row * stride
            overlap = tirx.all(first < end, first + size > offset)
            if rows is not None:
                overlap = tirx.all(overlap, row < rows, size > 0)
            if analyzer.can_prove(overlap):
                action = "write" if writes else "read"
                raise ValueError(
                    f"Local {action} of {base.name} before T.drain for CommRW {kind[3:]} on bytes [{position(offset)}, {position(end)})"
                )

    def access(node, writes, rows=None, size=None, stride=None):
        buf = node.buffer
        if buf.scope() == "global":
            width = DataType(buf.dtype).bits // 8
            offset = buf.offset_of(node.indices)[0]
            check(buf.data, tirx.Cast("int64", offset) * width, width if size is None else size, writes, rows, stride)

    address_bases = set()

    def visit(node):
        name = _name(node)
        if isinstance(node, (tirx.BufferLoad, tirx.BufferStore)) and node.id_ not in address_bases:
            access(node, isinstance(node, tirx.BufferStore))
        elif name == "tirx.address_of":
            # Only the base denotes an address. Its indices can still load GM.
            address_bases.add(node.args[0].id_)
        elif name in ("tl.ascend_read_gm_bypass_dcache", "tl.ascend_write_gm_bypass_dcache"):
            access(node.args[0].args[0], name == "tl.ascend_write_gm_bypass_dcache")
        elif name in ("v3_read", "v3_write", "v3_write_notify"):
            check(*_local_region(node), name == "v3_read")
        elif name in ("tl.ascend_copy_gm_to_ubuf", "tl.ascend_copy_ubuf_to_gm"):
            # LowerIntrin has replaced tvm_access_ptr by address_of. The
            # original row count, row bytes and GM stride remain on the DMA.
            writes = name == "tl.ascend_copy_ubuf_to_gm"
            gm = node.args[0 if writes else 1].args[0]
            access(gm, writes, node.args[3], node.args[4], node.args[6 if writes else 9])
        return True

    tirx.stmt_functor.pre_order_visit(stmt, visit)


def prepare_aiv_comm(kernel):
    required, verified, tails = set(), set(), set()
    write_only_drains = set()
    operations = []
    analyzer = arith.Analyzer()
    protocols = set()

    def same_domain(a, b):
        def peer(op):
            return op.args[2] if _name(op) in _CONTROL else op.args[2].args[1]

        return (
            ir.structural_equal(a.args[0], b.args[0])
            and analyzer.can_prove(a.args[1] == b.args[1])
            and analyzer.can_prove(peer(a) == peer(b))
        )

    def verify(seq):
        pending, submitted = [], []
        for stmt in seq:
            op = stmt.value if isinstance(stmt, tirx.Evaluate) else None
            name = _name(op)
            if name in _DATA:
                for item in submitted:
                    if ir.structural_equal(item.args[0], op.args[0]) and not same_domain(item, op):
                        raise ValueError("Drain the channel before reusing its workspace for different peers or lanes")
            if (submitted or pending) and isinstance(stmt, (tirx.Evaluate, tirx.Bind, tirx.BufferStore)):
                _check_local_access(stmt, submitted + pending, analyzer)
            if name in {"v3_read", "v3_write"} and int(op.args[_MODE]) == 0:
                pending.append(op)
                continue
            if pending and op is not None and _op_name(op) in _MANUAL_SYNC_OPS:
                continue
            if name == "v3_commit":
                if not 1 <= len(pending) <= 8:
                    raise ValueError("CommRW commit requires 1..8 contiguous staged transfers")
                if not all(same_domain(item, op) for item in pending):
                    raise ValueError("CommRW commit cannot span different peers or workspaces or lanes")
                submitted.extend(pending)
                tails.add(pending[-1])
                verified.update(pending)
                pending.clear()
            elif pending:
                raise ValueError("CommRW staged transfers must be followed by commit in the same block")

            if name == "v3_drain":
                completed = [item for item in submitted if same_domain(item, op)]
                if not completed:
                    raise ValueError("CommRW drain requires a matching submission in the same block")
                if all(_name(item) != "v3_read" for item in completed):
                    write_only_drains.add(op)
                submitted = [item for item in submitted if not same_domain(item, op)]
            elif name in _DATA:
                submitted.append(op)
            elif submitted and not isinstance(stmt, (tirx.Evaluate, tirx.Bind, tirx.BufferStore)):
                raise ValueError("Drain CommRW submissions before leaving straight-line control flow")
            if name in _CTP:
                verified.add(op)
        if submitted:
            raise ValueError("Missing CommRW drain before leaving this block")

    def visit(node):
        if isinstance(node, tirx.SeqStmt):
            verify(node.seq)
        elif isinstance(node, tirx.Call):
            name = _name(node)
            if name in _CTP:
                required.add(node)
                protocols.add("ub_ctp")
            if name == "v3_pull":
                protocols.add("ub_mem")
            if name in {"v3_wait", "v3_read_signal"}:
                protocols.add("ub_ctp")
            if name.startswith("v3_"):
                operations.append(_PUBLIC.get(name, name[3:]))

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    if required != verified:
        raise ValueError("Unclosed CommRW batch, unmatched commit or missing drain")

    def rewrite(node):
        if node in write_only_drains:
            index, value = _DRAIN_READS, 0
        elif node in tails:
            index, value = _MODE, 2
        else:
            return None
        args = list(node.args)
        args[index] = tirx.const(value, "int32")
        return tirx.Call(node.dtype, node.op, args, node.annotations, node.span)

    body = tirx.stmt_functor.ir_transform(kernel.body, None, rewrite, ["tirx.Call"])
    paths = tuple(path for path in ("ub_mem", "ub_ctp") if path in protocols)
    lanes = _lane_count(kernel, analyzer) if required else 1
    return kernel.with_body(body).with_attr("tl.distributed.v3", 1), paths, tuple(operations), lanes
