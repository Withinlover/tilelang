"""Bounded static verification of one Ascend mesh launch, before device codegen."""

from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from itertools import groupby, product
from math import prod

from tvm import DataType, arith, tirx

from .communication_plan import _sites
from .distributed import _name, preserves_order

# These are analysis limits, not device or DSL restrictions.
_LIMIT = 4096
_SIGNALS = {"v3_wait": "wait_until", "v3_write_value": "write_value", "v3_write_notify": "write_notify"}
_LOCAL = {
    "tl.ascend_copy_gm_to_cbuf": "gm_to_l1",
    "tl.ascend_gemm_l1": "gemm",
    "tl.ascend_copy_matrix_cc_to_gm": "l0c_to_gm",
    "tl.ascend_copy_gm_to_ubuf": "gm_to_ub",
    "tl.ascend_copy_ubuf_to_gm": "ub_to_gm",
    "tl.ascend_read_gm_bypass_dcache": "scalar_load",
    "tl.ascend_cross_core_set_flag": "cross_set",
    "tl.ascend_cross_core_wait_flag": "cross_wait",
    "tl.ascend_set_flag": "set_flag",
    "tl.ascend_wait_flag": "wait_flag",
    "tl.ascend_pipe_barrier": "barrier",
}


class _Unresolved(Exception):
    """A dynamic trace cannot support a closed-world conclusion."""


def _instances(kernel, world, sites=None, *, queues_only=False):
    """Specialize by Var identity. Before splitting, only expand signal operations."""
    events, axes = [], {}
    grid = []
    analyzer = arith.Analyzer()
    values = {}
    budget = _LIMIT
    unsupported = []

    def observe(op, site, guards, loops, core):
        if isinstance(op, tirx.AttrStmt):
            if op.attr_key == "thread_extent":
                if op.node.thread_tag == "blockIdx.x":
                    axes[op.node.var] = True
                    grid.append(op.value)
                elif op.node.thread_tag == "cthread":
                    if not analyzer.can_prove(op.value == 1):
                        unsupported.append("Multiple AIV issuers per block")
                    axes[op.node.var] = False
        elif isinstance(op, (tirx.For, tirx.While)):
            unsupported.append("Non-serial or data-dependent loop")
        elif isinstance(op, tirx.BufferLoad) or site is not None or _name(op) in _LOCAL:
            if sites is None and _name(op) not in _SIGNALS:
                return
            if queues_only and (site is None or "workspace" not in sites[site]):
                return
            events.append((op, site, tuple(guards), tuple(loops), core))

    _sites(kernel.body, observe=observe)
    if unsupported:
        raise _Unresolved(unsupported[0])
    if sites is None:
        if len(grid) != 1 or not isinstance(grid[0], tirx.IntImm):
            raise _Unresolved("Unknown block grid before device split")
        blocks = int(grid[0])
    else:
        blocks = int(kernel.attrs["thread_extent"]["blockIdx.x"])
    if world * blocks > _LIMIT:
        raise _Unresolved("Rank and block expansion exceeds the analysis limit")

    def resolve(node):
        if isinstance(node, tirx.Var):
            if node in values:
                return tirx.const(values[node], node.dtype)
        elif _name(node) == "rank":
            return tirx.const(rank, node.dtype)
        elif _name(node) == "world_size":
            return tirx.const(world, node.dtype)
        elif _name(node) in ("tirx.bitwise_and", "tirx.shift_right"):
            # LowerIntrin implements power-of-two remainder and division this way.
            a, b = (analyzer.simplify(arg) for arg in node.args)
            if isinstance(a, tirx.IntImm) and isinstance(b, tirx.IntImm):
                value = int(a) & int(b) if _name(node) == "tirx.bitwise_and" else int(a) >> int(b)
                return tirx.const(value, node.dtype)
        elif _name(node) == "tl.ascend_checked_uint64":
            return tirx.Cast("uint64", node.args[0])

    def integer(expr):
        if isinstance(expr, tirx.IntImm):
            return int(expr)
        stmt = tirx.stmt_functor.ir_transform(tirx.Evaluate(expr), None, resolve, ["tirx.Var", "tirx.Call"])
        value = analyzer.simplify(stmt.value)
        if not isinstance(value, tirx.IntImm):
            raise _Unresolved(f"Dynamic expression on rank {rank}, block {block}: {value}")
        return int(value)

    def expand(entries, depth, iteration):
        nonlocal budget

        def loop_id(entry):
            loops = entry[3]
            return loops[depth][0].id_ if depth < len(loops) else None

        for key, group in groupby(entries, key=loop_id):
            if key is not None:
                body = list(group)
                var, lo, extent, step = body[0][3][depth]
                count = integer(extent)
                if count > budget:
                    raise _Unresolved("Loop expansion exceeds the analysis limit")
                budget -= count
                start, stride = integer(lo), 1 if step is None else integer(step)
                for i in range(count):
                    values[var] = start + i * stride
                    yield from expand(body, depth + 1, iteration + [values[var]])
                del values[var]
                continue
            for op, site, guards, _, core in group:
                budget -= 1
                if budget < 0:
                    raise _Unresolved("Communication trace exceeds the analysis limit")
                if all(integer(cond) for cond in guards):
                    if sites is None:
                        kind, args = _SIGNALS[_name(op)], op.args
                    elif isinstance(op, tirx.BufferLoad):
                        kind, args = "cached_load", (op,)
                    else:
                        kind, args = sites[site]["kind"] if site is not None else _LOCAL[_name(op)], op.args
                    node = dict(rank=rank, block=block, core=core, iteration=iteration, site=site, kind=kind)
                    yield node, args, integer

    for rank, block in product(range(world), range(blocks)):  # noqa: B007 - rank is captured by resolve
        values.update({var: block if is_block else 0 for var, is_block in axes.items()})
        yield from expand(events, 0, [])


def _region(arg, integer):
    base, offset, count, _ = arg.args
    width = DataType(base.type_annotation.element_type.dtype).bits // 8
    return base, dict(buffer=base.name, byte_offset=integer(offset) * width, nbytes=integer(count) * width)


def _signal(node, args, integer):
    if node["kind"] == "wait_until":
        flag, epoch = args[:2]
        dst = node["rank"]
    else:
        target, epoch = args[4:6] if node["kind"] == "write_notify" else args[2:4]
        flag, peer = target.args
        dst = integer(peer)
    base, signal = _region(flag, integer)
    node.update(signal=signal, epoch=integer(epoch))
    return dst, base, signal["byte_offset"]


def _internal_waits(func):
    """Every wait must have exactly one publisher in this mesh launch."""
    world = prod(int(n) for n in func.attrs["tl.distributed.mesh_shape"])
    publishers, waits = Counter(), set()
    try:
        for node, args, integer in _instances(func, world):
            key = _signal(node, args, integer)
            token = (*key, node["epoch"])
            if node["kind"] == "wait_until":
                waits.add(token)
            else:
                publishers[token] += 1
    except _Unresolved:
        return False
    return all(publishers[token] == 1 for token in waits)


@tirx.transform.prim_func_pass(opt_level=0, name="tl.AnnotatePeerWrites")
def annotate_peer_writes(func, _mod, _ctx):
    """Pass the complete set of externally writable storage to the scalar rewriter."""
    if not preserves_order(func) or "tl.distributed.mesh_shape" not in func.attrs:
        return func
    if func.attrs.get("tl.non_restrict_params") or not func.attrs.get("tirx.noalias", True):
        return func

    # Mesh arguments are distinct at launch. A view retains its storage Var
    # across flattening. Unknown pointer bindings invalidate this assumption.
    parameters = {buf.data for buf in func.buffer_map.values()}
    writes = {}
    wait = opaque = False

    def visit(node):
        nonlocal wait, opaque
        if isinstance(node, tirx.Bind) and node.var.dtype == "handle":
            opaque = True
        elif isinstance(node, tirx.Call):
            name = _name(node)
            if name == "region":
                base, _, _, access = node.args
                if base not in parameters or not isinstance(access, tirx.IntImm):
                    opaque = True
                elif int(access) & 2:
                    # Includes read destinations, remote puts, notifications
                    # and control words. Use the same set on every rank.
                    writes[base] = None
            elif name == "v3_wait":
                wait = True
            elif name.startswith(("mc2_", "tl.atomic_")) or name in ("tirx.call_extern", "tl.ascend_control_store"):
                opaque = True

    tirx.stmt_functor.post_order_visit(func.body, visit)
    if opaque or not writes or (wait and not _internal_waits(func)):
        return func
    return func.with_attr("tl.comm.peer_writes", list(writes))


def _local(ptr, integer):
    load = ptr if isinstance(ptr, tirx.BufferLoad) else ptr.args[0]
    buf = load.buffer
    width = DataType(buf.dtype).bits // 8
    return buf.data, dict(buffer=buf.data.name, byte_offset=integer(buf.offset_of(load.indices)[0]) * width, nbytes=width)


def _overlap(a, b):
    delta = a["byte_offset"] - b["byte_offset"]
    return -a["nbytes"] < delta < b["nbytes"]


def analyze_dependencies(kernel, world, sites):
    """Build a per-issuer graph. Only matched publications can satisfy remote waits."""
    nodes, edges, unknown = [], [], []
    if not sites:
        return {}
    result = dict(nodes=nodes, edges=edges, unverified=unknown)
    previous, pending, flags = {}, defaultdict(list), defaultdict(list)
    publications, waits = defaultdict(list), []
    readers, writes = defaultdict(list), defaultdict(list)
    parents = defaultdict(set)
    completions = {}
    producers = {}
    barriers, issued, handoffs = {}, {}, {}
    gm_sources, gm_uses = defaultdict(list), defaultdict(list)

    def link(src, dst, kind):
        edges.append(dict(source=src, target=dst, kind=kind))
        parents[dst].add(src)

    def local_data(issuer, base, area, idx, pipe):
        src = producers.get((issuer, base, area["byte_offset"]))
        if src is None:
            return
        if nodes[src]["access"]["nbytes"] != area["nbytes"]:
            unknown.append(f"Partial local transfer at node #{idx} from #{src}")
            return
        link(src, idx, "local_data")
        if max(barriers.get(issuer, -1), handoffs.get((issuer, pipe), -1)) < src:
            unknown.append(f"Missing {pipe} handoff at node #{idx} from #{src}")

    def trace():
        for node, args, integer in _instances(kernel, world, sites):
            idx = len(nodes)
            node["id"] = idx
            nodes.append(node)
            rank, block, core = node["rank"], node["block"], node["core"]
            kind, site = node["kind"], node["site"]
            issuer = (rank, block, core)
            if issuer in previous:
                link(previous[issuer], idx, "order")
            previous[issuer] = idx
            if site is not None:
                for req, role in pending.pop((issuer, site), ()):
                    link(req, idx, role)
                    if role == "local_completion":
                        completions[req] = idx
                for field, role in (("commit_id", "submit"), ("drain_id", "local_completion")):
                    if sites[site].get(field) is not None:
                        pending[issuer, sites[site][field]].append((idx, role))
                if "unresolved_accesses" in sites[site]:
                    unknown.extend(sites[site]["unresolved_accesses"])

            if kind in ("read", "write", "write_notify", "write_value", "pull"):
                remote, peer = args[0 if kind == "pull" else 2].args
                node["peer"] = integer(peer)
                if not 0 <= node["peer"] < world or node["peer"] == rank:
                    raise ValueError(f"Invalid peer {node['peer']} on rank {rank} at site #{site}")
                if kind in ("write", "write_notify", "read", "pull"):
                    base, node["payload"] = _region(remote, integer)
                if kind in ("write", "write_notify"):
                    writes[node["peer"], base].append(idx)
                elif kind in ("read", "pull"):
                    readers[node["peer"], base].append(idx)
                if kind == "pull":
                    base, area = _local(args[1], integer)
                    area["nbytes"] = node["payload"]["nbytes"]
                    node["access"] = area
                    producers[issuer, base, area["byte_offset"]] = idx

            if kind in ("write_notify", "write_value", "wait_until"):
                key = _signal(node, args, integer)
                if kind != "wait_until" and key[0] != node["peer"]:
                    raise ValueError(f"Notification and payload peers differ at site #{site}")
                if kind == "wait_until":
                    waits.append((idx, key))
                else:
                    publications[key].append(idx)
            if kind in ("write", "write_notify"):
                base, area = _region(args[3], integer)
                node["access"] = area
                readers[rank, base].append(idx)
                local_data(issuer, base, area, idx, "MTE3_S")
                gm_uses[rank, block, base, area["byte_offset"], "cube"].append(idx)
            elif kind == "ub_to_gm":
                if integer(args[3]) == 1:
                    ub, source = _local(args[1], integer)
                    base, area = _local(args[0], integer)
                    area["nbytes"] = integer(args[4])
                    node["access"] = area
                    source["nbytes"] = area["nbytes"]
                    local_data(issuer, ub, source, idx, "MTE2_MTE3")
                    producers[issuer, base, area["byte_offset"]] = idx
                    gm_sources[rank, block, base, area["byte_offset"], core].append(idx)
                else:
                    unknown.append(f"Strided local transfer at node #{idx}")
            elif kind in ("gm_to_l1", "l0c_to_gm"):
                # Matrix layout and padding do not imply a contiguous byte range.
                base, start = _local(args[1 if kind == "gm_to_l1" else 0], integer)
                offset = start["byte_offset"]
                node.update(buffer=base.name, byte_offset=offset)
                if kind == "gm_to_l1":
                    gm_uses[rank, block, base, offset, "vector"].append(idx)
                else:
                    gm_sources[rank, block, base, offset, core].append(idx)
            elif kind in ("scalar_load", "cached_load", "gm_to_ub"):
                base, area = _local(args[1 if kind == "gm_to_ub" else 0], integer)
                if kind == "gm_to_ub":
                    ub, dest = _local(args[0], integer)
                    producers.pop((issuer, ub, dest["byte_offset"]), None)
                    if integer(args[3]) != 1:
                        unknown.append(f"Strided payload read at node #{idx}")
                        continue
                    area["nbytes"] = integer(args[4])
                node["access"] = area
                readers[rank, base].append(idx)
            elif kind in ("cross_set", "cross_wait"):
                mode, flag = integer(args[0]), integer(args[2])
                if mode != 4:
                    raise _Unresolved(f"Unsupported cross-core flag mode {mode}")
                producer = core if kind == "cross_set" else ("cube" if core == "vector" else "vector")
                node.update(flag=flag, pipe=str(args[1].value))
                flags[rank, block, producer, flag, "cross_core"].append(idx)
            elif kind in ("set_flag", "wait_flag"):
                node.update(pipe=str(args[0].value), flag=integer(args[1]))
                flags[rank, block, core, node["pipe"], node["flag"], "pipe"].append(idx)
                key = (issuer, node["pipe"], node["flag"])
                if kind == "set_flag":
                    issued[key] = idx
                elif key in issued:
                    handoffs[issuer, node["pipe"]] = issued.pop(key)
            elif kind == "barrier":
                node["pipe"] = str(args[0].value)
                if node["pipe"] == "PIPE_ALL":
                    barriers[issuer] = idx

    try:
        trace()
    except _Unresolved as exc:
        # A partial world can falsely suggest a missing producer or a cycle.
        return dict(nodes=[], edges=[], unverified=[str(exc)])

    cross = defaultdict(list)
    for key, group in flags.items():
        sets = [i for i in group if nodes[i]["kind"] in ("set_flag", "cross_set")]
        gets = [i for i in group if nodes[i]["kind"] in ("wait_flag", "cross_wait")]
        if len(sets) != len(gets):
            unknown.append(f"Unmatched {key[-1]} flag at node #{group[0]}")
        else:
            for src, dst in zip(sets, gets):
                link(src, dst, key[-1])
                if key[-1] == "cross_core":
                    cross[key[:3]].append((src, dst))

    # A matched flag must bracket the GM handoff on the two issuing cores.
    # Lexical order *between* the CUBE and VECTOR scopes carries no meaning.
    for key, uses in gm_uses.items():
        sources = gm_sources.get(key)
        if not sources:
            continue
        rank, block, base, _, core = key
        pipe = "PIPE_FIX" if core == "cube" else "PIPE_MTE3"
        for use in uses:
            if len(sources) == 1 and any(
                sources[0] < src and dst < use and nodes[src]["pipe"] == pipe for src, dst in cross[rank, block, core]
            ):
                link(sources[0], use, "handoff")
            else:
                unknown.append(f"Unverified cross-core handoff for {base.name} at node #{use}")

    matches = defaultdict(list)
    for idx, key in waits:
        rank, base, offset = key
        epoch = nodes[idx]["epoch"]
        publishers = publications.get(key, ())
        candidates = [p for p in publishers if nodes[p]["epoch"] == epoch]
        if not publishers and not any(k[1].same_as(base) for k in publications):
            unknown.append(f"No in-kernel publisher for {base.name} on rank {rank}, possible external signal")
        elif not publishers:
            raise ValueError(f"No publisher for signal slot {base.name} byte {offset} on rank {rank}")
        elif not candidates:
            raise ValueError(f"Signal epoch mismatch for {base.name} byte {offset} on rank {rank}, expected {epoch}")
        elif len(candidates) != 1:
            unknown.append(f"Ambiguous publishers for {base.name} on rank {rank}, epoch {epoch}")
        else:
            pub = candidates[0]
            matches[pub].append(idx)
            link(pub, idx, "publish")

    try:
        order = list(TopologicalSorter(parents).static_order())
    except CycleError as exc:
        path = " -> ".join(f"rank {nodes[i]['rank']} block {nodes[i]['block']} {nodes[i]['kind']}" for i in exc.args[1])
        raise ValueError(f"Communication dependency cycle: {path}") from None

    _check_reuse(nodes, parents, order, matches, publications, readers, writes, completions, link, unknown)
    return result


def _check_reuse(nodes, parents, sequence, matches, publications, readers, writes, completions, link, unknown):
    """A new generation needs a path back from the previous reader, not just a sender drain."""
    # Compact transitive predecessor sets for the bounded graph. Do not
    # introduce a dependency until the original graph proves it.
    ancestors = [0] * len(nodes)
    order = {}
    for pos, dst in enumerate(sequence):
        order[dst] = pos
        for src in parents[dst]:
            ancestors[dst] |= ancestors[src] | (1 << src)

    def before(src, dst):
        return bool(ancestors[dst] & (1 << src))

    for pubs in publications.values():
        ordered = sorted(pubs, key=lambda i: order.get(i, -1))
        for first, second in zip(ordered, ordered[1:]):
            if not matches[first] or any(not before(wait, second) for wait in matches[first]):
                unknown.append(f"Signal reuse at node #{second} may overwrite an unobserved epoch")

    for key, pubs in writes.items():
        consumed = defaultdict(list)
        for reader in readers[key]:
            remote = nodes[reader]["kind"] in ("read", "pull")
            area = nodes[reader]["payload" if remote else "access"]
            possible = [p for p in pubs if _overlap(nodes[p]["payload"], area)]
            if not possible:
                continue
            if remote:
                unknown.append(f"Remote read at node #{reader} overlaps a remote write")
                continue
            if nodes[reader]["kind"] == "cached_load":
                unknown.append(f"Cached payload read at node #{reader} lacks a visibility guarantee")
                continue
            if any(nodes[p]["kind"] == "write" for p in possible):
                unknown.append(f"Unnotified write overlaps payload read at node #{reader}")
                continue
            acquired = [(p, wait) for p in possible for wait in matches[p] if before(wait, reader)]
            if not acquired:
                unknown.append(f"No matching acquire before payload read at node #{reader}")
                continue
            pub, wait = max(acquired, key=lambda pair: order[pair[1]])
            payload = nodes[pub]["payload"]
            delta = area["byte_offset"] - payload["byte_offset"]
            if delta < 0 or delta + area["nbytes"] > payload["nbytes"]:
                unknown.append(f"Notification at node #{pub} does not cover payload read at node #{reader}")
                continue
            link(wait, reader, "consume")
            consumed[pub].append(reader)

        ordered = sorted(pubs, key=lambda i: order.get(i, -1))
        for i, pub in enumerate(ordered):
            for nxt in ordered[i + 1 :]:
                if not _overlap(nodes[pub]["payload"], nodes[nxt]["payload"]):
                    continue
                if nodes[pub]["payload"] != nodes[nxt]["payload"]:
                    unknown.append(f"Partially overlapping payloads at nodes #{pub} and #{nxt}")
                    break
                if nodes[nxt]["kind"] == "write" or not matches[pub] or not all(before(w, nxt) for w in matches[pub]):
                    unknown.append(f"Unverified payload reuse at node #{nxt} after publication #{pub}")
                    break
                for reader in consumed[pub]:
                    access = nodes[reader]
                    done = reader
                    if access["kind"] == "gm_to_ub":
                        # MTE2 can outlive its issue. Require a completed barrier
                        # on this issuer before the acknowledgement travels back.
                        done = next(
                            (
                                j
                                for j, event in enumerate(nodes)
                                if event["kind"] == "barrier"
                                and event["pipe"] == "PIPE_ALL"
                                and all(event[k] == access[k] for k in ("rank", "block", "core"))
                                and before(reader, j)
                                and before(j, nxt)
                            ),
                            None,
                        )
                    elif access["kind"] != "scalar_load":
                        done = completions[reader]
                    if done is None or not before(done, nxt):
                        unknown.append(f"Unverified payload reuse at node #{nxt} after read #{reader}")
                    else:
                        link(done, nxt, "reuse")
                break
