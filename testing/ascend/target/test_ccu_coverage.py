"""Map standalone DSL entry points to executable cases, IR and native calls."""

import os
import re

import numpy as np
import pytest
from tvm import tirx

from examples.ascend.distributed_v3.ccu_dsl import bandwidth as bw
from tilelang.ascend import language as T
from tilelang.ascend.distributed import CcuGroup, compile_ccu
from tilelang.ascend.distributed.ccu.ir import Move
from tilelang.ascend.distributed.ccu.schedule import Transfer
import test_ccu_raw as raw
import test_ccu_standalone as suite

C = T.ccu.raw
PUBLIC = {
    "CCU_kernel": ("subset", None, "Write"),
    "rank": ("rounds", "rank", "Read"),
    "world_size": ("all_gather", "world_size", "Write"),
    "channel": ("subset", "tl.access_ptr", "Write"),
    "remote": ("subset", "remote", "Write"),
    "write": ("subset", "tl.ascend_team_put", "Write"),
    "read": ("reductions.sum", "tl.ascend_team_get", "Read"),
    "copy": ("all_gather", "tl.tileop.ascend_copy", "LocalCopy"),
    "commit": ("all_gather", "tl.ascend_team_flush", "Write"),
    "drain": ("all_gather", "tl.ascend_team_drain", "EventWait"),
}
# (device case, normalized node, scheduled instruction, native symbol)
SEMANTIC = {
    "local_copy": ("all_reduce.sum", "LocalCopy", "LocalCopy", "LocalCopy"),
    "read": ("exchange", "Read", "Read", "Read"),
    "write": ("subset", "Write", "Write", "Write"),
    "read_reduce": ("all_reduce.sum", "ReadReduce", "ReadReduce", "ReadReduce"),
    "local_reduce": ("reductions.sum", "LocalReduce", "LocalReduce", "LocalReduce"),
    "write_reduce": ("reductions.sum", "WriteReduce", "WriteReduce", "WriteReduce"),
    "wait": ("reductions.sum", "wait", "EventWait", "EventWait"),
    "wait_all": ("subset", "wait_all", "EventWait", "EventWait"),
    "signal": ("exchange", "signal", "signal", "NotifyRecord"),
    "wait_peer": ("exchange", "wait_peer", "NotifyWait", "NotifyWait"),
    "send_value": ("exchange", "send_value", "send_value", "WriteVariableWithNotify"),
    "recv_value": ("exchange", "recv_value", "recv_value", "GetResByChannel"),
    "barrier": ("reductions.sum", "barrier", "Fence", "Fence"),
}
HELPERS = {"assign", "end", "item"}


@pytest.fixture(scope="module", params=(2, 4))
def programs(request):
    world = request.param
    result = {"rounds": compile_ccu(suite._rounds(world))}
    for name, build, kwargs in suite._cases():
        choices = (16, 48) if name == "exchange" else ()
        result[name] = compile_ccu(build(world, **kwargs), choices=choices)
    return result


def _calls(program):
    found = set()

    def visit(node):
        if isinstance(node, tirx.Call):
            found.add(getattr(node.op, "name", ""))

    tirx.stmt_functor.post_order_visit(program.tir.body, visit)
    return found


def _ranks(program):
    body = program.source.split("static void Program(CcuKernelArg opaque) {", 1)[1]
    parts = re.split(r"if \(args\.rank == \d+\) \{", body)[1:]
    assert len(parts) == program.world_size
    for ir, plans in zip(program.ir, program.lowered, strict=True):
        for rank, (nodes, plan, code) in enumerate(zip(ir, plans, parts, strict=True)):
            yield rank, nodes, plan, code


def test_operator_inventory():
    assert len(PUBLIC) == 10 and all(callable(getattr(T, name)) for name in PUBLIC)
    assert len(SEMANTIC) == 13 and SEMANTIC.keys() == set(T.ccu.__all__)
    assert len(raw.NATIVE) == 32 and set(C.__all__) == raw.NATIVE


@pytest.mark.parametrize("name", PUBLIC)
def test_public_operator(programs, name):
    case, tir, target = PUBLIC[name]
    p = programs[case]
    assert p.tir.attrs["tl.ccu.program"] == 1
    assert tuple(map(int, p.tir.attrs["tl.distributed.mesh_shape"])) == (p.world_size,)
    assert "thread_binding" not in p.tir.script()
    if tir:
        assert (tir if tir.startswith("tl.") else "tl.distributed." + tir) in _calls(p)
    for rank, nodes, plan, code in _ranks(p):
        assert any(i.kind == target for i in plan)
        assert f"ccu::{target}(" in code
        moves = [n for n in nodes if isinstance(n, Move) and n.task is None]
        if name == "rank":
            assert {m.route[0] for m in moves} == {(rank + p.world_size // 2) % p.world_size}
        if name == "world_size":
            assert {m.route[0] for m in moves if m.kind == "Write"} == set(range(p.world_size)) - {rank}
        if name in ("channel", "remote"):
            peer = (rank + 1) % p.world_size
            assert {m.route for m in moves} == {(peer, 0), (peer, 1)}
            assert f"args.channels[{peer}]" in code
            assert all(t.dst.rank == peer and t.src.rank == rank for t in plan if isinstance(t, Transfer))
        if name in ("read", "write", "copy"):
            assert any(m.kind == target for m in moves)
        if name in ("commit", "drain"):
            assert any(n.kind == name for n in nodes)
            assert all(not m.commit for m in moves if m.kind == "Write")
            assert [i.args for i in plan if i.kind == "EventWait"] == [(1,)] + [(3,)] * (p.world_size - 1)


@pytest.mark.parametrize("name", SEMANTIC)
def test_semantic_operator(programs, name):
    case, kind, scheduled, symbol = SEMANTIC[name]
    p = programs[case]
    assert "tl.distributed.ccu_" + name in _calls(p)
    for _, nodes, plan, code in _ranks(p):
        assert any(n.kind == kind and (not isinstance(n, Move) or n.task is not None) for n in nodes)
        assert any(i.kind == scheduled for i in plan)
        if symbol == "Fence":
            assert "Fence(args, 16384);" in code
        else:
            assert re.search(r"\bccu::" + symbol + r"\b", code)


@pytest.mark.parametrize("name", sorted(raw.NATIVE | HELPERS))
def test_raw_operator(programs, name):
    matched = [p for k, p in programs.items() if k.startswith("raw.") and "tl.distributed.ccu_raw_" + name in _calls(p)]
    assert matched, name
    for p in matched:
        for _, nodes, plan, code in _ranks(p):
            assert all(n.raw for n in nodes)
            assert any(n.kind == name for n in plan)
            if name in HELPERS:
                continue
            native = name.replace("LocalNotify", "Event")
            symbol = native if name.startswith("CCU_") else "ccu::" + native
            suffix = r"\b"
            if name.startswith("LocalNotify"):
                suffix = r'\("payload"'
            elif name in ("EventRecord", "EventWait"):
                suffix = r"\(r\d+,"
            assert re.search(r"\b" + symbol + suffix, code), name


def _raw_reductions(world, mode):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((4, 32), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            left = (rank + world - 1) % world
            right = (rank + 1) % world
            prev = T.channel(left, protocol="ub_ctp")
            nxt = T.channel(right, protocol="ub_ctp")
            e = C.Event()
            a = C.LocalAddr(x[:32])
            b = C.LocalAddr(x[32:])
            dst = C.LocalAddr(y[0, :])
            pull = C.LocalAddr(y[1, :])
            pair = C.Array("CcuBuffer", 2)
            C.LocalCopy(dst, a, 128, e, 1)
            C.LocalCopy(pull, a, 128, e, 2)
            C.LocalCopy(C.LocalAddr(y[2, :]), a, 128, e, 4)
            C.LocalCopy(pair[0], a, 128, e, 8)
            C.LocalCopy(pair[1], b, 128, e, 16)
            C.EventWait(e, 31)
            C.NotifyRecord(prev)
            C.NotifyWait(nxt)
            C.LocalReduce(dst, b, 128, e, 1, op=mode)
            C.ReadReduce(prev, pull, C.RemoteAddr(x[32:], left), 128, e, 2, op=mode)
            C.WriteReduce(nxt, C.RemoteAddr(y[2, :], right), b, 128, e, 4, op=mode)
            C.LocalReduce(pair, 2, 128, e, 8, op=mode)
            C.EventWait(e, 15)
            C.LocalCopy(C.LocalAddr(y[3, :]), pair[0], 128, e)
            C.EventWait(e)

    return kernel


def _full_event(world):
    @T.prim_func
    def kernel(x: T.Tensor((128,), "float32"), y: T.Tensor((128,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            peer = (rank + 1) % world
            ch = T.channel(peer, protocol="ub_ctp", lane=31)
            for i in T.serial(16):
                T.write(ch, x[i * 8 : i * 8 + 8], T.remote(y[i * 8 : i * 8 + 8], peer=peer))
            T.drain(ch)

    return kernel


def _notifications(world, signals):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            left = (rank + world - 1) % world
            right = (rank + 1) % world
            for i in T.serial(signals):
                send = T.channel(right, protocol="ub_ctp", lane=i)
                T.ccu.signal(send, "ready")
            nxt = T.channel(right, protocol="ub_ctp", lane=31)
            prev = T.channel(left, protocol="ub_ctp", lane=31)
            T.ccu.send_value(nxt, "count", 16 * (rank + 1))
            for j in T.serial(signals):
                recv = T.channel(left, protocol="ub_ctp", lane=signals - 1 - j)
                T.ccu.wait_peer(recv, "ready")
            n = T.ccu.recv_value(prev, "count")
            T.read(prev, T.remote(x[:n], peer=left), y[:n])
            T.drain(prev)

    return kernel


MODES = ("sum", "min", "max", "full_event", "full_notify")


def _boundary(world, mode):
    if mode == "full_notify":
        p = compile_ccu(_notifications(world, 11))
        for rank, _, plan, _ in _ranks(p):
            masks = [1 << i for i in range(2, 14)]
            assert [t.args[1] for t in plan if t.kind in ("signal", "send_value")] == masks
            assert [t.args[1] for t in plan if t.kind == "NotifyWait"] == masks[-2::-1] + masks[-1:]
            assert [t.src.size for t in plan if isinstance(t, Transfer)] == [64 * ((rank - 1) % world + 1)]
        return p
    if mode == "full_event":
        p = compile_ccu(_full_event(world))
        for rank, _, plan, _ in _ranks(p):
            assert [t.bit for t in plan[:-1]] == [1 << i for i in range(16)]
            assert {t.route for t in plan[:-1]} == {((rank + 1) % world, 31)}
            assert plan[-1].kind == "EventWait" and plan[-1].args == (65535,)
        return p
    p = compile_ccu(_raw_reductions(world, mode))
    for _, _, _, code in _ranks(p):
        assert code.count("HCCL_REDUCE_" + mode.upper()) == 4
    return p


@pytest.mark.parametrize("world", (2, 4))
@pytest.mark.parametrize("mode", MODES)
def test_boundary(world, mode):
    _boundary(world, mode)


def _expected(mode, inputs, rank):
    if mode == "full_notify":
        n = 16 * ((rank - 1) % len(inputs) + 1)
        dst = np.full(64, -777, np.float32)
        dst[:n] = inputs[rank - 1, :n]
        return dst
    if mode == "full_event":
        return inputs[rank - 1]
    reduce = {"sum": np.add, "min": np.minimum, "max": np.maximum}[mode]
    a, b = np.split(inputs[rank], 2)
    local = reduce(a, b)
    remote = reduce(a, inputs[rank - 1, 32:])
    return np.stack((local, remote, remote, local))


@pytest.mark.parametrize("mode", MODES)
def test_coverage_device(mode):
    if "TL_CCU_TEST_WORLD" not in os.environ:
        pytest.skip("requires CCU devices and a rank table")
    world = int(os.environ["TL_CCU_TEST_WORLD"])
    p = _boundary(world, mode)

    def worker(ctx):
        kernel = ctx.register_program(p)
        for seed in (24, 42):
            inputs = np.random.default_rng(seed).integers(-128, 128, (world, *p.shapes[0])).astype(np.float32)
            src = ctx.tensor(inputs[ctx.rank])
            dst = ctx.tensor(np.full(p.shapes[1], -777, np.float32))
            ctx.launch(kernel, src, dst)
            ctx.synchronize()
            np.testing.assert_array_equal(dst.numpy(), _expected(mode, inputs, ctx.rank))
            np.testing.assert_array_equal(src.numpy(), inputs[ctx.rank])
        assert ctx.registration_count == 1 and ctx.launch_count == 2

    CcuGroup(world).run(worker)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("reuse", "reused raw"),
        ("wait", "unmatched raw"),
        ("partial", "unmatched raw"),
        ("cycle", "cyclic raw"),
        ("receiver", "no receiver"),
        ("slot", "unique top-level slot"),
        ("flow", "control-flow boundary"),
        ("align", "aligned uint64"),
        ("store", "uninitialized Variable"),
        ("mask", "expected CCU integer"),
        ("arity", "arity mismatch"),
        ("tag", "invalid CCU notify tag"),
        ("reduce", "multiple of four"),
        ("wrong_op", "expected one of"),
    ],
)
def test_reject_raw(case, match):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as rank:
            ch = T.channel(1 - rank, protocol="ub_ctp")
            e = C.Event()
            v = C.Variable()
            if case == "reuse":
                C.EventRecord(e, 3)
                C.EventRecord(e, 2)
            if case == "wait":
                C.EventWait(e)
            if case == "partial":
                C.EventRecord(e, 1)
                C.EventWait(e, 3)
            if case == "cycle":
                C.NotifyWait(ch)
                C.NotifyRecord(ch)
            if case == "receiver":
                C.NotifyRecord(ch)
            if case == "slot":
                C.LoadArg(v, 0)
                C.LoadArg(v, 0)
            if case == "flow":
                C.EventRecord(e)
                with C.CCU_IF(v == 0):
                    C.EventWait(e)
            if case == "align":
                C.Load(x[1:3], v)
            if case == "store":
                C.Store(y[:2], v)
            if case == "mask":
                C.EventRecord(e, 0)
            if case == "arity":
                C.Load(x[:2], v)
                with C.Func(v) as store:
                    C.Store(y[:2], v)
                C.CallFunc(store)
            if case == "tag":
                C.LocalNotifyRecord("bad tag!")
            if case == "reduce":
                C.LocalReduce(C.LocalAddr(y), C.LocalAddr(x), 6, e)
            if case == "wrong_op":
                C.LocalReduce(C.LocalAddr(y), C.LocalAddr(x), 128, e, op="prod")

    with pytest.raises(ValueError, match=match):
        compile_ccu(kernel)


@pytest.mark.parametrize("world", (2, 4))
@pytest.mark.parametrize("case", list(bw.cases()), ids=lambda c: f"{c.name}-{c.size}-{c.op or c.quarter_count}")
def test_bandwidth_payload(world, case):
    p = case.compile(world)
    index = p.choices.index(case.choice) if case.choice else 0
    with pytest.raises(ValueError, match="byte count"):
        bw.check_payload(p.lowered[index], case.payload(world) + 4)


def _profile(path, start, times):
    lines = ["Device_id,kernel_type,task_start(us),task_time(us)", "4,AICPU_D,0,300"]
    for rank, delta in [(4, 0), (5, 1)]:
        for i, time in reversed(list(enumerate(times))):
            lines.append(f"{rank},CCU_LAUNCH,{start + 10 * i},{time + (-1) ** i * delta}")
    path.write_text("\n".join(lines))


def test_bandwidth_trace(tmp_path):
    a, b = tmp_path / "task_time_2.csv", tmp_path / "task_time_1.csv"
    _profile(a, 50, [3, 6, 8, 4])
    assert bw.device_samples(tmp_path, 2, 2, 2) == [4, 6, 9, 4]
    assert bw.summarize([4, 6, 9, 4], 10000) == (5, 9, 2)
    _profile(a, 50, [3, 6])
    _profile(b, 120, [8, 4])
    assert bw.device_samples(tmp_path, 2, 2, 2) == [4, 6, 9, 4]
    with pytest.raises(ValueError, match="incomplete"):
        bw.device_samples(tmp_path, 2, 2, 3)
    _profile(b, 54, [8, 4])
    with pytest.raises(ValueError, match="ambiguous"):
        bw.device_samples(tmp_path, 2, 2, 2)
    _profile(b, 120, [0, 4])
    with pytest.raises(ValueError, match="invalid CCU"):
        bw.device_samples(tmp_path, 2, 2, 2)


@pytest.mark.parametrize("world", (2, 4))
def test_notify_exhaustion(world):
    with pytest.raises(ValueError, match="notification mask exhausted"):
        compile_ccu(_notifications(world, 12))


@pytest.mark.parametrize("choices", [(-1,), (1 << 31,), (16, 16), (True,)])
def test_scalar_domain(choices):
    with pytest.raises(ValueError, match="distinct nonnegative int32"):
        compile_ccu(suite.exchange(2), choices=choices)


@pytest.mark.parametrize("bad", [0, 65])
def test_check_every_variant(bad):
    with pytest.raises(ValueError, match="outside tensor"):
        compile_ccu(suite.exchange(4), choices=(16, 48, bad))


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("input", "destinations in Y"),
        ("twice", "already waited"),
        ("staged", "missing commit"),
        ("mismatched_lane", "cyclic"),
        ("negative", "nonnegative int32"),
    ],
)
def test_reject_managed(case, match):
    @T.prim_func
    def kernel(x: T.Tensor((2, 32), "float32"), y: T.Tensor((2, 32), "float32")):
        with T.CCU_kernel(mesh=(2,)) as rank:
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            if case == "input":
                c = T.ccu.local_copy(y, x)
                T.ccu.wait(c)
            if case == "twice":
                d = T.ccu.local_copy(x, y)
                T.ccu.wait_all(d, d)
            if case == "staged":
                T.write(ch, x, T.remote(y, peer=p), commit=False)
                T.ccu.barrier()
            if case == "mismatched_lane":
                other = T.channel(p, protocol="ub_ctp", lane=1)
                T.ccu.signal(ch, "done")
                T.ccu.wait_peer(other, "done")
            if case == "negative":
                T.ccu.send_value(ch, "n", rank - 1)

    with pytest.raises(ValueError, match=match):
        compile_ccu(kernel)


@pytest.mark.parametrize("case,match", [("length", "matching tile shapes"), ("gap", "contiguous GM tile")])
def test_reject_tile_at_construction(case, match):
    with pytest.raises(ValueError, match=match):

        @T.prim_func
        def kernel(x: T.Tensor((2, 32), "float32"), y: T.Tensor((2, 32), "float32")):
            with T.CCU_kernel(mesh=(2,)) as _rank:
                if case == "length":
                    a = T.ccu.local_copy(x[0, :16], y[0, :32])
                    T.ccu.wait(a)
                if case == "gap":
                    b = T.ccu.local_copy(x[:, :16], y[:, :16])
                    T.ccu.wait(b)


def test_reject_other_dtype():
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float16"), y: T.Tensor((64,), "float16")):
        with T.CCU_kernel(mesh=(2,)) as _rank:
            T.copy(x, y)

    with pytest.raises(ValueError, match="float32"):
        compile_ccu(kernel)
