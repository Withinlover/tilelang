"""Standalone CCU IR, callback ABI and independent results."""

import os

import numpy as np
import pytest

from examples.ascend.distributed_v3.ccu_dsl.standalone import all_gather, all_reduce, exchange, make_ring, reductions
from tilelang.ascend import language as T
from tilelang.ascend.distributed import CcuContext, CcuGroup, compile_ccu
from tilelang.ascend.distributed.ccu.schedule import Transfer
import test_ccu_raw as raw


@pytest.mark.parametrize("world", [2, 4])
def test_ring(world):
    p = compile_ccu(make_ring(world))
    assert p.tir.attrs["tl.ccu.program"] == 1
    assert "thread_binding" not in p.tir.script()
    assert p.source.count("ccu::Write(") == world * 2
    for rank, plan in enumerate(p.lowered[0]):
        a, b, wait = plan
        assert isinstance(a, Transfer)
        assert a.dst.rank == b.dst.rank == (rank + 1) % world
        assert a.src.offset == a.dst.offset == 0
        assert b.src.offset == b.dst.offset == a.src.size == b.src.size == 2048
        assert wait.kind == "EventWait" and wait.args == (3,)
    for name in ("Request(", "client.h", "Mailbox", "consume_kernel", "__aicore__"):
        assert name not in p.source


def test_reductions():
    p = compile_ccu(reductions(4))
    for op in ("LocalReduce", "WriteReduce"):
        assert p.source.count(f"ccu::{op}(") == 4


@pytest.mark.parametrize("world", [2, 4])
def test_raw_contract(world):
    seen = set()
    for build in raw.CASES:
        p = compile_ccu(build(world))
        calls = raw.raw_calls(p.tir)
        seen.update(calls)
        for name in calls:
            symbol = name.replace("LocalNotify", "Event")
            assert symbol in p.source
        if build is raw.branch:
            assert p.raw_args == 1 and p.layout[0][-1] == 0
            assert "ccu::LoadArg(r0, 4)" in p.source
    assert seen == raw.NATIVE == set(T.ccu.raw.__all__)


@pytest.mark.parametrize("world", [2, 4])
def test_semantics(world):
    assert compile_ccu(all_gather(world)).source.count("ccu::Write(") == 2 * world * (world - 1)
    assert compile_ccu(all_reduce(world)).source.count("ccu::ReadReduce(") == world * (world - 1)
    p = compile_ccu(exchange(world), choices=(16, 48))
    assert "Bytes(received" in p.source
    for plans in p.lowered:
        for plan in plans:
            waits = [op.args[0] for op in plan if op.kind == "EventWait"]
            assert waits == [1, 2, 4]


def _vectors(world, seed=42):
    return np.random.default_rng(seed).integers(-128, 128, size=(world, 64)).astype(np.float32)


def _expected(name, x, choice):
    left = np.roll(x, 1, axis=0)
    if name == "exchange":
        y = np.full((len(x), 3, 64), -77, np.float32)
        y[:, 0, :choice] = left[:, :choice]
        y[:, 1, 16:48] = left[:, 32:]
        y[:, 2, :16] = left[:, 16:32]
        return y
    if name == "all_gather":
        return np.stack([x] * len(x))
    if name == "subset":
        return left
    if name.startswith("all_reduce"):
        return np.broadcast_to(getattr(x, name.split(".")[1])(axis=0), x.shape)
    op = {"sum": np.add, "min": np.minimum, "max": np.maximum}[name.split(".")[1]]
    return np.stack((op(x, np.roll(x, -1, axis=0)), op(x, left)), axis=1)


def _cases():
    yield "exchange", exchange, {}
    yield "all_gather", all_gather, {}
    yield "subset", _subset, {}
    for mode in ("sum", "min", "max"):
        for build in (all_reduce, reductions):
            yield f"{build.__name__}.{mode}", build, {"op": mode}
    for build in raw.CASES:
        yield "raw." + build.__name__, build, {}


def _check_case(ctx, case):
    name, p, build = case
    kernel = ctx.register_program(p)
    assert ctx.get_program(p) is kernel
    history = []
    for i in range(2):
        x = _vectors(ctx.world_size, 42 + i)
        choice = p.choices[i] if p.choices else None
        args = ((3,), (9,))[i] if p.raw_args else ()
        expected = raw.reference(build, x, args) if build else _expected(name, x, choice)
        src = ctx.tensor(x[ctx.rank])
        dst = ctx.tensor(np.full(p.shapes[1], 0 if build else -77, np.float32))
        assert all(dst.data_ptr() != old.data_ptr() for old, _ in history)
        assert ctx.register_program(p) is kernel
        ctx.launch(kernel, src, dst, choice=choice, task_args=args)
        ctx.synchronize()
        history.append((dst, expected[ctx.rank]))
        for old, reference in history:
            np.testing.assert_array_equal(old.numpy(), reference, err_msg=f"{name} rank {ctx.rank}")
        np.testing.assert_array_equal(src.numpy(), x[ctx.rank])
    print(f"{name} rank={ctx.rank} registered once, two launches PASS", flush=True)


def test_equivalent_task_ring():
    @T.prim_func
    def ring(x: T.Tensor((1024,), "float32"), y: T.Tensor((1024,), "float32")):
        with T.CCU_kernel(mesh=(4,)) as rank:
            peer = (rank + 1) % 4
            ch = T.channel(peer, protocol="ub_ctp")
            a = T.ccu.write(ch, x[:512], T.remote(y[:512], peer=peer))
            b = T.ccu.write(ch, x[512:], T.remote(y[512:], peer=peer))
            T.ccu.wait_all(a, b)

    actual, expected = compile_ccu(ring), compile_ccu(make_ring(4))
    assert actual.lowered == expected.lowered
    assert actual.key == expected.key


def _subset(world):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            p = (rank + 1) % world
            a = T.channel(p, protocol="ub_ctp")
            b = T.channel(p, protocol="ub_ctp", lane=1)
            T.write(a, x[:16], T.remote(y[:16], peer=p), commit=False)
            T.write(b, x[16:32], T.remote(y[16:32], peer=p), commit=False)
            T.drain(a)
            T.commit(b)
            c = T.ccu.write(a, x[32:48], T.remote(y[32:48], peer=p))
            d = T.ccu.write(b, x[48:], T.remote(y[48:], peer=p))
            T.ccu.wait_all(c, d)
            if rank == 0:
                T.commit(a)
                T.drain(a)
                T.drain(b)
            else:
                T.drain(b)
                T.commit(a)
                T.drain(a)

    return kernel


def test_staging_and_subset():
    plans = compile_ccu(_subset(4)).lowered[0]
    plan = plans[0]
    assert [t.dst.offset for t in plan if isinstance(t, Transfer)] == [64, 128, 192, 0]
    assert [i.args[0] for i in plan if i.kind == "EventWait"] == [6, 2, 1]
    assert [i.args[0] for i in plans[1] if i.kind == "EventWait"] == [6, 1, 1]


@pytest.mark.parametrize("name,build,kwargs", [pytest.param(*entry, id=entry[0]) for entry in _cases()])
def test_standalone_device(name, build, kwargs):
    if "TL_CCU_TEST_WORLD" not in os.environ:
        pytest.skip("set TL_CCU_TEST_WORLD and TL_CCU_RANK_TABLE for hardware tests")
    world = int(os.environ["TL_CCU_TEST_WORLD"])
    program = compile_ccu(build(world, **kwargs), choices=(16, 48) if build is exchange else ())
    case = name, program, build if build in raw.CASES else None

    def worker(ctx):
        assert CcuContext.get() is ctx
        assert len(ctx.get_channels()) == world - 1
        assert ctx.comm and ctx.instance and ctx.get_stream()
        _check_case(ctx, case)
        assert ctx.registration_count == 1 and ctx.launch_count == 2

    CcuGroup(world).run(worker)


def test_reject_legacy():
    @T.prim_func
    def legacy(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.Kernel(1, mesh=(2,)) as (rank, _):
            peer = 1 - rank
            ch = T.channel(peer, protocol="ub_ctp")
            T.write(ch, x, T.remote(y, peer=peer))
            T.drain(ch)

    with pytest.raises(ValueError, match="CCU_kernel"):
        compile_ccu(legacy)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("uncommitted", "missing commit"),
        ("undrained", "missing wait"),
        ("empty", "empty CCU commit"),
        ("self", "invalid CCU peer"),
        ("bounds", "outside tensor"),
        ("resource", "event exhausted"),
    ],
)
def test_invalid_submission(case, match):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as rank:
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            if case == "uncommitted":
                T.write(ch, x, T.remote(y, peer=p), commit=False)
                T.drain(ch)
            if case == "undrained":
                T.write(ch, x, T.remote(y, peer=p))
            if case == "empty":
                T.commit(ch)
            if case == "self":
                myself = T.channel(rank, protocol="ub_ctp")
                T.drain(myself)
            if case == "bounds":
                T.write(ch, x[:32], T.remote(y[rank * 48 : rank * 48 + 32], peer=p))
                T.drain(ch)
            if case == "resource":
                for i in T.serial(17):
                    T.write(ch, x[:2], T.remote(y[2 * i : 2 * i + 2], peer=p))
                T.drain(ch)

    with pytest.raises(ValueError, match=match):
        compile_ccu(kernel)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("cycle", "cyclic"),
        ("nosink", "no receiver"),
        ("wrongkind", "mismatched"),
        ("duplicate", "duplicate"),
        ("partial", "cyclic"),
        ("two_scalars", "one nonnegative"),
    ],
)
def test_invalid_notification(case, match):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as rank:
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            if case == "cycle":
                T.ccu.wait_peer(ch, "ready")
                T.ccu.signal(ch, "ready")
            if case == "nosink":
                T.ccu.signal(ch, "ready")
            if case == "wrongkind":
                T.ccu.send_value(ch, "a", 7)
                T.ccu.wait_peer(ch, "a")
            if case == "duplicate":
                T.ccu.signal(ch, "a")
                T.ccu.signal(ch, "a")
            if case == "partial":  # noqa: SIM102 - separate Python selection from TIR rank control
                if rank == 0:
                    T.ccu.barrier()
            if case == "two_scalars":
                T.ccu.send_value(ch, "a", 1)
                T.ccu.send_value(ch, "b", 2)

    with pytest.raises(ValueError, match=match):
        compile_ccu(kernel)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("missing", "missing wait"),
        ("again", "already waited"),
        ("overlap", "overlapping"),
        ("init", "initialization"),
        ("race", "barrier"),
    ],
)
def test_invalid_dependency(case, match):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as rank:
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            if case == "missing":
                _task = T.ccu.local_copy(x, y)
            if case == "again":
                other = T.ccu.write(ch, x, T.remote(y, peer=p))
                T.drain(ch)
                T.ccu.wait(other)
            if case == "overlap":
                T.copy(x, y)
                T.write(ch, x, T.remote(y, peer=p))
                T.drain(ch)
            if case == "init":
                invalid = T.ccu.local_reduce(x, y)
                T.ccu.wait(invalid)
            if case == "race":
                T.copy(x, y)
                racing = T.ccu.write_reduce(ch, x, T.remote(y, peer=p))
                T.ccu.wait(racing)

    with pytest.raises(ValueError, match=match):
        compile_ccu(kernel)


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("mix", "mixing raw"),
        ("raw_wait", "missing CCU event"),
        ("raw_slot", "contiguous"),
        ("reserved", "reserved"),
    ],
)
def test_invalid_native(case, match):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(2,)) as rank:
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            if case == "mix":
                T.copy(x, y)
                _tmp = T.ccu.raw.Event()
            if case == "raw_wait":
                event = T.ccu.raw.Event()
                T.ccu.raw.EventRecord(event)
            if case == "raw_slot":
                var = T.ccu.raw.Variable()
                T.ccu.raw.LoadArg(var, 1)
            if case == "reserved":
                T.ccu.raw.NotifyRecord(ch, mask=1)

    with pytest.raises(ValueError, match=match):
        compile_ccu(kernel)


def test_peer_mismatch():
    with pytest.raises(ValueError, match="agree on peer"):

        @T.prim_func
        def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
            with T.CCU_kernel(mesh=(4,)) as rank:
                ch = T.channel((rank + 1) % 4, protocol="ub_ctp")
                T.write(ch, x, T.remote(y, peer=(rank + 2) % 4))


def _rounds(world):
    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as _rank:
            peer = (T.rank() + world // 2) % world
            ch = T.channel(peer, protocol="ub_ctp")
            for step in T.serial(2):
                T.ccu.send_value(ch, "same", 16 + step * 16)
                count = T.ccu.recv_value(ch, "same")
                T.read(ch, T.remote(x[:count], peer=peer), y[step * 32 : step * 32 + count])
                T.drain(ch)
                T.ccu.barrier()

    return kernel


def test_more_than_one_round():
    p = compile_ccu(_rounds(2))
    assert p.source.count("ccu::WriteVariableWithNotify") == 4
    assert p.source.count("Fence(args, 16384)") == p.source.count("Fence(args, 32768)") == 2


def test_standalone_device_reopen():
    if "TL_CCU_TEST_WORLD" not in os.environ:
        pytest.skip("set TL_CCU_TEST_WORLD and TL_CCU_RANK_TABLE for hardware tests")
    world = int(os.environ["TL_CCU_TEST_WORLD"])
    p = compile_ccu(make_ring(world))
    group = CcuGroup(world)
    old = {}

    def worker(ctx):
        x = ctx.tensor(np.full(1024, ctx.rank + 1, np.float32))
        y = ctx.tensor(np.zeros(1024, np.float32))
        assert ctx.get_program(p) is None
        if ctx.rank in old:
            with pytest.raises(ValueError, match="not registered"):
                ctx.launch(old[ctx.rank], x, y)
        kernel = ctx.register_program(p)
        with pytest.raises(ValueError, match="alias"):
            ctx.launch(kernel, x, x)
        with pytest.raises(ValueError, match="shape"):
            ctx.launch(kernel, x, ctx.tensor(np.zeros(128, np.float32)))
        with pytest.raises(ValueError, match="uint64"):
            ctx.launch(kernel, x, y, task_args=(-1,))
        with pytest.raises(ValueError, match="choice"):
            ctx.launch(kernel, x, y, choice=1)
        old[ctx.rank] = kernel
        ctx.launch(kernel, x, y)
        np.testing.assert_array_equal(y.numpy(), (ctx.rank - 1) % world + 1)
        return ctx

    for _ in range(2):
        for closed in group.run(worker):
            closed.close()
            with pytest.raises(RuntimeError, match="closed"):
                closed.get_program(p)


def _explicit_raw(world):
    C = T.ccu.raw

    @T.prim_func
    def kernel(x: T.Tensor((64,), "float32"), y: T.Tensor((64,), "float32")):
        with T.CCU_kernel(mesh=(world,)) as rank:
            p = (rank + 1) % world
            ch = T.channel(p, protocol="ub_ctp")
            events = C.Array("Event", 2)
            tmp = C.CcuBuffer()
            C.LocalCopy(tmp, C.LocalAddr(x[16:]), 128, events[0])
            C.EventWait(events[0])
            C.Write(ch, C.RemoteAddr(y[8:], p), tmp, 128, events[1])
            C.EventWait(events[1])

    return kernel


def test_standalone_device_multiple():
    if "TL_CCU_TEST_WORLD" not in os.environ:
        pytest.skip("set TL_CCU_TEST_WORLD and TL_CCU_RANK_TABLE for hardware tests")
    world = int(os.environ["TL_CCU_TEST_WORLD"])
    if world % 2:
        pytest.skip("paired scalar rounds require an even mesh")
    rounds, raw_push = compile_ccu(_rounds(world)), compile_ccu(_explicit_raw(world))
    data = _vectors(world)

    def worker(ctx):
        peer = data[(ctx.rank + world // 2) % world]
        expected = np.full(64, -1, np.float32)
        expected[:16], expected[32:] = peer[:16], peer[:32]
        pushed = np.full(64, -1, np.float32)
        pushed[8:40] = data[ctx.rank - 1, 16:48]
        x = ctx.tensor(data[ctx.rank])
        for program, ref in ((rounds, expected), (raw_push, pushed), (rounds, expected)):
            y = ctx.tensor(np.full(64, -1, np.float32))
            ctx.launch(ctx.register_program(program), x, y)
            np.testing.assert_array_equal(y.numpy(), ref)
        assert ctx.registration_count == 2 and ctx.launch_count == 3

    CcuGroup(world).run(worker)
