"""Test the actual Ascend pass pipeline and source exporter."""

import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.language import distributed as TD
from tilelang.ascend.transform.distributed_jetty import lower_distributed_hcomm_to_jetty, lower_distributed_to_hcomm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir
from tvm import ir, tirx


@T.prim_func
def jetty_roundtrip(
    Src: T.Tensor((256,), "int32"),
    Inbox: T.Tensor((256,), "int32"),
    Flag: T.Tensor((1,), "uint64"),
    Out: T.Tensor((256,), "int32"),
):
    with T.Kernel(1):
        peer = 1 - TD.rank()
        r0 = TD.put(Src[0:128], TD.remote(Inbox[0:128], peer=peer))
        r1 = TD.put(Src[128:256], TD.remote(Inbox[128:256], peer=peer))
        ready = TD.signal(TD.remote(Flag[0], peer=peer), 2**32 + 1, after=(r0, r1))
        TD.wait(ready)
        TD.wait_signal(Flag[0], 2**32 + 1, acquire=(Inbox[0:128], Inbox[128:256]))
        for i in T.serial(256):
            Out[i] = Inbox[i] + 1
        r2 = TD.get(TD.remote(Src, peer=peer), Inbox)
        TD.wait(r2)


def _calls(mod):
    calls = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) and node.op.name.startswith("tl.distributed."):
            calls.append(node)

    (func,) = mod.functions.values()
    tirx.stmt_functor.post_order_visit(func.body, visit)
    return [(c.op.name.split(".")[-1], c) for c in calls]


def test_three_tir_stages_and_codegen():
    ctx = create_backend_context("ascend", None, "auto")
    with ctx.target:
        _, device, _, _, _ = lower_to_host_device_ir(jetty_roundtrip, ctx)
        semantic = _prepare_device_codegen_mod(device)
        channel = lower_distributed_to_hcomm(semantic)
        jetty = lower_distributed_hcomm_to_jetty(channel)

    def effects(mod):
        return [name for name, _ in _calls(mod) if name not in {"remote", "region", "rank"}]

    assert effects(semantic) == ["put", "put", "signal_epoch", "wait", "wait_signal", "get", "wait"]
    assert effects(channel) == [
        "hcomm_write",
        "hcomm_write",
        "hcomm_release",
        "hcomm_notify",
        "hcomm_wait_visible",
        "hcomm_poll",
        "hcomm_acquire",
        "hcomm_acquire",
        "hcomm_read",
        "hcomm_wait_visible",
    ]
    assert effects(jetty) == [
        "jetty_write",
        "jetty_commit",
        "jetty_write",
        "jetty_commit",
        "jetty_release",
        "jetty_signal",
        "jetty_commit",
        "jetty_wait",
        "jetty_poll",
        "jetty_acquire",
        "jetty_acquire",
        "jetty_read",
        "jetty_commit",
        "jetty_wait",
    ]
    (rel,) = [call for name, call in _calls(jetty) if name == "jetty_release"]
    assert len(rel.args) == 3 and isinstance(rel.args[1], tirx.Var) and isinstance(rel.args[2], tirx.Var)
    assert not rel.args[1].same_as(rel.args[2])
    src = export_source(jetty_roundtrip, backend="jetty")
    assert not src.relaxed_polling and src.jetty_requires_validation
    assert "distributed_jetty.h" in src.source
    assert "distributed_p0.h" not in src.source
    assert src.source.count(".EnqueueWrite(") == 2
    assert src.source.count(".Acquire(") == 2
    assert "4294967297" in src.source
    release, signal, poll, acquire, consume = [
        src.source.index(s) for s in (".Release(", ".EnqueueSignal(", ".PollGeneration(", ".Acquire(", " + 1")
    ]
    assert release < signal < poll < acquire < consume
    assert ".EnqueueRead(" in src.source and ".WaitCompletion(" in src.source


def test_export_does_not_enable_unverified_execution():
    src = export_source(jetty_roundtrip, backend="jetty")
    with pytest.raises(RuntimeError, match="hardware-validation only"):
        compile_device(src)
    with pytest.raises(ValueError, match="RELAX"):
        export_source(jetty_roundtrip, backend="jetty", allow_relaxed_polling=True)


def test_signal_rejects_other_rank():
    with pytest.raises(Exception, match="same rank"):

        @T.prim_func
        def bad(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                p = TD.put(X, TD.remote(X, peer=1))
                TD.signal(TD.remote(F[0], peer=0), 1, after=p)


def test_signal_rejects_get_request():
    with pytest.raises(Exception, match="expects TD.put"):

        @T.prim_func
        def bad(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                p = TD.get(TD.remote(X, peer=1), X)
                TD.signal(TD.remote(F[0], peer=1), 1, after=p)


def test_single_dependency_and_control_only_wait():
    @T.prim_func
    def single(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            p = TD.put(X, TD.remote(X, peer=1))
            s = TD.signal(TD.remote(F[0], peer=1), 9, after=p)
            TD.wait(s)
            TD.wait_signal(F[0], 9)

    src = export_source(single, backend="jetty")
    assert src.source.count(".Release(") == 1
    assert src.source.count(".PollGeneration(") == 1
    assert ".Acquire(" not in src.source


def test_duplicate_dependency_is_rejected():
    with pytest.raises(Exception, match="Duplicate TD.signal"):

        @T.prim_func
        def bad(X: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                p = TD.put(X, TD.remote(X, peer=1))
                TD.signal(TD.remote(F[0], peer=1), 1, after=(p, p))


def test_explicit_jetty_batch_shares_protocol_and_codegen():
    # Run the exact same payload/ready/ACK/Get protocol with two schedules.
    from examples.ascend.p0_communication.jetty_protocol import make_jetty_protocol

    func = make_jetty_protocol(batch_writes=True)
    ctx = create_backend_context("ascend", None, "auto")
    with ctx.target:
        _, device, _, _, _ = lower_to_host_device_ir(func, ctx)
        semantic = _prepare_device_codegen_mod(device)
        channel = lower_distributed_to_hcomm(semantic)
        lowered = lower_distributed_hcomm_to_jetty(channel)

    def effects(mod, prefix):
        return [name for name, _ in _calls(mod) if name.startswith(prefix)]

    explicit_batch = ["jetty_write", "jetty_write", "jetty_commit_batch"]
    assert effects(semantic, "jetty_") == explicit_batch
    assert effects(channel, "jetty_") == explicit_batch
    ops = effects(lowered, "jetty_")
    at = ops.index("jetty_write")
    assert ops[at : at + 5] == [
        "jetty_write",
        "jetty_write",
        "jetty_commit_batch",
        "jetty_release",
        "jetty_signal",
    ]
    explicit = export_source(func, backend="jetty")
    automatic = export_source(make_jetty_protocol(), backend="jetty")
    assert explicit.symbol == automatic.symbol
    assert explicit.device_params == automatic.device_params
    assert explicit.remote_params == automatic.remote_params
    assert explicit.source.count(".PublishBatch(") == 1
    assert explicit.source.count(".Publish(") == automatic.source.count(".Publish(") - 2
    for op in ("EnqueueWrite", "Release", "EnqueueSignal", "PollGeneration", "Acquire", "EnqueueRead"):
        assert explicit.source.count(f".{op}(") == automatic.source.count(f".{op}(")
    with pytest.raises(RuntimeError, match="hardware-validation only"):
        compile_device(explicit)
    for backend in ("ain", "aiv_ub_mem"):
        with pytest.raises(ValueError, match="require backend='jetty'"):
            export_source(func, backend=backend)


@pytest.mark.parametrize("case", ["missing", "reversed", "partial", "wait_before_commit", "branch", "auto_submit", "channel_submit"])
def test_rejects_unclosed_or_reordered_explicit_jetty_batch(case):
    # The five invalid shapes use the same writes and differ only in how
    # the schedule is assembled. The macros inline into the lexical block.
    @T.macro
    def missing(a, b):
        T.evaluate(0)

    @T.macro
    def reversed_order(a, b):
        TD.jetty.commit(b, a)

    @T.macro
    def partial(a, b):
        TD.jetty.commit(a)

    @T.macro
    def premature_wait(a, b):
        TD.wait(a)
        TD.jetty.commit(a, b)

    @T.macro
    def branch(a, b):
        if TD.rank() == 0:
            TD.jetty.commit(a, b)

    @T.macro
    def auto_submit(a, X, Y):
        auto = TD.get(TD.remote(X[64:128], peer=1), Y[64:128])
        TD.wait(auto)
        TD.jetty.commit(a)

    @T.macro
    def channel_submit(a, X, Y):
        auto = TD.hcomm.read(TD.remote(X[64:128], peer=1), Y[64:128])
        TD.hcomm.wait(auto)
        TD.jetty.commit(a)

    if case in ("auto_submit", "channel_submit"):
        submit = auto_submit if case == "auto_submit" else channel_submit

        @T.prim_func
        def interleaved(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
            with T.Kernel(1):
                a = TD.jetty.enqueue_write(X[0:64], TD.remote(Y[0:64], peer=1))
                submit(a, X, Y)

        with pytest.raises(ValueError, match="contiguous enqueue/commit"):
            export_source(interleaved, backend="jetty")
        return

    schedule = {
        "missing": missing,
        "reversed": reversed_order,
        "partial": partial,
        "wait_before_commit": premature_wait,
        "branch": branch,
    }[case]

    @T.prim_func
    def invalid(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            a = TD.jetty.enqueue_write(X[0:64], TD.remote(Y[0:64], peer=1))
            b = TD.jetty.enqueue_write(X[64:128], TD.remote(Y[64:128], peer=1))
            schedule(a, b)

    with pytest.raises(ValueError, match="Jetty (commit|staged)"):
        export_source(invalid, backend="jetty")


def _three_layers(func):
    ctx = create_backend_context("ascend", None, "auto")
    with ctx.target:
        _, device, _, _, _ = lower_to_host_device_ir(func, ctx)
        semantic = _prepare_device_codegen_mod(device)
        channel = lower_distributed_to_hcomm(semantic)
        return semantic, channel, lower_distributed_hcomm_to_jetty(channel)


def test_channel_read_and_write_share_the_same_tir():
    def make_func(write, read):
        @T.prim_func
        def read_write(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32")):
            with T.Kernel(1):
                peer = 1 - TD.rank()
                ch = TD.hcomm.channel(peer)
                w = write(X, TD.hcomm.remote(Y, channel=ch))
                TD.wait(w)
                r = read(TD.hcomm.remote(X, channel=ch), Y)
                TD.wait(r)

        return read_write

    high = make_func(TD.put, TD.get)
    mid = make_func(TD.hcomm.write, TD.hcomm.read)
    front_hi, channel_hi, target_hi = _three_layers(high)
    front_mid, channel_mid, target_mid = _three_layers(mid)

    def effects(mod):
        return [name for name, _ in _calls(mod) if name not in {"rank", "region", "remote"}]

    assert effects(front_hi) == ["put", "wait", "get", "wait"]
    assert effects(front_mid) == ["hcomm_write", "wait", "hcomm_read", "wait"]
    assert effects(channel_mid) == ["hcomm_write", "hcomm_wait_visible", "hcomm_read", "hcomm_wait_visible"]
    assert effects(target_mid) == ["jetty_write", "jetty_commit", "jetty_wait", "jetty_read", "jetty_commit", "jetty_wait"]
    ir.assert_structural_equal(channel_hi, channel_mid)
    ir.assert_structural_equal(target_hi, target_mid)
    assert export_source(high, backend="jetty") == export_source(mid, backend="jetty")


def test_mixed_protocol_preserves_work_join_and_jetty_commit():
    from examples.ascend.p0_communication.jetty_protocol import make_jetty_protocol

    funcs = [make_jetty_protocol(), make_jetty_protocol(mixed_layers=True)]
    _, automatic, _ = _three_layers(funcs[0])
    frontend, channel, target = _three_layers(funcs[1])
    before = [n for n, _ in _calls(frontend)]
    assert "put" in before and "hcomm_write" in before and "jetty_read" in before
    requests = []

    def visit(node):
        if (
            isinstance(node, tirx.Bind)
            and isinstance(node.value, tirx.Call)
            and isinstance(node.value.op, ir.Op)
            and node.value.op.name == "tl.distributed.hcomm_write"
        ):
            requests.append(node.var)

    for mod in (channel, automatic):
        requests.clear()
        (func,) = mod.functions.values()
        tirx.stmt_functor.post_order_visit(func.body, visit)
        (release,) = [c for n, c in _calls(mod) if n == "hcomm_release"]
        assert len(requests) == 2
        assert len(release.args) == 3 and all(a.same_as(b) for a, b in zip(release.args[1:], requests))

    ops = [name for name, _ in _calls(target) if name.startswith("jetty_")]
    at = ops.index("jetty_read")
    assert ops[at : at + 4] == ["jetty_read", "jetty_commit_batch", "jetty_wait_transport", "jetty_acquire"]
    generated = export_source(funcs[1], backend="jetty").source
    assert generated.count(".PublishBatch(") == 1
    assert generated.index(".Release(") < generated.index(".EnqueueRead(")
    assert generated.index(".EnqueueRead(") < generated.index(".PublishBatch(") < generated.index(".WaitTransport(")
    assert generated.index(".WaitTransport(") < generated.rindex(".Acquire(")


def test_explicit_hcomm_signal_and_visibility_use_the_same_jetty_runtime():
    @T.prim_func
    def channel_protocol(X: T.Tensor((128,), "int32"), Y: T.Tensor((128,), "int32"), F: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            ch = TD.hcomm.channel(1 - TD.rank())
            w = TD.hcomm.write(X, TD.hcomm.remote(Y, channel=ch))
            dst = TD.hcomm.remote(F[0], channel=ch)
            TD.hcomm.release(dst, w)
            notify = TD.hcomm.notify(dst, 2**32 + 9)
            TD.hcomm.wait(notify)
            TD.hcomm.poll(F[0], 2**32 + 9)
            TD.hcomm.acquire(Y)

    art = export_source(channel_protocol, backend="jetty")
    markers = (".EnqueueWrite(", ".Release(", ".EnqueueSignal(", ".WaitTransport(", ".PollGeneration(", ".Acquire(")
    assert art.jetty_requires_validation
    assert [art.source.index(k) for k in markers] == sorted(art.source.index(k) for k in markers)
    for backend in ("ain", "aiv_ub_mem"):
        with pytest.raises(ValueError, match="Hcomm channel operations require backend='jetty'"):
            export_source(channel_protocol, backend=backend)
