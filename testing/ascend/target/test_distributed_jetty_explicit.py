import pytest

from examples.ascend.p0_communication.jetty_explicit_protocol import jetty_protocol
from examples.ascend.p0_communication.jetty_protocol import make_jetty_protocol
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.language import distributed as TD


def test_explicit_protocol_reuses_abi_and_effects():
    explicit = export_source(jetty_protocol, backend="jetty")
    auto = export_source(make_jetty_protocol(), backend="jetty")
    assert explicit.symbol == auto.symbol
    assert explicit.device_params == auto.device_params
    assert explicit.remote_params == auto.remote_params
    src = explicit.source
    for method, count in {
        "EnqueueWrite": 2, "EnqueueRead": 2, "EnqueueSignal": 3,
        "PublishBatch": 5, "WaitTransport": 4, "PollGeneration": 3,
        "Acquire": 4, "WaitCompletion": 0,
    }.items():
        assert src.count(f".{method}(") == count
    release = src.index(".Release(")
    order = [src.index(".EnqueueWrite("), release, src.index(".EnqueueSignal(", release),
             src.index(".PollGeneration(", release), src.index(".Acquire("),
             src.index(".EnqueueRead("), src.rindex(".PublishBatch("),
             src.rindex(".WaitTransport("), src.rindex(".Acquire(")]
    assert order == sorted(set(order))
    with pytest.raises(RuntimeError, match="hardware-validation only"):
        compile_device(explicit)
    with pytest.raises(ValueError, match="require backend='jetty'"):
        export_source(jetty_protocol, backend="ain")


def test_high_level_wait_on_explicit_read_still_acquires():
    @T.prim_func
    def mixed(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            r = TD.jetty.enqueue_read(TD.remote(Src, peer=1), Dst)
            TD.jetty.commit(r)
            TD.wait(r)

    src = export_source(mixed, backend="jetty").source
    assert src.index(".EnqueueRead(") < src.index(".PublishBatch(") < src.index(".WaitCompletion(")


def test_independent_read_and_signal_can_share_a_batch():
    @T.prim_func
    def independent(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32"), F: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            r = TD.jetty.enqueue_read(TD.remote(Src, peer=1), Dst)
            s = TD.jetty.enqueue_signal(TD.remote(F[0], peer=1), 1)
            TD.jetty.commit(r, s)
            TD.jetty.wait(s)
            TD.jetty.acquire(Dst)

    src = export_source(independent, backend="jetty").source
    assert src.index(".EnqueueRead(") < src.index(".EnqueueSignal(") < src.index(".PublishBatch(")
    assert src.index(".PublishBatch(") < src.index(".WaitTransport(") < src.index(".Acquire(")


def test_release_rejects_read():
    with pytest.raises(Exception, match="expects TD.put"):

        @T.prim_func
        def bad(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32"), F: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                r = TD.jetty.enqueue_read(TD.remote(Src, peer=1), Dst)
                TD.jetty.commit(r)
                TD.jetty.release(TD.remote(F[0], peer=1), r)


def test_poll_requires_uint64_slot():
    with pytest.raises(Exception, match="slot must be uint64"):

        @T.prim_func
        def bad(F: T.Tensor((1,), "int32")):
            with T.Kernel(1):
                TD.jetty.poll(F[0], 1)


def test_cannot_wait_before_commit():
    @T.prim_func
    def bad(Src: T.Tensor((64,), "int32"), Dst: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            r = TD.jetty.enqueue_read(TD.remote(Src, peer=1), Dst)
            TD.jetty.wait(r)
            TD.jetty.commit(r)
            TD.jetty.acquire(Dst)

    with pytest.raises(ValueError, match="contiguous enqueue/commit"):
        export_source(bad, backend="jetty")
