"""Test the actual Ascend pass pipeline and source exporter."""

import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.language import distributed as TD
from tilelang.ascend.transform.distributed_jetty import lower_distributed_jetty, plan_distributed_jetty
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
        plan = plan_distributed_jetty(semantic)
        jetty = lower_distributed_jetty(plan)

    def effects(mod):
        return [name for name, _ in _calls(mod) if name not in {"remote", "region", "rank"}]

    assert effects(semantic) == ["put", "put", "signal_epoch", "wait", "wait_signal", "get", "wait"]
    assert effects(plan) == ["plan_write", "plan_write", "plan_publish", "plan_wait", "plan_receive", "plan_read", "plan_wait"]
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
