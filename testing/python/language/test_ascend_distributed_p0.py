"""P0 frontend contract: parsing only, never runs passes or launches a kernel."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm

ir, tirx = tvm.ir, tvm.tirx


def calls(func):
    result = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) and node.op.name.startswith("tl.distributed."):
            result.append(node)

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return result


def test_window_ops_and_work_order():
    @T.prim_func
    def transfer(
        X: T.Tensor((8, 16), "int32"),
        Inbox: T.Tensor((2, 16), "int32"),
        Ready: T.Tensor((2,), "uint64"),
        Ack: T.Tensor((2,), "uint64"),
        Out: T.Tensor((8, 16), "int32"),
    ):
        with T.Kernel(1):
            r = T.rank()
            n = T.world_size()
            p = (r + 1) % n
            for k in T.serial(8):
                s = k % 2
                g = k // 2 + 1
                dst = T.remote(Inbox[s, :], peer=p)
                ready = T.remote(Ready[s], peer=p)
                if k >= 2:
                    T.wait_signal(Ack[s], g - 1)
                put = T.put(X[k, :], dst)
                T.wait(put)
                pub = T.signal(ready, g, after=put)
                T.wait(pub)
                T.wait_signal(Ready[s], g)
                T.wait(T.get(dst, Out[k, :]))
                T.wait(T.signal(T.remote(Ack[s], peer=p), g))

    ops = calls(transfer)
    names = [op.op.name.removeprefix("tl.distributed.") for op in ops]
    assert set(names) == {"rank", "world_size", "remote", "put", "get", "wait", "signal_epoch", "hcomm_wait_transport", "wait_signal"}
    assert [name for name in names if name not in {"rank", "world_size", "remote"}] == [
        "wait_signal",
        "put",
        "wait",
        "signal_epoch",
        "hcomm_wait_transport",
        "wait_signal",
        "get",
        "wait",
        "signal_epoch",
        "hcomm_wait_transport",
    ]
    assert [str(op.dtype) for op in ops if op.op.name in {"tl.distributed.rank", "tl.distributed.world_size"}] == ["int32", "int32"]
    for op in ops:
        if op.op.name in {"tl.distributed.wait", "tl.distributed.hcomm_wait_transport"}:
            assert isinstance(op.args[0], tirx.Var)
            assert op.args[0].dtype == "handle"
        if op.op.name == "tl.distributed.signal_epoch":
            assert str(op.args[1].dtype) == "uint64"

    binds = []
    tirx.stmt_functor.post_order_visit(transfer.body, lambda node: binds.append(node) if isinstance(node, tirx.Bind) else None)
    for op in (op for op in ops if op.op.name in {"tl.distributed.wait", "tl.distributed.hcomm_wait_transport"}):
        binding = next(b for b in binds if b.var.same_as(op.args[0]))
        assert binding.value.op.name in {"tl.distributed.put", "tl.distributed.get", "tl.distributed.signal_epoch"}


def test_offsets_short_tail_and_empty_publish():
    @T.prim_func
    def transfer(X: T.Tensor((16,), "float32"), Box: T.Tensor((16,), "float32"), Ready: T.Tensor((2,), "uint64")):
        with T.Kernel(1):
            work = T.put(X[8:15], T.remote(Box[1:8], peer=1))
            T.wait(work)
            T.wait(work)
            empty = T.put(X[0:0], T.remote(Box[16:16], peer=1))
            T.wait(T.signal(T.remote(Ready[1], peer=1), 1, after=empty))

    ops = calls(transfer)
    put, empty = [op for op in ops if op.op.name == "tl.distributed.put"]
    payload = put.args[0]
    assert payload.op.name == "tl.region"
    assert (payload.args[0].indices[0].value, payload.args[-1].value) == (8, 7)
    remote_region = put.args[1].args[0]
    assert (remote_region.args[0].indices[0].value, remote_region.args[-1].value) == (1, 7)
    (pub,) = [op for op in ops if op.op.name == "tl.distributed.signal_epoch"]
    assert empty.args[0].args[-1].value == 0
    assert empty.args[1].args[0].args[-1].value == 0
    assert pub.args[0].args[0].args[0].indices[0].value == 1
    waits = [op.args[0] for op in ops if op.op.name == "tl.distributed.wait"]
    assert waits[0].same_as(waits[1])
    ir.assert_structural_equal(transfer, ir.load_json(ir.save_json(transfer)))


def test_reject_mismatched_peers():
    with pytest.raises(Exception, match="same rank"):

        @T.prim_func
        def invalid(X: T.Tensor((8,), "int32"), S: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                w = T.put(X, T.remote(X, peer=1))
                T.signal(T.remote(S[0], peer=0), 1, after=w)


def test_reject_invalid_regions():
    a = tirx.decl_buffer((4, 8), "int32")
    with pytest.raises(ValueError, match="contiguous"):
        T.remote(a[:, 0:4], peer=0)
    with pytest.raises(ValueError, match="bounds"):
        T.remote(a[4, :], peer=0)
    with pytest.raises(ValueError, match="signal slot"):
        T.remote(tirx.decl_buffer((2,), "uint64"), peer=0)
    with pytest.raises(ValueError, match="outside"):
        T.remote(a, peer=-1)
    with pytest.raises(ValueError, match="GM"):
        T.remote(tirx.decl_buffer((8,), "int32", scope="shared"), peer=0)


def test_reject_invalid_use():
    a = tirx.decl_buffer((8,), "int32")
    b = tirx.decl_buffer((4,), "int32")
    s = tirx.decl_buffer((1,), "uint64")
    with pytest.raises(ValueError, match="matching tile shapes"):
        T.put(a, T.remote(b, peer=0))
    with pytest.raises(TypeError, match="data region"):
        T.put(a, T.remote(s[0], peer=0))
    with pytest.raises(TypeError, match="uint64"):
        T.wait_signal(a[0], 1)
    with pytest.raises(ValueError, match="signal epoch"):
        T.signal(T.remote(s[0], peer=0), 0)
    with pytest.raises(TypeError, match="Work"):
        T.wait(T.remote(a, peer=0))


def test_local_frontend_unchanged():
    @T.prim_func
    def local(X: T.Tensor((16,), "int32"), Y: T.Tensor((16,), "int32")):
        with T.Kernel(1):
            tmp = T.alloc_shared((16,), "int32")
            T.copy(X, tmp)
            T.copy(tmp, Y)

    assert not calls(local)
    names = []
    tirx.stmt_functor.post_order_visit(
        local.body, lambda node: names.append(node.op.name) if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) else None
    )
    assert names.count("tl.tileop.ascend_copy") == 2


def test_pull_ag_gemm_frontend():
    import runpy
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    kernel = runpy.run_path(str(root / "testing/ascend/fixtures/distributed/ag_gemm_frontend.py"))["ag_gemm_two_rank"]
    order = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op):
            order.append(node.op.name)

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    gemms = [i for i, name in enumerate(order) if name == "tl.tileop.gemm"]
    waits = [i for i, name in enumerate(order) if name == "tl.distributed.wait"]
    assert len(gemms) == 2 and len(waits) == 1
    assert order.index("tl.distributed.get") < gemms[0] < waits[0] < gemms[1]
    # The Ascend layout_map contains object-keyed custom layouts whose full
    # structural comparator is independent of the communication frontend.
    restored = ir.load_json(ir.save_json(kernel))
    assert [op.op.name for op in calls(restored)] == [op.op.name for op in calls(kernel)]

def test_device_dsl_has_no_legacy_namespace():
    import importlib

    assert not hasattr(T, "distributed")
    assert not hasattr(T, "hcomm") and not hasattr(T, "jetty")
    with pytest.raises(ModuleNotFoundError, match="tilelang.ascend.language.distributed"):
        importlib.import_module("tilelang.ascend.language.distributed")
