"""P0 frontend contract: parsing only, never runs passes or launches a kernel."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend.language import distributed as TD

ir, tirx = tvm.ir, tvm.tirx


def calls(func):
    result = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op) and node.op.name.startswith("tl.distributed."):
            result.append(node)

    tirx.stmt_functor.post_order_visit(func.body, visit)
    return result


def test_all_nine_ops_and_work_order():
    @T.prim_func
    def transfer(
        X: T.Tensor((8, 16), "int32"),
        Inbox: T.Tensor((2, 16), "int32"),
        Ready: T.Tensor((2,), "uint64"),
        Ack: T.Tensor((2,), "uint64"),
        Out: T.Tensor((8, 16), "int32"),
    ):
        with T.Kernel(1):
            r = TD.rank()
            n = TD.world_size()
            p = (r + 1) % n
            for k in T.serial(8):
                s = k % 2
                g = k // 2 + 1
                dst = TD.remote(Inbox[s, :], peer=p)
                ready = TD.remote(Ready[s], peer=p)
                if k >= 2:
                    TD._legacy_wait_until(Ack[s], value=g - 1)
                put = TD.put(X[k, :], dst)
                TD.wait(put)
                pub = TD._legacy_put_signal(X[k, :], dst, signal=ready)
                TD.wait(pub)
                TD._legacy_wait_until(Ready[s], value=g)
                TD.wait(TD.get(dst, Out[k, :]))
                TD.wait(TD._legacy_signal(TD.remote(Ack[s], peer=p)))

    ops = calls(transfer)
    names = [op.op.name.removeprefix("tl.distributed.") for op in ops]
    assert set(names) == {"rank", "world_size", "remote", "put", "get", "wait", "signal", "put_signal", "wait_until"}
    assert [name for name in names if name not in {"rank", "world_size", "remote"}] == [
        "wait_until",
        "put",
        "wait",
        "put_signal",
        "wait",
        "wait_until",
        "get",
        "wait",
        "signal",
        "wait",
    ]
    assert [str(op.dtype) for op in ops if op.op.name in {"tl.distributed.rank", "tl.distributed.world_size"}] == ["int32", "int32"]
    for op in ops:
        if op.op.name == "tl.distributed.wait":
            assert isinstance(op.args[0], tirx.Var)
            assert op.args[0].dtype == "handle"
        if op.op.name == "tl.distributed.put_signal":
            assert str(op.args[-1].dtype) == "uint64"
            assert op.args[-1].value == 1

    binds = []
    tirx.stmt_functor.post_order_visit(transfer.body, lambda node: binds.append(node) if isinstance(node, tirx.Bind) else None)
    for op in (op for op in ops if op.op.name == "tl.distributed.wait"):
        binding = next(b for b in binds if b.var.same_as(op.args[0]))
        assert binding.value.op.name in {"tl.distributed.put", "tl.distributed.get", "tl.distributed.put_signal", "tl.distributed.signal"}


def test_offsets_short_tail_and_empty_publish():
    @T.prim_func
    def transfer(X: T.Tensor((16,), "float32"), Box: T.Tensor((16,), "float32"), Ready: T.Tensor((2,), "uint64")):
        with T.Kernel(1):
            work = TD.put(X[8:15], TD.remote(Box[1:8], peer=1))
            TD.wait(work)
            TD.wait(work)
            TD.wait(TD._legacy_put_signal(X[0:0], TD.remote(Box[16:16], peer=1), signal=TD.remote(Ready[1], peer=1)))

    ops = calls(transfer)
    (put,) = [op for op in ops if op.op.name == "tl.distributed.put"]
    payload = put.args[0]
    assert payload.op.name == "tl.region"
    assert (payload.args[0].indices[0].value, payload.args[-1].value) == (8, 7)
    remote_region = put.args[1].args[0]
    assert (remote_region.args[0].indices[0].value, remote_region.args[-1].value) == (1, 7)
    (pub,) = [op for op in ops if op.op.name == "tl.distributed.put_signal"]
    assert pub.args[0].args[-1].value == 0
    assert pub.args[1].args[0].args[-1].value == 0
    assert pub.args[2].args[0].args[0].indices[0].value == 1
    waits = [op.args[0] for op in ops if op.op.name == "tl.distributed.wait"]
    assert waits[0].same_as(waits[1])
    ir.assert_structural_equal(transfer, ir.load_json(ir.save_json(transfer)))


def test_reject_mismatched_peers():
    with pytest.raises(Exception, match="same peer"):

        @T.prim_func
        def invalid(X: T.Tensor((8,), "int32"), S: T.Tensor((1,), "uint64")):
            with T.Kernel(1):
                TD.wait(TD._legacy_put_signal(X, TD.remote(X, peer=1), signal=TD.remote(S[0], peer=0)))


def test_reject_invalid_regions():
    a = tirx.decl_buffer((4, 8), "int32")
    with pytest.raises(ValueError, match="contiguous"):
        TD.remote(a[:, 0:4], peer=0)
    with pytest.raises(ValueError, match="bounds"):
        TD.remote(a[4, :], peer=0)
    with pytest.raises(ValueError, match="signal slot"):
        TD.remote(tirx.decl_buffer((2,), "uint64"), peer=0)
    with pytest.raises(ValueError, match="outside"):
        TD.remote(a, peer=-1)
    with pytest.raises(ValueError, match="GM"):
        TD.remote(tirx.decl_buffer((8,), "int32", scope="shared"), peer=0)


def test_reject_invalid_use():
    a = tirx.decl_buffer((8,), "int32")
    b = tirx.decl_buffer((4,), "int32")
    s = tirx.decl_buffer((1,), "uint64")
    with pytest.raises(ValueError, match="matching tile shapes"):
        TD.put(a, TD.remote(b, peer=0))
    with pytest.raises(TypeError, match="data region"):
        TD.put(a, TD.remote(s[0], peer=0))
    with pytest.raises(TypeError, match="uint64"):
        TD._legacy_wait_until(a[0], value=1)
    with pytest.raises(ValueError, match="signal increment"):
        TD._legacy_signal(TD.remote(s[0], peer=0), value=0)
    with pytest.raises(TypeError, match="Work"):
        TD.wait(TD.remote(a, peer=0))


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


def test_design_appendix_ag_gemm():
    import runpy
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    kernel = runpy.run_path(str(root / "examples/ascend/p0_communication/ag_gemm_frontend.py"))["ag_gemm_two_rank"]
    order = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op):
            order.append(node.op.name)

    tirx.stmt_functor.post_order_visit(kernel.body, visit)
    gemms = [i for i, name in enumerate(order) if name == "tl.tileop.gemm"]
    waits = [i for i, name in enumerate(order) if name == "tl.distributed.wait_until"]
    assert len(gemms) == 2 and len(waits) == 2
    assert order.index("tl.distributed.put_signal") < gemms[0] < waits[1] < gemms[1] < order.index("tl.distributed.signal")
    # The Ascend layout_map contains object-keyed custom layouts whose full
    # structural comparator is independent of the communication frontend.
    restored = ir.load_json(ir.save_json(kernel))
    assert [op.op.name for op in calls(restored)] == [op.op.name for op in calls(kernel)]
