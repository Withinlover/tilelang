"""End-to-end pass-pipeline tests; stop immediately before device CodeGen."""

from pathlib import Path
import runpy

import pytest

import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.backend.module import create_backend_context
from tilelang.engine.lower import _prepare_device_codegen_mod, lower_to_host_device_ir

ir, tirx = tvm.ir, tvm.tirx
DIST = "tl.distributed."


def _calls(body):
    out = []

    def visit(node):
        if isinstance(node, tirx.Call) and isinstance(node.op, ir.Op):
            out.append(node)

    tirx.stmt_functor.post_order_visit(body, visit)
    return out


def _lower(func, *, auto=True):
    with tvm.transform.PassContext(config={"tl.enable_auto_schedule": auto}):
        context = create_backend_context("ascend", None, "auto")
        host, device, _, _, _ = lower_to_host_device_ir(func, context)
        for f in host.functions.values():
            assert not any(c.op.name.startswith(DIST) for c in _calls(f.body))
        return _prepare_device_codegen_mod(device)


def _assert_waits_use_submitted_work(func):
    bindings = {}

    def record(node):
        if isinstance(node, tirx.Bind) and isinstance(node.value, tirx.Call):
            bindings[node.var] = node.value

    tirx.stmt_functor.post_order_visit(func.body, record)
    for call in _calls(func.body):
        if call.op.name in {DIST + "wait", DIST + "hcomm_wait_transport"}:
            assert isinstance(call.args[0], tirx.Var)
            assert bindings[call.args[0]].op.name in {DIST + name for name in ("put", "get", "signal_epoch")}


def _assert_descriptor(call, *, base, count, mask, offset=None):
    assert call.op.name == DIST + "region"
    root, start, size, access = call.args
    assert isinstance(root, tirx.Var) and root.name == base
    assert size.value == count and access.value == mask
    if offset is not None:
        assert start.value == offset


@pytest.mark.parametrize("auto", [True, False], ids=["default", "manual"])
def test_ag_gemm_protocol_order_survives_all_passes(auto):
    root = Path(__file__).resolve().parents[3]
    ag_gemm = runpy.run_path(str(root / "testing/ascend/fixtures/distributed/ag_gemm_frontend.py"))["ag_gemm_two_rank"]
    kernel = _lower(ag_gemm, auto=auto)["ag_gemm_two_rank_kernel"]
    calls = _calls(kernel.body)
    seq = []
    for call in calls:
        op = call.op.name
        if op in {DIST + name for name in ("get", "wait")}:
            seq.append(op.removeprefix(DIST))
        elif op == "tl.ascend_gemm_l1":
            seq.append("gemm")
        elif op == "tl.ascend_copy_gm_to_cbuf":
            addr = call.args[1].args[0]
            seq.append("copy_" + addr.buffer.data.name)
    assert seq == ["copy_W", "get", "copy_A", "gemm", "wait", "copy_Inbox", "gemm"]
    (get,) = [c for c in calls if c.op.name == DIST + "get"]
    _assert_descriptor(get.args[0].args[0], base="A", count=32768, mask=1)
    _assert_descriptor(get.args[1], base="Inbox", count=32768, mask=2)
    read_only = [kernel.params[int(i)].name for i in kernel.attrs["tl.readonly_param_indices"]]
    assert set(read_only) == {"A", "W"}
    _assert_waits_use_submitted_work(kernel)


def test_query_put_get_short_tail_and_empty_publication():
    @T.prim_func
    def rma(
        X: T.Tensor((16,), "int32"),
        Box: T.Tensor((16,), "int32"),
        Local: T.Tensor((16,), "int32"),
        Ready: T.Tensor((2,), "uint64"),
        Ack: T.Tensor((2,), "uint64"),
    ):
        with T.Kernel(1):
            peer = (T.rank() + 1) % T.world_size()
            w = T.put(X[8:15], T.remote(Box[1:8], peer=peer))
            T.wait(w)
            T.wait_signal(Ready[1], 2**32 + 7)
            T.wait(T.get(T.remote(Box[1:8], peer=peer), Local[2:9]))
            empty = T.put(X[16:16], T.remote(Box[16:16], peer=peer))
            T.wait(T.signal(T.remote(Ready[1], peer=peer), 2**32 + 7, after=empty))
            T.wait(T.signal(T.remote(Ack[1], peer=peer), 2**32 + 7))

    kernel = _lower(rma)["rma_kernel"]
    calls = [c for c in _calls(kernel.body) if c.op.name.startswith(DIST)]
    names = {c.op.name.removeprefix(DIST) for c in calls}
    assert names == {"rank", "world_size", "remote", "put", "get", "wait", "signal_epoch", "hcomm_wait_transport", "wait_signal", "region"}
    put, empty = [c for c in calls if c.op.name == DIST + "put"]
    _assert_descriptor(put.args[0], base="X", offset=8, count=7, mask=1)
    _assert_descriptor(put.args[1].args[0], base="Box", offset=1, count=7, mask=2)
    (get,) = [c for c in calls if c.op.name == DIST + "get"]
    _assert_descriptor(get.args[0].args[0], base="Box", offset=1, count=7, mask=1)
    _assert_descriptor(get.args[1], base="Local", offset=2, count=7, mask=2)
    empty_pub, _ = [c for c in calls if c.op.name == DIST + "signal_epoch"]
    _assert_descriptor(empty.args[0], base="X", offset=16, count=0, mask=1)
    _assert_descriptor(empty.args[1].args[0], base="Box", offset=16, count=0, mask=2)
    _assert_descriptor(empty_pub.args[0].args[0], base="Ready", offset=1, count=1, mask=2)
    (ready_wait,) = [c for c in calls if c.op.name == DIST + "wait_signal"]
    assert ready_wait.args[1].dtype == "uint64" and ready_wait.args[1].value == 2**32 + 7
    read_only = {kernel.params[int(i)].name for i in kernel.attrs["tl.readonly_param_indices"]}
    assert read_only == {"X"}
    _assert_waits_use_submitted_work(kernel)


def test_plain_sibling_still_uses_same_automatic_pipeline():
    @T.prim_func
    def local_copy(X: T.Tensor((64,), "float32"), Y: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            tmp = T.alloc_shared((64,), "float32")
            T.copy(X, tmp)
            T.copy(tmp, Y)

    @T.prim_func
    def publish(S: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            T.wait(T.signal(T.remote(S[0], peer=1), 1))

    alone = _lower(local_copy)["local_copy_kernel"]
    pair = _lower(tvm.IRModule({"local_copy": local_copy, "publish": publish}))
    ir.assert_structural_equal(alone, pair["local_copy_kernel"], map_free_vars=True)
    assert any(c.op.name == DIST + "signal_epoch" for c in _calls(pair["publish_kernel"].body))
