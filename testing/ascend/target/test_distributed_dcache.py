"""Buffer-level scalar cache selection in the V3 device source."""

import pytest

from tilelang import tvm
from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


@T.prim_func
def fetch(X: T.Tensor((16,), "int32"), Y: T.Tensor((16,), "int32"), Weight: T.Tensor((16,), "int32"), Out: T.Tensor((2,), "int32")):
    with T.Kernel(1, mesh=(2,)) as (rank, bx):
        view = tvm.tirx.decl_buffer((8,), "int32", data=Y.data, elem_offset=8)
        Out[0] = view[1] + Weight[0]
        ch = T.channel(1 - rank, protocol="ub_ctp")
        T.read(ch, T.remote(X[:], peer=1 - rank), Y[:])
        T.drain(ch)
        Out[1] = Y[2] + Weight[1]


def exchange(mode):
    @T.prim_func
    def kernel(
        X: T.Tensor((16,), "int32"),
        Y: T.Tensor((16,), "int32"),
        Flag: T.Tensor((8,), "uint64"),
        Weight: T.Tensor((16,), "int32"),
        Out: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            if mode == "may_alias":
                T.annotate_restrict_buffers(Y, Weight)
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            epoch = T.atomic_load(Flag[1], "relaxed", scope="window") if mode == "dynamic" else 1
            if mode in ("notify", "dynamic", "may_alias"):
                T.write(ch, X[:], T.remote(Y[:], peer=p), notify=(T.remote(Flag[0], peer=p), epoch))
            else:
                T.write(ch, X[:], T.remote(Y[:], peer=p))
            T.drain(ch)
            if mode == "value":
                T.write(ch, 1, T.remote(Flag[0], peer=p))
                T.drain(ch)
            T.wait_until(Flag[0], epoch, cond="eq", scope="window")
            Out[0] = Y[3] + Weight[0]

    return kernel


def test_read_destination_and_aliased_preload():
    source = export_source(fetch).source
    assert source.count("tl::read_gm_bypass_dcache(") == 2
    assert "Weight[0]" in source and "Weight[1]" in source
    assert source.count("tl::write_gm_bypass_dcache(") == 2


@pytest.mark.parametrize("mode", ["notify", "value", "external", "dynamic", "may_alias"])
def test_signal_publication(mode):
    source = export_source(exchange(mode)).source
    assert "tl::read_gm_bypass_dcache(((__gm__ int32_t*)Y + 3)" in source
    if mode in ("notify", "value"):
        assert "Weight[0]" in source
    else:
        assert "tl::read_gm_bypass_dcache(((__gm__ int32_t*)Weight + 0)" in source


def test_indirect_store_after_read():
    @T.prim_func
    def indirect(
        X: T.Tensor((16,), "int32"), Index: T.Tensor((16,), "int32"), Weight: T.Tensor((8,), "int32"), Out: T.Tensor((8,), "int32")
    ):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            ch = T.channel(1 - rank, protocol="ub_ctp")
            T.read(ch, T.remote(X[:], peer=1 - rank), Index[:])
            T.drain(ch)
            Out[Index[0] % 8] = Weight[0]

    source = export_source(indirect).source
    assert "tl::read_gm_bypass_dcache(((__gm__ int32_t*)Index + 0)" in source
    assert "Weight[0]" in source


def test_remote_write_without_wait_protects_preloads():
    @T.prim_func
    def send(X: T.Tensor((16,), "int32"), Y: T.Tensor((16,), "int32"), Flag: T.Tensor((8,), "uint64"), Out: T.Tensor((2,), "uint64")):
        with T.Kernel(1, mesh=(2,)) as (rank, bx):
            p = 1 - rank
            ch = T.channel(p, protocol="ub_ctp")
            Out[0] = Flag[1]
            Out[1] = T.uint64(Y[0] + X[0])
            T.write(ch, X[:], T.remote(Y[:], peer=p), notify=(T.remote(Flag[0], peer=p), 1))
            T.drain(ch)

    source = export_source(send).source
    assert "tl::read_gm_bypass_dcache(((__gm__ uint64_t*)Flag + 1)" in source
    assert "tl::read_gm_bypass_dcache(((__gm__ int32_t*)Y + 0)" in source
    assert "X[0]" in source


@pytest.mark.parametrize("duplicate", [False, True])
def test_rank_and_lane_specific_publishers(duplicate):
    @T.prim_func
    def send(
        X: T.Tensor((2, 8), "int32"),
        Y: T.Tensor((2, 8), "int32"),
        Flag: T.Tensor((2, 8), "uint64"),
        Weight: T.Tensor((2,), "int32"),
        Out: T.Tensor((2,), "int32"),
    ):
        with T.Kernel(2, mesh=(2,)) as (rank, bx):
            if rank == 0:
                ch = T.channel(1, protocol="ub_ctp", lane=bx)
                T.write(ch, X[bx, :], T.remote(Y[bx, :], peer=1), notify=(T.remote(Flag[bx, 0], peer=1), bx + 1))
                T.drain(ch)
                if duplicate:
                    T.write(ch, bx + 1, T.remote(Flag[bx, 0], peer=1))
                    T.drain(ch)
            else:
                T.wait_until(Flag[bx, 0], bx + 1, cond="eq", scope="window")
                Out[bx] = Y[bx, 0] + Weight[bx]

    result = export_source(send)
    assert result.source.count("tl::read_gm_bypass_dcache(") == (2 if duplicate else 1)
    if duplicate:
        with pytest.raises(ValueError, match="Ambiguous publishers"):
            result.verify_communication()
    else:
        assert sum(e["kind"] == "consume" for e in result.verify_communication()["edges"]) == 2
