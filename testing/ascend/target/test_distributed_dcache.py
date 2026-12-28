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
            if mode in ("notify", "dynamic", "may_alias", "next_epoch"):
                T.write(ch, X[:], T.remote(Y[:], peer=p), notify=(T.remote(Flag[0], peer=p), epoch))
            else:
                T.write(ch, X[:], T.remote(Y[:], peer=p))
            T.drain(ch)
            if mode == "value":
                T.write(ch, 1, T.remote(Flag[0], peer=p))
                T.drain(ch)
            if mode != "may_alias":
                # A different epoch may be published outside this launch.
                T.wait_until(Flag[0], 2 if mode == "next_epoch" else epoch, cond="eq", scope="window")
            Out[0] = Y[3] + Weight[0]

    return kernel


def test_read_destination_and_aliased_preload():
    source = export_source(fetch).source
    assert source.count("tl::read_gm_bypass_dcache(") == 2
    assert "Weight[0]" in source and "Weight[1]" in source
    assert source.count("tl::write_gm_bypass_dcache(") == 2


@pytest.mark.parametrize("mode", ["notify", "value", "external", "dynamic", "may_alias", "next_epoch"])
def test_wait_or_alias_keeps_conservative_bypass(mode):
    source = export_source(exchange(mode)).source
    assert "tl::read_gm_bypass_dcache(((__gm__ int32_t*)Y + 3)" in source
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
