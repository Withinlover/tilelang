import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


def test_ascend_mesh_keeps_legacy_grid_and_export_metadata():
    @T.prim_func
    def local(x: T.Tensor((4,), "int32")):
        with T.Kernel(4) as bx:
            x[bx] = 0

    assert local.attrs.get("tl.distributed.mesh_shape") is None

    @T.prim_func
    def mesh(src: T.Tensor((128,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(mesh=(2, 2), blocks=2) as (row, col, bx):
            peer = row * 2 + (1 - col)
            work = T.get(T.remote(src[bx * 64 : bx * 64 + 64], peer=peer), dst[bx * 64 : bx * 64 + 64])
            T.wait(work)

    artifact = export_source(mesh, backend="aiv_ub_mem_mesh")
    assert artifact.mesh_shape == (2, 2)
    assert artifact.blocks == 2
    assert ".Get(" in artifact.source
    assert ".Wait(" in artifact.source


def test_window_get_and_channel_read_have_different_visibility():
    @T.prim_func
    def read_both(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            target = T.remote(src, peer=1)
            w = T.get(target, dst)
            T.wait(w)
            ch = T.channel(1)
            r = T.read(ch, target, dst)
            T.wait(r)
            T.acquire(dst)

    source = export_source(read_both, backend="jetty").source
    assert source.count(".EnqueueRead(") == 2
    assert source.count(".WaitCompletion(") == 1
    assert source.count(".WaitTransport(") == 1
    assert source.index(".WaitCompletion(") < source.index(".WaitTransport(") < source.index(".Acquire(")


def test_channel_release_does_not_publish():
    @T.prim_func
    def publish(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32"), flag: T.Tensor((1,), "uint64")):
        with T.Kernel(1):
            ch = T.channel(1)
            w = T.write(ch, src, T.remote(dst, peer=1))
            T.release(after=w)
            n = T.notify(ch, T.remote(flag[0], peer=1), 1)
            T.wait(n)

    source = export_source(publish, backend="jetty").source
    assert source.count(".EnqueueSignal(") == 1
    assert source.index(".EnqueueWrite(") < source.index(".Release(") < source.index(".EnqueueSignal(")


def test_channel_mismatch_is_rejected():
    with pytest.raises(Exception, match="channel peer must match"):
        @T.prim_func
        def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((64,), "int32")):
            with T.Kernel(1):
                w = T.read(T.channel(1), T.remote(src, peer=0), dst)
                T.wait(w)
