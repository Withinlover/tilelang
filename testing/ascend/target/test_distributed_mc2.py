import pytest

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import export_source


@T.prim_func
def gather(src: T.Tensor((64,), "float32"), dst: T.Tensor((128,), "float32"), result: T.Tensor((1,), "float32")):
    with T.Kernel(1):
        work = T.mc2_all_gather(src, dst)
        T.mc2_commit(work)
        T.mc2_wait(work)
        result[0] = dst[0] + dst[64]


@pytest.mark.parametrize("backend", ["mc2_aicpu_ts", "mc2_ccu"])
def test_mc2_all_gather_prepare_commit_wait_is_not_jetty(backend):
    source = export_source(gather, backend=backend).source
    assert "distributed_mc2.h" in source
    assert ("#define TL_MC2_CCU 1" in source) == (backend == "mc2_ccu")
    assert "AscendC::HCCL_DATA_TYPE_FP32" in source
    order = [source.index(mark) for mark in (".AllGather(", ".Commit(", ".Wait(", ".Finish(")]
    assert order == sorted(set(order))
    assert ".Enqueue" not in source


def test_no_default_aiv_export_for_mc2():
    with pytest.raises(ValueError, match="explicit MC2 backend"):
        export_source(gather, backend="jetty")


def test_reject_wait_before_commit():
    @T.prim_func
    def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            work = T.mc2_all_gather(src, dst)
            T.mc2_wait(work)
            T.mc2_commit(work)

    with pytest.raises(ValueError, match="Prepare -> Commit -> Wait"):
        export_source(bad, backend="mc2_aicpu_ts")


def test_mc2_work_cannot_use_aiv_wait():
    with pytest.raises(Exception, match="expects an AIV communication Work"):
        @T.prim_func
        def bad(src: T.Tensor((64,), "int32"), dst: T.Tensor((128,), "int32")):
            with T.Kernel(1):
                work = T.mc2_all_gather(src, dst)
                T.wait(work)
