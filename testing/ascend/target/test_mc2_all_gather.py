"""MC2 AllGather export, protocol and device binary checks."""

from pathlib import Path

import pytest
from tilelang.ascend import language as T
from tilelang.ascend.distributed import codegen
from tilelang.contrib import bisheng

RANKS = 2
N = 16777216
BLOCKS = 28
SYMBOL = "mc2_all_gather_kernel"
BACKEND = "mc2_aicpu_ts"


def make_mc2_all_gather(*, n=N, ranks=RANKS):
    if ranks != 2:
        raise ValueError("The MC2 device context is bound to two ranks")
    if n <= 0:
        raise ValueError("n must be positive")
    total = n * ranks

    @T.prim_func
    def mc2_all_gather(
        Input: T.Tensor((n,), "float32"),
        Output: T.Tensor((total,), "float32"),
        Bias: T.Tensor((total,), "float32"),
        Out: T.Tensor((total,), "float32"),
    ):
        with T.Kernel(BLOCKS, mesh=(ranks,)) as (rank, bx):
            work = T.mc2_all_gather(Input, Output, world_size=ranks)
            T.mc2_commit(work)

            for step in T.serial((total + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < total:
                    Out[i] = Bias[i]

            T.mc2_wait(work)

            for step in T.serial((total + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < total:
                    Out[i] = Out[i] + Output[i]

    if n == N and ranks == RANKS:
        return mc2_all_gather
    return mc2_all_gather.with_attr("global_symbol", f"mc2_all_gather_{n}")


def compile_artifact(artifact, path):
    path.with_suffix(".asc").write_text(artifact.source, encoding="utf-8")
    return codegen.compile_device(artifact, path_target=path)


def require_mc2_sdk():
    home = bisheng.get_cann_home()
    if not home or not Path(home, "asc/include/adv_api/hccl/hccl.h").is_file():
        pytest.skip("Requires an Ascend C SDK with the MC2 HCCL kernel API")


def test_mc2_all_gather_export_preserves_layout():
    artifact = codegen.export_source(make_mc2_all_gather(n=256), backend=BACKEND)
    assert artifact.device_params == ("Bias", "Input", "Out", "Output")
    assert artifact.symbol == "mc2_all_gather_256_kernel"
    source = artifact.source
    assert source.count("tl_dist_context.AllGather(") == 1
    assert "AscendC::HCCL_DATA_TYPE_FP32" in source
    assert "tl::dist_v3::GatherLayout{(uint32_t)2, (uint64_t)256, (uint64_t)0, (uint64_t)1}" in source
    assert source.count("tl::dist_v3::Context tl_dist_context(tl_dist_launch") == source.count(".Finish()") == 1


def test_overlap_and_epilogue_order():
    source = codegen.export_source(make_mc2_all_gather(n=256), backend=BACKEND).source
    prepare = source.index("tl_dist_context.AllGather(")
    commit = source.index("tl_dist_context.Commit(")
    wait = source.index("tl_dist_context.Wait(")
    finish = source.index("tl_dist_context.Finish()")
    assert prepare < commit < wait < finish
    overlap = source[commit:wait]
    assert "Bias" in overlap and "Out" in overlap
    assert "Output" not in overlap
    epilogue = source[wait:finish]
    assert "Output" in epilogue and "Out" in epilogue


def test_mc2_all_gather_signature_options():
    @T.prim_func
    def gather(Input: T.Tensor((256,), "float32"), Output: T.Tensor((640,), "float32")):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_gather(
                Input, Output, world_size=2, send_count=128, stride_count=320, repeat=2, commit=True
            )
            T.mc2_wait(work)
            T.mc2_wait(work)

    source = codegen.export_source(gather, backend=BACKEND).source
    assert "GatherLayout{(uint32_t)2, (uint64_t)128, (uint64_t)320, (uint64_t)2}" in source
    assert source.count("tl_dist_context.AllGather<true>(") == 1
    assert ".Commit(" not in source


def test_repeat_requires_matching_commits_and_waits():
    @T.prim_func
    def matched(Input: T.Tensor((256,), "float32"), Output: T.Tensor((512,), "float32")):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_gather(Input, Output, world_size=2, repeat=2)
            T.mc2_commit(work)
            T.mc2_commit(work)
            T.mc2_wait(work)
            T.mc2_wait(work)

    source = codegen.export_source(matched, backend=BACKEND).source
    assert source.count(".Commit(") == 2
    assert source.count(".Wait(") == 2

    @T.prim_func
    def unfinished(Input: T.Tensor((256,), "float32"), Output: T.Tensor((512,), "float32")):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_gather(Input, Output, world_size=2, repeat=2)
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="every round"):
        codegen.export_source(unfinished, backend=BACKEND)


def test_reject_invalid_rank_count():
    with pytest.raises(ValueError, match="two ranks"):
        make_mc2_all_gather(n=256, ranks=3)
    with pytest.raises(ValueError, match="positive"):
        make_mc2_all_gather(n=0)


def test_mc2_all_gather_compiles_to_aibin(tmp_path):
    require_mc2_sdk()
    artifact = codegen.export_source(make_mc2_all_gather(n=256), backend=BACKEND)
    binary = compile_artifact(artifact, tmp_path / "kernel.aibin")
    assert binary[:4] == b"\x7fELF" and binary[16:18] == b"\x02\x00"
    assert (tmp_path / "kernel.asc").read_text(encoding="utf-8").count("tl_dist_context.AllGather(") == 1
