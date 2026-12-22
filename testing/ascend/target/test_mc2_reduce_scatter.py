"""MC2 ReduceScatter export, protocol and device binary checks."""

import argparse
import importlib
import time
from pathlib import Path

import pytest
from tilelang.ascend import language as T
from tilelang.ascend.distributed import codegen
from tilelang.contrib import bisheng

RANKS = 2
N = 16777216
BLOCKS = 28
SYMBOL = "mc2_reduce_scatter_kernel"
BACKEND = "mc2_aicpu_ts"


def make_mc2_reduce_scatter(*, n=N, ranks=RANKS, op="sum"):
    if ranks != 2:
        raise ValueError("The MC2 device context is bound to two ranks")
    if n <= 0:
        raise ValueError("n must be positive")

    @T.prim_func
    def mc2_reduce_scatter(
        Partial: T.Tensor((ranks * n,), "float32"),
        Reduced: T.Tensor((n,), "float32"),
        Bias: T.Tensor((n,), "float32"),
        Out: T.Tensor((n,), "float32"),
    ):
        with T.Kernel(BLOCKS, mesh=(ranks,)) as (rank, bx):
            work = T.mc2_reduce_scatter(Partial, Reduced, op=op)
            T.mc2_commit(work)

            for step in T.serial((n + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < n:
                    Out[i] = Partial[i] + Bias[i]

            T.mc2_wait(work)

            for step in T.serial((n + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < n:
                    Out[i] = Out[i] + Reduced[i]

    if n == N and op == "sum" and ranks == RANKS:
        return mc2_reduce_scatter
    return mc2_reduce_scatter.with_attr("global_symbol", f"mc2_reduce_scatter_{n}")


def reference(partials, biases):
    """Reduce rank-major shards and return each rank's local shard and Out."""
    import numpy as np

    ranks = len(partials)
    total = sum(partials)
    shard = partials[0].shape[0] // ranks
    return [
        (total[rank * shard : (rank + 1) * shard],
         partials[rank][:shard] + biases[rank] + total[rank * shard : (rank + 1) * shard])
        for rank in range(ranks)
    ]


def check_reduce_scatter(group, engine, n):
    import numpy as np
    import torch

    rank, size = group.rank(), group.size()
    assert size == RANKS, f"the group must hold {RANKS} ranks"
    # Small integer-valued FP32 inputs give an exact reference and differ by rank.
    rng = np.random.default_rng(0)
    partials = [rng.integers(-8, 9, (RANKS * n,)).astype(np.float32) for _ in range(size)]
    biases = [rng.integers(-5, 6, (n,)).astype(np.float32) for _ in range(size)]
    expected = reference(partials, biases)

    from tilelang.ascend import distributed as dist

    device = f"npu:{torch.npu.current_device()}"
    # The tensors are built on the host and copied: the CANN 9.3 operator package
    # in this environment has no fill-op kernels, so zeros/full on device fail.
    partial = torch.from_numpy(partials[rank]).to(device)
    reduced = torch.from_numpy(np.zeros(n, dtype=np.float32)).to(device)
    bias = torch.from_numpy(biases[rank]).to(device)
    out = torch.from_numpy(np.full(n, np.nan, dtype=np.float32)).to(device)

    ctx = dist.init(mc2=dist.Mc2Config(engine=engine, group=group))
    try:
        kernel = dist.compile_kernel(make_mc2_reduce_scatter(n=n), ctx=ctx)
        run = dist.launch(kernel, partial, reduced, bias, out, ctx=ctx)
        dist.wait(run)
    finally:
        dist.finalize(ctx=ctx)

    np.testing.assert_array_equal(reduced.cpu().numpy(), expected[rank][0])
    np.testing.assert_array_equal(out.cpu().numpy(), expected[rank][1])
    print(f"rank={rank} MC2 ReduceScatter PASS ({n} exact FP32 elements)", flush=True)


def compile_artifact(artifact, path):
    path.with_suffix(".asc").write_text(artifact.source, encoding="utf-8")
    return codegen.compile_device(artifact, path_target=path)


def require_mc2_sdk():
    home = bisheng.get_cann_home()
    if not home or not Path(home, "asc/include/adv_api/hccl/hccl.h").is_file():
        pytest.skip("Requires an Ascend C SDK with the MC2 HCCL kernel API")


def test_mc2_reduce_scatter_export_preserves_layout():
    artifact = codegen.export_source(make_mc2_reduce_scatter(n=256), backend=BACKEND)
    assert artifact.device_params == ("Bias", "Out", "Partial", "Reduced")
    assert artifact.symbol == "mc2_reduce_scatter_256_kernel"
    source = artifact.source
    assert source.count("tl_dist_context.ReduceScatter(") == 1
    assert "AscendC::HCCL_DATA_TYPE_FP32" in source
    assert "AscendC::HCCL_REDUCE_SUM" in source
    assert source.count("tl::dist_v3::Context tl_dist_context(tl_dist_launch") == source.count(".Finish()") == 1


def test_overlap_and_epilogue_order():
    source = codegen.export_source(make_mc2_reduce_scatter(n=256), backend=BACKEND).source
    prepare = source.index("tl_dist_context.ReduceScatter(")
    commit = source.index("tl_dist_context.Commit(")
    wait = source.index("tl_dist_context.Wait(")
    finish = source.index("tl_dist_context.Finish()")
    assert prepare < commit < wait < finish
    overlap = source[commit:wait]
    assert "Partial" in overlap and "Bias" in overlap and "Out" in overlap
    assert "Reduced" not in overlap
    epilogue = source[wait:finish]
    assert "Reduced" in epilogue and "Out" in epilogue


def test_repeat_requires_matching_commits_and_waits():
    @T.prim_func
    def matched(Partial: T.Tensor((512,), "float32"), Reduced: T.Tensor((256,), "float32")):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_reduce_scatter(Partial, Reduced, op="sum", repeat=2)
            T.mc2_commit(work)
            T.mc2_commit(work)
            T.mc2_wait(work)
            T.mc2_wait(work)

    source = codegen.export_source(matched, backend=BACKEND).source
    assert source.count(".Commit(") == 2
    assert source.count(".Wait(") == 2

    @T.prim_func
    def unfinished(Partial: T.Tensor((512,), "float32"), Reduced: T.Tensor((256,), "float32")):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_reduce_scatter(Partial, Reduced, op="sum", repeat=2)
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="every round"):
        codegen.export_source(unfinished, backend=BACKEND)


def test_reject_invalid_rank_count():
    with pytest.raises(ValueError, match="two ranks"):
        make_mc2_reduce_scatter(n=256, ranks=3)
    with pytest.raises(ValueError, match="positive"):
        make_mc2_reduce_scatter(n=0)
    with pytest.raises(ValueError, match="reduction"):
        make_mc2_reduce_scatter(n=256, op="avg")


def test_mc2_reduce_scatter_compiles_to_aibin(tmp_path):
    require_mc2_sdk()
    artifact = codegen.export_source(make_mc2_reduce_scatter(n=256), backend=BACKEND)
    binary = compile_artifact(artifact, tmp_path / "kernel.aibin")
    assert binary[:4] == b"\x7fELF" and binary[16:18] == b"\x02\x00"
    assert (tmp_path / "kernel.asc").read_text(encoding="utf-8").count("tl_dist_context.ReduceScatter(") == 1


def load_group(spec):
    module_name, _, factory = spec.partition(":")
    return getattr(importlib.import_module(module_name), factory or "make_group")()


def run(engine, n, group_spec):
    start = time.monotonic()
    check_reduce_scatter(load_group(group_spec), engine, n)
    print(f"Context, kernel and launch finished after {time.monotonic() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["ccu", "aicpu_ts"], default="aicpu_ts")
    parser.add_argument("--n", type=int, default=N)
    parser.add_argument(
        "--group",
        required=True,
        metavar="MODULE[:FACTORY]",
        help="framework MC2 adapter module; its factory (default make_group) returns this rank's HCCL group",
    )
    args = parser.parse_args()
    if args.n <= 0:
        parser.error("select a positive element count")
    run(args.engine, args.n, args.group)


if __name__ == "__main__":
    main()
