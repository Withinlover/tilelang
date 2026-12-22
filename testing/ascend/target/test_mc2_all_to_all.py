"""MC2 AllToAll export, protocol and device binary checks."""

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
SYMBOL = "mc2_all_to_all_kernel"
BACKEND = "mc2_aicpu_ts"


def make_mc2_all_to_all(*, n=N, ranks=RANKS):
    if ranks != 2:
        raise ValueError("The MC2 device context is bound to two ranks")
    if n <= 0:
        raise ValueError("n must be positive")
    total = ranks * n

    @T.prim_func
    def mc2_all_to_all(
        Partial: T.Tensor((total,), "float32"),
        Received: T.Tensor((total,), "float32"),
        Bias: T.Tensor((total,), "float32"),
        Out: T.Tensor((total,), "float32"),
    ):
        with T.Kernel(BLOCKS, mesh=(ranks,)) as (rank, bx):
            work = T.mc2_all_to_all(Partial, Received, count=n)
            T.mc2_commit(work)

            for step in T.serial((total + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < total:
                    Out[i] = Partial[i] + Bias[i]

            T.mc2_wait(work)

            for step in T.serial((total + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < total:
                    Out[i] = Out[i] + Received[i]

    if n == N and ranks == RANKS:
        return mc2_all_to_all
    return mc2_all_to_all.with_attr("global_symbol", f"mc2_all_to_all_{n}")


def reference(partials, biases, n):
    """Exchange one n-element slice with each rank, including self."""
    import numpy as np

    ranks = len(partials)
    expected = []
    for rank in range(ranks):
        received = np.concatenate([partials[src][rank * n : (rank + 1) * n] for src in range(ranks)])
        expected.append((received, partials[rank] + biases[rank] + received))
    return expected


def check_all_to_all(group, engine, n):
    import numpy as np
    import torch

    rank, size = group.rank(), group.size()
    assert size == RANKS, f"the group must hold {RANKS} ranks"
    total = RANKS * n
    # Small integer-valued FP32 inputs give an exact reference and differ by rank.
    rng = np.random.default_rng(0)
    partials = [rng.integers(-8, 9, (total,)).astype(np.float32) for _ in range(size)]
    biases = [rng.integers(-5, 6, (total,)).astype(np.float32) for _ in range(size)]
    expected = reference(partials, biases, n)

    from tilelang.ascend import distributed as dist

    device = f"npu:{torch.npu.current_device()}"
    # The tensors are built on the host and copied: the CANN 9.3 operator package
    # in this environment has no fill-op kernels, so zeros/full on device fail.
    partial = torch.from_numpy(partials[rank]).to(device)
    received = torch.from_numpy(np.zeros(total, dtype=np.float32)).to(device)
    bias = torch.from_numpy(biases[rank]).to(device)
    out = torch.from_numpy(np.full(total, np.nan, dtype=np.float32)).to(device)

    ctx = dist.init(mc2=dist.Mc2Config(engine=engine, group=group))
    try:
        kernel = dist.compile_kernel(make_mc2_all_to_all(n=n), ctx=ctx)
        run = dist.launch(kernel, partial, received, bias, out, ctx=ctx)
        dist.wait(run)
    finally:
        dist.finalize(ctx=ctx)

    np.testing.assert_array_equal(received.cpu().numpy(), expected[rank][0])
    np.testing.assert_array_equal(out.cpu().numpy(), expected[rank][1])
    print(f"rank={rank} MC2 AllToAll PASS ({n} exact FP32 elements per peer)", flush=True)


def compile_artifact(artifact, path):
    path.with_suffix(".asc").write_text(artifact.source, encoding="utf-8")
    return codegen.compile_device(artifact, path_target=path)


def require_mc2_sdk():
    home = bisheng.get_cann_home()
    if not home or not Path(home, "asc/include/adv_api/hccl/hccl.h").is_file():
        pytest.skip("Requires an Ascend C SDK with the MC2 HCCL kernel API")


def test_mc2_all_to_all_export_preserves_layout():
    artifact = codegen.export_source(make_mc2_all_to_all(n=256), backend=BACKEND)
    assert artifact.device_params == ("Bias", "Out", "Partial", "Received")
    assert artifact.symbol == "mc2_all_to_all_256_kernel"
    source = artifact.source
    assert source.count("tl_dist_context.AllToAll(") == 1
    assert "AscendC::HCCL_DATA_TYPE_FP32" in source
    assert source.count("tl::dist_v3::Context tl_dist_context(tl_dist_launch") == source.count(".Finish()") == 1


def test_overlap_and_epilogue_order():
    source = codegen.export_source(make_mc2_all_to_all(n=256), backend=BACKEND).source
    prepare = source.index("tl_dist_context.AllToAll(")
    commit = source.index("tl_dist_context.Commit(")
    wait = source.index("tl_dist_context.Wait(")
    finish = source.index("tl_dist_context.Finish()")
    assert prepare < commit < wait < finish
    overlap = source[commit:wait]
    assert "Partial" in overlap and "Bias" in overlap and "Out" in overlap
    assert "Received" not in overlap
    epilogue = source[wait:finish]
    assert "Received" in epilogue and "Out" in epilogue


def test_repeat_requires_matching_commits_and_waits():
    @T.prim_func
    def matched(Partial: T.Tensor((512,), "float32"), Received: T.Tensor((512,), "float32")):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_to_all(Partial, Received, count=128, repeat=2)
            T.mc2_commit(work)
            T.mc2_commit(work)
            T.mc2_wait(work)
            T.mc2_wait(work)

    source = codegen.export_source(matched, backend=BACKEND).source
    assert source.count(".Commit(") == 2
    assert source.count(".Wait(") == 2

    @T.prim_func
    def unfinished(Partial: T.Tensor((512,), "float32"), Received: T.Tensor((512,), "float32")):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_to_all(Partial, Received, count=128, repeat=2)
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="every round"):
        codegen.export_source(unfinished, backend=BACKEND)


def test_reject_invalid_rank_count():
    with pytest.raises(ValueError, match="two ranks"):
        make_mc2_all_to_all(n=256, ranks=3)
    with pytest.raises(ValueError, match="positive"):
        make_mc2_all_to_all(n=0)


def test_mc2_all_to_all_compiles_to_aibin(tmp_path):
    require_mc2_sdk()
    artifact = codegen.export_source(make_mc2_all_to_all(n=256), backend=BACKEND)
    binary = compile_artifact(artifact, tmp_path / "kernel.aibin")
    assert binary[:4] == b"\x7fELF" and binary[16:18] == b"\x02\x00"
    assert (tmp_path / "kernel.asc").read_text(encoding="utf-8").count("tl_dist_context.AllToAll(") == 1


def load_group(spec):
    module_name, _, factory = spec.partition(":")
    return getattr(importlib.import_module(module_name), factory or "make_group")()


def run(engine, n, group_spec):
    start = time.monotonic()
    check_all_to_all(load_group(group_spec), engine, n)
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
