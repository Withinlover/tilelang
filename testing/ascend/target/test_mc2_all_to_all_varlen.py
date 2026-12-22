"""MC2 AllToAllV export, protocol and device binary checks."""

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
BACKEND = "mc2_aicpu_ts"


def make_mc2_all_to_all_varlen(*, n=N, ranks=RANKS):
    if ranks != 2:
        raise ValueError("The MC2 device context is bound to two ranks")
    if n <= 0:
        raise ValueError("n must be positive")
    total = ranks * n

    @T.prim_func
    def mc2_all_to_all_varlen(
        Source: T.Tensor((total,), "float32"),
        Received: T.Tensor((total,), "float32"),
        SendCounts: T.Tensor((ranks,), "uint64"),
        SendDispls: T.Tensor((ranks,), "uint64"),
        RecvCounts: T.Tensor((ranks,), "uint64"),
        RecvDispls: T.Tensor((ranks,), "uint64"),
        Bias: T.Tensor((total,), "float32"),
        Out: T.Tensor((total,), "float32"),
    ):
        with T.Kernel(BLOCKS, mesh=(ranks,)) as (rank, bx):
            work = T.mc2_all_to_all_varlen(
                Source,
                Received,
                send_counts=SendCounts,
                send_displs=SendDispls,
                recv_counts=RecvCounts,
                recv_displs=RecvDispls,
            )
            T.mc2_commit(work)

            for step in T.serial((total + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < total:
                    Out[i] = Source[i] + Bias[i]

            T.mc2_wait(work)

            for step in T.serial((total + BLOCKS - 1) // BLOCKS):
                i = step * BLOCKS + bx
                if i < total:
                    Out[i] = Out[i] + Received[i]

    if n == N and ranks == RANKS:
        return mc2_all_to_all_varlen
    return mc2_all_to_all_varlen.with_attr("global_symbol", f"mc2_all_to_all_varlen_{n}")


def _varlen_tables(n):
    """Asymmetric per-rank tables: rank 0 sends split first, rank 1 sends rest first."""
    import numpy as np

    split = n // 2
    rest = n - split
    return (
        [np.array([split, rest], dtype=np.uint64), np.array([rest, split], dtype=np.uint64)],
        [np.array([0, split], dtype=np.uint64), np.array([n, n + rest], dtype=np.uint64)],
        [np.array([split, rest], dtype=np.uint64), np.array([rest, split], dtype=np.uint64)],
        [np.array([0, split], dtype=np.uint64), np.array([n, n + rest], dtype=np.uint64)],
    )


def reference(partials, biases, n):
    """Gather variable-length slices according to the deterministic tables."""
    import numpy as np

    ranks = len(partials)
    send_counts, send_displs, recv_counts, recv_displs = _varlen_tables(n)
    total = ranks * n
    expected = []
    for rank in range(ranks):
        received = np.zeros(total, dtype=np.float32)
        for src in range(ranks):
            count = int(send_counts[src][rank])
            assert count == int(recv_counts[rank][src])
            from_offset = int(send_displs[src][rank])
            to_offset = int(recv_displs[rank][src])
            received[to_offset : to_offset + count] = partials[src][from_offset : from_offset + count]
        expected.append((received, partials[rank] + biases[rank] + received))
    return expected


def check_all_to_all_varlen(group, engine, n):
    import numpy as np
    import torch

    rank, size = group.rank(), group.size()
    assert size == RANKS, f"the group must hold {RANKS} ranks"
    total = RANKS * n
    send_counts, send_displs, recv_counts, recv_displs = _varlen_tables(n)
    rng = np.random.default_rng(0)
    partials = [rng.integers(-8, 9, (total,)).astype(np.float32) for _ in range(size)]
    biases = [rng.integers(-5, 6, (total,)).astype(np.float32) for _ in range(size)]
    expected = reference(partials, biases, n)

    from tilelang.ascend import distributed as dist

    device = f"npu:{torch.npu.current_device()}"
    source = torch.from_numpy(partials[rank]).to(device)
    received = torch.from_numpy(np.zeros(total, dtype=np.float32)).to(device)
    sc = torch.from_numpy(send_counts[rank]).to(device)
    sd = torch.from_numpy(send_displs[rank]).to(device)
    rc = torch.from_numpy(recv_counts[rank]).to(device)
    rd = torch.from_numpy(recv_displs[rank]).to(device)
    bias = torch.from_numpy(biases[rank]).to(device)
    out = torch.from_numpy(np.full(total, np.nan, dtype=np.float32)).to(device)

    ctx = dist.init(mc2=dist.Mc2Config(engine=engine, group=group))
    try:
        kernel = dist.compile_kernel(make_mc2_all_to_all_varlen(n=n), ctx=ctx)
        run = dist.launch(kernel, source, received, sc, sd, rc, rd, bias, out, ctx=ctx)
        dist.wait(run)
    finally:
        dist.finalize(ctx=ctx)

    np.testing.assert_array_equal(received.cpu().numpy(), expected[rank][0])
    np.testing.assert_array_equal(out.cpu().numpy(), expected[rank][1])
    print(f"rank={rank} MC2 AllToAllV PASS ({n} FP32 elements per rank)", flush=True)


def test_mc2_all_to_all_varlen_export_preserves_layout():
    artifact = codegen.export_source(make_mc2_all_to_all_varlen(n=256), backend=BACKEND)
    assert artifact.device_params == (
        "Bias",
        "Out",
        "Received",
        "RecvCounts",
        "RecvDispls",
        "SendCounts",
        "SendDispls",
        "Source",
    )
    assert artifact.symbol == "mc2_all_to_all_varlen_256_kernel"
    source = artifact.source
    assert source.count("tl_dist_context.AllToAllV(") == 1
    assert "AscendC::HCCL_DATA_TYPE_FP32" in source
    assert source.count("tl::dist_v3::Context tl_dist_context(tl_dist_launch") == source.count(".Finish()") == 1


def test_overlap_and_epilogue_order():
    source = codegen.export_source(make_mc2_all_to_all_varlen(n=256), backend=BACKEND).source
    prepare = source.index("tl_dist_context.AllToAllV(")
    commit = source.index("tl_dist_context.Commit(")
    wait = source.index("tl_dist_context.Wait(")
    finish = source.index("tl_dist_context.Finish()")
    assert prepare < commit < wait < finish
    overlap = source[commit:wait]
    assert "Source" in overlap and "Bias" in overlap and "Out" in overlap
    assert "Received" not in overlap
    epilogue = source[wait:finish]
    assert "Received" in epilogue and "Out" in epilogue


def test_repeat_requires_matching_commits_and_waits():
    @T.prim_func
    def matched(
        Source: T.Tensor((512,), "float32"),
        Received: T.Tensor((512,), "float32"),
        SendCounts: T.Tensor((2,), "uint64"),
        SendDispls: T.Tensor((2,), "uint64"),
        RecvCounts: T.Tensor((2,), "uint64"),
        RecvDispls: T.Tensor((2,), "uint64"),
    ):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_to_all_varlen(
                Source,
                Received,
                send_counts=SendCounts,
                send_displs=SendDispls,
                recv_counts=RecvCounts,
                recv_displs=RecvDispls,
                repeat=2,
            )
            T.mc2_commit(work)
            T.mc2_commit(work)
            T.mc2_wait(work)
            T.mc2_wait(work)

    source = codegen.export_source(matched, backend=BACKEND).source
    assert source.count(".Commit(") == 2
    assert source.count(".Wait(") == 2

    @T.prim_func
    def unfinished(
        Source: T.Tensor((512,), "float32"),
        Received: T.Tensor((512,), "float32"),
        SendCounts: T.Tensor((2,), "uint64"),
        SendDispls: T.Tensor((2,), "uint64"),
        RecvCounts: T.Tensor((2,), "uint64"),
        RecvDispls: T.Tensor((2,), "uint64"),
    ):
        with T.Kernel(BLOCKS, mesh=(2,)) as (rank, bx):
            work = T.mc2_all_to_all_varlen(
                Source,
                Received,
                send_counts=SendCounts,
                send_displs=SendDispls,
                recv_counts=RecvCounts,
                recv_displs=RecvDispls,
                repeat=2,
            )
            T.mc2_commit(work)
            T.mc2_wait(work)

    with pytest.raises(ValueError, match="every round"):
        codegen.export_source(unfinished, backend=BACKEND)


def test_reject_invalid_rank_count():
    with pytest.raises(ValueError, match="two ranks"):
        make_mc2_all_to_all_varlen(n=256, ranks=3)
    with pytest.raises(ValueError, match="positive"):
        make_mc2_all_to_all_varlen(n=0)


def test_mc2_all_to_all_varlen_compiles_to_aibin(tmp_path):
    require_mc2_sdk()
    artifact = codegen.export_source(make_mc2_all_to_all_varlen(n=256), backend=BACKEND)
    binary = compile_artifact(artifact, tmp_path / "kernel.aibin")
    assert binary[:4] == b"\x7fELF" and binary[16:18] == b"\x02\x00"
    assert (tmp_path / "kernel.asc").read_text(encoding="utf-8").count("tl_dist_context.AllToAllV(") == 1


def compile_artifact(artifact, path):
    path.with_suffix(".asc").write_text(artifact.source, encoding="utf-8")
    return codegen.compile_device(artifact, path_target=path)


def require_mc2_sdk():
    home = bisheng.get_cann_home()
    if not home or not Path(home, "asc/include/adv_api/hccl/hccl.h").is_file():
        pytest.skip("Requires an Ascend C SDK with the MC2 HCCL kernel API")


def load_group(spec):
    module_name, _, factory = spec.partition(":")
    return getattr(importlib.import_module(module_name), factory or "make_group")()


def run(engine, n, group_spec):
    start = time.monotonic()
    check_all_to_all_varlen(load_group(group_spec), engine, n)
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
