"""MC2 AllToAllVWrite export, protocol and device binary checks."""

import argparse
import importlib
import os
import time
from pathlib import Path

import pytest
from tilelang.ascend import language as T
from tilelang.ascend.distributed import codegen
from tilelang.contrib import bisheng

RANKS = 2
N = 16777216
BLOCKS = 28
BACKEND = "mc2_ccu"


def make_mc2_all_to_all_v_write(*, n=N, ranks=RANKS):
    if ranks != 2:
        raise ValueError("The MC2 device context is bound to two ranks")
    if n <= 0:
        raise ValueError("n must be positive")
    total = ranks * n

    @T.prim_func
    def mc2_all_to_all_v_write(
        Source: T.Tensor((total,), "float32"),
        SendOffsets: T.Tensor((ranks,), "uint64"),
        SendSizes: T.Tensor((ranks,), "uint64"),
        Bias: T.Tensor((total,), "float32"),
        Out: T.Tensor((total,), "float32"),
    ):
        with T.Kernel(BLOCKS, mesh=(ranks,)) as (rank, bx):
            work = T.mc2_all_to_all_v_write(
                Source,
                send_offsets=SendOffsets,
                send_sizes=SendSizes,
                remote_win_offset=rank * n * 4,
                local_data_size=n * 4,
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
                    Out[i] = Out[i] + Source[i]

    if n == N and ranks == RANKS:
        return mc2_all_to_all_v_write
    return mc2_all_to_all_v_write.with_attr("global_symbol", f"mc2_all_to_all_v_write_{n}")


def test_mc2_all_to_all_v_write_export_preserves_layout():
    artifact = codegen.export_source(make_mc2_all_to_all_v_write(n=256), backend=BACKEND)
    assert artifact.device_params == ("Bias", "Out", "SendOffsets", "SendSizes", "Source")
    assert artifact.symbol == "mc2_all_to_all_v_write_256_kernel"
    source = artifact.source
    assert source.count("tl_dist_context.AllToAllVWrite(") == 1
    assert source.count("tl::dist_v3::Context tl_dist_context(tl_dist_launch") == source.count(".Finish()") == 1


def test_overlap_and_epilogue_order():
    source = codegen.export_source(make_mc2_all_to_all_v_write(n=256), backend=BACKEND).source
    prepare = source.index("tl_dist_context.AllToAllVWrite(")
    commit = source.index("tl_dist_context.Commit(")
    wait = source.index("tl_dist_context.Wait(")
    finish = source.index("tl_dist_context.Finish()")
    assert prepare < commit < wait < finish
    overlap = source[commit:wait]
    assert "Source" in overlap and "Bias" in overlap and "Out" in overlap
    epilogue = source[wait:finish]
    assert "Source" in epilogue and "Out" in epilogue


def test_reject_invalid_rank_count():
    with pytest.raises(ValueError, match="two ranks"):
        make_mc2_all_to_all_v_write(n=256, ranks=3)
    with pytest.raises(ValueError, match="positive"):
        make_mc2_all_to_all_v_write(n=0)


def test_mc2_aicpu_ts_rejected():
    with pytest.raises(NotImplementedError, match="CCU"):
        codegen.export_source(make_mc2_all_to_all_v_write(n=256), backend="mc2_aicpu_ts")


def test_mc2_all_to_all_v_write_compiles_to_aibin(tmp_path):
    require_mc2_sdk()
    artifact = codegen.export_source(make_mc2_all_to_all_v_write(n=256), backend=BACKEND)
    binary = compile_artifact(artifact, tmp_path / "kernel.aibin")
    assert binary[:4] == b"\x7fELF" and binary[16:18] == b"\x02\x00"
    assert (tmp_path / "kernel.asc").read_text(encoding="utf-8").count("tl_dist_context.AllToAllVWrite(") == 1


def reference(partials, biases, n):
    """Compute each rank's receive window and local output from the sender slices."""
    import numpy as np

    ranks = len(partials)
    expected = []
    for rank in range(ranks):
        window = np.concatenate([partials[src][rank * n : (rank + 1) * n] for src in range(ranks)])
        expected.append((window, 2 * partials[rank] + biases[rank]))
    return expected


def check_all_to_all_v_write(group, engine, n):
    import numpy as np
    import torch

    rank, size = group.rank(), group.size()
    assert size == RANKS, f"the group must hold {RANKS} ranks"
    total = RANKS * n
    send_offsets = np.arange(size, dtype=np.uint64) * (n * 4)
    send_sizes = np.full(size, n * 4, dtype=np.uint64)
    rng = np.random.default_rng(0)
    partials = [rng.integers(-8, 9, (total,)).astype(np.float32) for _ in range(size)]
    biases = [rng.integers(-5, 6, (total,)).astype(np.float32) for _ in range(size)]
    expected = reference(partials, biases, n)

    from tilelang.ascend import distributed as dist

    device = f"npu:{torch.npu.current_device()}"
    source = torch.from_numpy(partials[rank]).to(device)
    offsets = torch.from_numpy(send_offsets).to(device)
    sizes = torch.from_numpy(send_sizes).to(device)
    bias = torch.from_numpy(biases[rank]).to(device)
    out = torch.from_numpy(np.full(total, np.nan, dtype=np.float32)).to(device)

    ctx = dist.init(mc2=dist.Mc2Config(engine=engine, group=group))
    try:
        kernel = dist.compile_kernel(make_mc2_all_to_all_v_write(n=n), ctx=ctx)
        run = dist.launch(kernel, source, offsets, sizes, bias, out, ctx=ctx)
        dist.wait(run)
        window = np.frombuffer(group.read_window(size * n * 4), dtype=np.float32)
    finally:
        dist.finalize(ctx=ctx)

    np.testing.assert_array_equal(window, expected[rank][0])
    np.testing.assert_array_equal(out.cpu().numpy(), expected[rank][1])
    print(f"rank={rank} MC2 AllToAllVWrite PASS ({n} FP32 elements per rank)", flush=True)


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
    if engine == "ccu":
        os.environ.setdefault("HCCL_OP_EXPANSION_MODE", "CCU_SCHED")
    start = time.monotonic()
    check_all_to_all_v_write(load_group(group_spec), engine, n)
    print(f"Context, kernel and launch finished after {time.monotonic() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["ccu"], default="ccu")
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
