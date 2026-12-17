"""Compile, launch and validate the two-card MC2 AllReduce from Python."""

import argparse
import importlib
import time

import numpy as np

from tilelang.ascend import distributed as dist

from mc2_all_reduce import N, RANKS, make_mc2_all_reduce


def reference(partials, biases):
    """Out on rank r is its own partial plus bias plus the sum of every partial."""
    total = sum(partials)
    return [partials[rank] + biases[rank] + total for rank in range(len(partials))]


def check_all_reduce(group, engine, n):
    import torch

    rank, size = group.rank(), group.size()
    assert size == RANKS, f"the group must hold {RANKS} ranks"
    # Small integer-valued FP32 inputs give an exact reference and differ by rank.
    rng = np.random.default_rng(0)
    partials = [rng.integers(-8, 9, (n,)).astype(np.float32) for _ in range(size)]
    biases = [rng.integers(-5, 6, (n,)).astype(np.float32) for _ in range(size)]
    expected = reference(partials, biases)

    device = f"npu:{torch.npu.current_device()}"
    # The tensors are built on the host and copied: the CANN 9.3 operator package
    # in this environment has no fill-op kernels, so zeros/full on device fail.
    partial = torch.from_numpy(partials[rank]).to(device)
    reduced = torch.from_numpy(np.zeros(n, dtype=np.float32)).to(device)
    bias = torch.from_numpy(biases[rank]).to(device)
    out = torch.from_numpy(np.full(n, np.nan, dtype=np.float32)).to(device)

    ctx = dist.init(mc2=dist.Mc2Config(engine=engine, group=group))
    try:
        kernel = dist.compile_kernel(make_mc2_all_reduce(n=n), ctx=ctx)
        run = dist.launch(kernel, partial, reduced, bias, out, ctx=ctx)
        dist.wait(run)
    finally:
        dist.finalize(ctx=ctx)

    np.testing.assert_array_equal(out.cpu().numpy(), expected[rank])
    np.testing.assert_array_equal(reduced.cpu().numpy(), sum(partials))
    print(f"rank={rank} MC2 AllReduce PASS ({n} exact FP32 elements)", flush=True)


def load_group(spec):
    module_name, _, factory = spec.partition(":")
    return getattr(importlib.import_module(module_name), factory or "make_group")()


def run(engine, n, group_spec):
    start = time.monotonic()
    check_all_reduce(load_group(group_spec), engine, n)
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
