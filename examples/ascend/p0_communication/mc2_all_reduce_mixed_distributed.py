"""Compile, launch and validate the two-rank MC2 AllReduce mixed with rank, remote, copy and UB ops."""

import argparse
import importlib
import time

import numpy as np

from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

RANKS = 2
N = 1024  # float32 elements per rank
BLOCKS = 28  # local AIV blocks: block 0 drives MC2, every block owns a slice of the epilogue
CHUNK = 8  # float32 elements per copy: a remote T.copy needs 32-byte aligned offsets and size


def make_mc2_all_reduce_mixed(*, n=N, ranks=RANKS):
    if ranks != 2:
        raise ValueError("The MC2 device context is bound to two ranks")
    if n <= 0:
        raise ValueError("n must be positive")
    if n % CHUNK:
        raise ValueError(f"n must be a multiple of {CHUNK} elements")

    # A block owns every CHUNK-th group of CHUNK elements, so no block writes another
    # block's region and every remote copy keeps 32-byte aligned offsets and size.
    chunks = n // CHUNK
    rounds = (chunks + BLOCKS - 1) // BLOCKS

    @T.prim_func
    def mc2_all_reduce_mixed(
        Partial: T.Tensor((n,), "float32"),
        Reduced: T.Tensor((n,), "float32"),
        Bias: T.Tensor((n,), "float32"),
        Out: T.Tensor((n,), "float32"),
        Count: T.Tensor((64,), "uint32"),
    ):
        with T.Kernel(BLOCKS, mesh=(ranks,)) as (rank, bx):
            world = T.world_size()
            current = T.rank()
            peer = (current + 1) % world

            # Mix T.alloc_shared, T.remote and T.copy: pull this block's groups of the peer
            # partial into UB, then to GM. The MTE3_S flag only orders one core, so a block
            # must never write outside the groups it owns.
            ub = T.alloc_shared((CHUNK,), "float32")
            for k in T.serial(rounds):
                if bx + k * BLOCKS < chunks:
                    start = (bx + k * BLOCKS) * CHUNK
                    T.copy(T.remote(Partial[start : start + CHUNK], peer=peer), ub)
                    T.ascend_set_flag("MTE2_MTE3", 0)
                    T.ascend_wait_flag("MTE2_MTE3", 0)
                    T.copy(ub, Out[start : start + CHUNK])
                    T.ascend_set_flag("MTE3_S", 0)
                    T.ascend_wait_flag("MTE3_S", 0)

            # Prepare: element-wise sum. Each rank keeps a full copy in Reduced.
            work = T.mc2_all_reduce(Partial, Reduced, op="sum")
            T.mc2_commit(work)
            for k in T.serial(rounds):
                if bx + k * BLOCKS < chunks:
                    start = (bx + k * BLOCKS) * CHUNK
                    for j in T.serial(CHUNK):
                        i = start + j
                        Out[i] = Partial[i] + Bias[i]

            # The initiating core waits; every block may consume Reduced now.
            T.mc2_wait(work)
            for k in T.serial(rounds):
                if bx + k * BLOCKS < chunks:
                    start = (bx + k * BLOCKS) * CHUNK
                    for j in T.serial(CHUNK):
                        i = start + j
                        Out[i] = Out[i] + Reduced[i]

            # Mix T.atomic_load: sample the local control word and keep the output unchanged on zero.
            seen = T.atomic_load(Count[0], memory_order="relaxed")
            if seen != 0:
                Out[0] = -1.0

    if n == N:
        return mc2_all_reduce_mixed
    return mc2_all_reduce_mixed.with_attr("global_symbol", f"mc2_all_reduce_mixed_{n}")


def reference(partials, biases):
    """Out on rank r is its own partial plus bias plus the sum of every partial."""
    total = sum(partials)
    return [partials[rank] + biases[rank] + total for rank in range(len(partials))]


def check_all_reduce_mixed(group, engine, n):
    import torch

    rank, size = group.rank(), group.size()
    assert size == RANKS, f"the group must hold {RANKS} ranks"
    # Small integer-valued FP32 inputs give an exact reference and differ by rank.
    rng = np.random.default_rng(0)
    partials = [rng.integers(-8, 9, (n,)).astype(np.float32) for _ in range(size)]
    biases = [rng.integers(-5, 6, (n,)).astype(np.float32) for _ in range(size)]
    expected = reference(partials, biases)

    device = f"npu:{torch.npu.current_device()}"
    partial = torch.from_numpy(partials[rank]).to(device)
    reduced = torch.from_numpy(np.zeros(n, dtype=np.float32)).to(device)
    bias = torch.from_numpy(biases[rank]).to(device)
    out = torch.from_numpy(np.full(n, np.nan, dtype=np.float32)).to(device)
    count = torch.from_numpy(np.zeros(64, dtype=np.uint32)).to(device)

    ctx = dist.init(mc2=dist.Mc2Config(engine=engine, group=group))
    try:
        kernel = dist.compile_kernel(make_mc2_all_reduce_mixed(n=n), ctx=ctx)
        run = dist.launch(kernel, partial, reduced, bias, out, count, ctx=ctx)
        dist.wait(run)
    finally:
        dist.finalize(ctx=ctx)

    np.testing.assert_array_equal(out.cpu().numpy(), expected[rank])
    np.testing.assert_array_equal(reduced.cpu().numpy(), sum(partials))
    counts = count.cpu().numpy()
    assert not counts.any(), counts
    print(f"rank={rank} MC2 AllReduce mixed PASS ({n} exact FP32 elements)", flush=True)


def load_group(spec):
    module_name, _, factory = spec.partition(":")
    return getattr(importlib.import_module(module_name), factory or "make_group")()


def run(engine, n, group_spec):
    start = time.monotonic()
    check_all_reduce_mixed(load_group(group_spec), engine, n)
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
