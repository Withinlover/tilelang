"""Compile, launch and validate one two-card AllGather + GEMM from Python."""

import argparse
import time

import numpy as np

from tilelang.ascend import distributed as dist
from tilelang.ascend import language as T

from ag_gemm_mesh import K, M, N, make_ag_gemm_mesh


@T.prim_func
def peer_copy(A: T.Tensor((32, 8), "int32"), Out: T.Tensor((32, 8), "int32")):
    with T.Kernel(mesh=(2,), blocks=32) as (rank, block):
        remote = T.remote(A[block : block + 1, :], peer=1 - rank)
        T.wait(T.get(remote, Out[block : block + 1, :]))


def check_link(mesh, kernel):
    src = dist.alloc_window((32, 8), "int32", mesh=mesh)
    dst = dist.alloc_local((32, 8), "int32", mesh=mesh)
    inputs = [np.arange(256, dtype=np.int32).reshape(32, 8) + r * 10000 for r in range(2)]
    for rank, data in enumerate(inputs):
        src.copy_from(rank, data)
        dst.copy_from(rank, np.full((32, 8), -1, dtype=np.int32))
    dist.wait(dist.launch(kernel, src, dst, mesh=mesh))
    for rank in range(2):
        np.testing.assert_array_equal(dst.numpy(rank), inputs[1 - rank])
        print(f"rank={rank} peer copy PASS (256 exact int32 elements)", flush=True)
    dist.close(src)
    dist.close(dst)


def reference(inputs, weight):
    return np.concatenate(inputs, axis=0) @ weight.T


def check_gemm(mesh, kernel):
    # Small integer-valued FP32 inputs give an exact reference and differ by rank.
    rng = np.random.default_rng(0)
    inputs = [rng.integers(-8, 9, (M, K)).astype(np.float32) for _ in range(2)]
    weights = [rng.integers(-5, 6, (N, K)).astype(np.float32) for _ in range(2)]

    a = dist.alloc_window((M, K), "float32", mesh=mesh)
    w = dist.alloc_local((N, K), "float32", mesh=mesh)
    inbox = dist.alloc_local((M, K), "float32", mesh=mesh)
    out = dist.alloc_local((2 * M, N), "float32", mesh=mesh)
    for rank, (a_rank, w_rank) in enumerate(zip(inputs, weights, strict=True)):
        a.copy_from(rank, a_rank)
        w.copy_from(rank, w_rank)
        out.copy_from(rank, np.full((2 * M, N), np.nan, dtype=np.float32))

    dist.wait(dist.launch(kernel, a, w, inbox, out, mesh=mesh))
    for rank, weight in enumerate(weights):
        expected = reference(inputs, weight)
        np.testing.assert_array_equal(out.numpy(rank), expected)
        print(f"rank={rank} AllGather + GEMM PASS ({expected.size} exact FP32 elements)", flush=True)
    for resource in (a, w, inbox, out):
        dist.close(resource)


def run(devices, blocks=28):
    start = time.monotonic()
    print(f"Compiling device kernels for logical IDs {devices}", flush=True)
    copy = dist.compile_mesh(peer_copy)
    gemm = dist.compile_mesh(make_ag_gemm_mesh(ranks=2, blocks=blocks))
    print(f"Opening UB_MEM mesh after {time.monotonic() - start:.1f} s of device compilation", flush=True)
    mesh = dist.init_mesh(devices, (2,))
    try:
        check_link(mesh, copy)
        check_gemm(mesh, gemm)
    finally:
        dist.finalize(mesh=mesh)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs=2, required=True, metavar=("DEV0", "DEV1"))
    parser.add_argument("--blocks", type=int, default=28, choices=(28, 32))
    args = parser.parse_args()
    if any(dev < 0 for dev in args.devices) or len(set(args.devices)) != 2:
        parser.error("select two distinct nonnegative logical device IDs")
    run(args.devices, args.blocks)


if __name__ == "__main__":
    main()
