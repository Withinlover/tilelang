"""Build on a CANN 9.1 SDK host; execute the AOT bundle from Python on 950PR."""

import argparse
from pathlib import Path

import numpy as np

from tilelang.ascend import distributed as dist


def build(output):
    from ag_gemm_mesh import make_ag_gemm_mesh, mesh_copy

    output.mkdir(parents=True, exist_ok=True)
    dist.compile_mesh(mesh_copy, output=output / "copy.aibin")
    dist.compile_mesh(make_ag_gemm_mesh(blocks=28), output=output / "gemm28.aibin")


def copy_case(mesh, kernel):
    # Occupy offset zero to exercise peer-address adjustment for a later allocation.
    pad = dist.alloc_window((8,), "int32", mesh=mesh)
    source = dist.alloc_window((32, 8), "int32", mesh=mesh)
    out = dist.alloc_local((32, 8), "int32", mesh=mesh)
    inputs = [np.arange(256, dtype=np.int32).reshape(32, 8) + 100000 * (r + 1) for r in range(4)]
    for r, data in enumerate(inputs):
        pad.copy_from(r, np.full((8,), -17 - r, np.int32))
        source.copy_from(r, data)
        out.copy_from(r, np.full((32, 8), -4321, np.int32))
    dist.wait(dist.host.barrier(mesh=mesh))
    dist.wait(dist.launch(kernel, source, out, mesh=mesh))
    for r in range(4):
        peer = (r % 2 * 2 + r // 2 + 2) % 4
        np.testing.assert_array_equal(out.numpy(r), inputs[peer])
        np.testing.assert_array_equal(pad.numpy(r), np.full((8,), -17 - r, np.int32))
        print(f"rank={r} Python mesh copy PASS, peer={peer}", flush=True)
    dist.close(source)
    dist.close(pad)
    dist.close(out)


def gemm_case(mesh, kernel):
    m, k, n = 2048, 128, 128
    a = dist.alloc_window((m, k), "float32", mesh=mesh)
    w = dist.alloc_local((n, k), "float32", mesh=mesh)
    inbox = dist.alloc_local((3 * m, k), "float32", mesh=mesh)
    out = dist.alloc_local((4 * m, n), "float32", mesh=mesh)

    def make(rank, rows, cols, seed, scale, modulo, offset):
        seq = np.arange(rank * rows * cols, (rank + 1) * rows * cols, dtype=np.uint32)
        return ((((seq ^ np.uint32(seed)) * np.uint32(scale)) >> np.uint32(offset)) % modulo).astype(np.float32).reshape(
            rows, cols
        ) - modulo // 2

    src = [make(r, m, k, 0x1234, 0x9E3779B9, 17, 16) for r in range(4)]
    weights = [make(r, n, k, 0x5678, 0x85EBCA6B, 11, 18) for r in range(4)]
    for r in range(4):
        a.copy_from(r, src[r])
        w.copy_from(r, weights[r])
        out.copy_from(r, np.full((4 * m, n), np.nan, np.float32))
    dist.wait(dist.host.barrier(mesh=mesh))
    # Original DSL order, not the lowered A, Inbox, Out, W order.
    work = dist.launch(kernel, a, w, inbox, out, mesh=mesh)
    dist.wait(work)
    gathered = np.concatenate(src)
    for r in range(4):
        expected = gathered @ weights[r].T
        np.testing.assert_array_equal(out.numpy(r), expected)
        print(f"rank={r} Python mesh 4x28 AllGather + GEMM PASS ({expected.size} exact FP32 elements)", flush=True)
    for resource in (a, w, inbox, out):
        dist.close(resource)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for AOT binaries and manifests")
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--library", type=Path, help="Path to libtilelang_mesh_host.so")
    parser.add_argument("--devices", type=int, nargs=4)
    parser.add_argument("--case", choices=("copy", "gemm28"), default="gemm28")
    args = parser.parse_args()
    if args.build:
        build(args.output)
        return
    if args.library is None or args.devices is None:
        parser.error("device execution requires --library and --devices")
    kernel = dist.load_mesh(args.output / f"{args.case}.aibin")
    mesh = dist.init_mesh(args.devices, kernel.mesh_shape, library=args.library)
    try:
        (copy_case if args.case == "copy" else gemm_case)(mesh, kernel)
    finally:
        dist.finalize(mesh=mesh)


if __name__ == "__main__":
    main()
