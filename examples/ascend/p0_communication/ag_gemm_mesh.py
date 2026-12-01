"""Single-node 4-rank × 32-block Get/Wait AllGather + GEMM (CANN 9.1)."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.language import distributed as TD

RANKS = 4
BLOCKS = 32
ROWS, K, N = 64, 128, 128
M = BLOCKS * ROWS


def make_ag_gemm_mesh(*, blocks=BLOCKS):
    m = blocks * ROWS

    @T.prim_func
    def ag_gemm_mesh(
        A: T.Tensor((m, K), "float32"),
        W: T.Tensor((N, K), "float32"),
        Inbox: T.Tensor(((RANKS - 1) * m, K), "float32"),
        Out: T.Tensor((RANKS * m, N), "float32"),
    ):
        with TD.Kernel(mesh=(RANKS,), blocks=blocks, mixed=True) as (rank, bx):
            row = bx * ROWS
            with T.Cube():
                a_l1 = T.alloc_l1((ROWS, K), "float32")
                w_l1 = T.alloc_l1((N, K), "float32")
                acc = T.alloc_l0c((ROWS, N), "float32")
                T.set_hf32_mode(None)
                T.copy(W, w_l1)
                T.copy(A[row : row + ROWS, :], a_l1)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                T.ascend_pipe_barrier("PIPE_ALL")
                T.copy(acc, Out[rank * m + row, 0])
                T.ascend_pipe_barrier("PIPE_ALL")

                for i in T.serial(RANKS - 1):
                    peer = (rank + i + 1) % RANKS
                    slot = i * m + row
                    # Flags are local to this AIC/AIV group; one generation
                    # per flag. No block reads another block's Inbox slots.
                    T.ascend_cross_core_wait_flag(4, "PIPE_S", i + 2)
                    T.copy(Inbox[slot : slot + ROWS, :], a_l1)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                    T.ascend_pipe_barrier("PIPE_ALL")
                    T.copy(acc, Out[peer * m + row, 0])
                    T.ascend_pipe_barrier("PIPE_ALL")

            with T.Vector(1):
                for i in T.serial(RANKS - 1):
                    peer = (rank + i + 1) % RANKS
                    slot = i * m + row
                    req = TD.get(TD.remote(A[row : row + ROWS, :], peer=peer), Inbox[slot : slot + ROWS, :])
                    TD.wait(req)
                    T.ascend_cross_core_set_flag(4, "PIPE_MTE3", i + 2)

    return ag_gemm_mesh


@T.prim_func
def mesh_copy(A: T.Tensor((BLOCKS, 8), "int32"), Out: T.Tensor((BLOCKS, 8), "int32")):
    # Synthetic 2×2 logical mesh on the four cards, not a physical link claim.
    with TD.Kernel(mesh=(2, 2), blocks=BLOCKS) as (group, dev, bx):
        peer = (dev * 2 + group + 2) % RANKS
        TD.wait(TD.get(TD.remote(A[bx : bx + 1, :], peer=peer), Out[bx : bx + 1, :]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases = (
        (mesh_copy, ("A", "Out"), (2, 2)),
        (make_ag_gemm_mesh(), ("A", "Inbox", "Out", "W"), (RANKS,)),
    )
    for func, params, shape in cases:
        artifact = export_source(func, backend="aiv_ub_mem_mesh")
        if (artifact.device_params, artifact.blocks, artifact.mesh_shape) != (params, BLOCKS, shape):
            raise RuntimeError(f"Runner ABI does not match {artifact.symbol}")
        metadata = asdict(artifact)
        stem = args.output / artifact.symbol
        stem.with_suffix(".asc").write_text(metadata.pop("source"))
        stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        if args.compile:
            compile_device(artifact, path_target=stem.with_suffix(".aibin"))


if __name__ == "__main__":
    main()
