"""Export P0 AIC/AIV device code and optionally build native AIBIN artifacts."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from tilelang.ascend import language as T
from tilelang.ascend.distributed.codegen import compile_device, export_source
from tilelang.ascend.language import distributed as TD


def make_ag_gemm(
    *,
    pull: bool,
    bypass_inbox_l2: bool = False,
    serial_pull: bool = False,
    aiv_ub_mem: bool = False,
    rows: int = 256,
    cols: int = 256,
    schedule: str = "paired",
    tagged: bool = False,
):
    if schedule not in ("paired", "prefetch", "comm", "local") or (serial_pull and schedule != "paired"):
        raise ValueError("invalid schedule")
    if (schedule != "paired" or tagged or (rows, cols) != (256, 256)) and not aiv_ub_mem:
        raise ValueError("sweep is 9.1 Pull-only")
    if rows not in (64, 128, 256) or cols not in (16, 32, 64, 128, 192, 256, 384, 512) or rows * cols > 65536:
        raise ValueError("shape exceeds the tested staging or accumulator bounds")
    prefetch = schedule == "prefetch"
    comm_only = schedule == "comm"
    local_only = schedule == "local"
    tiles = 2048 // rows
    if (serial_pull or aiv_ub_mem) and not pull:
        raise ValueError("Serial control is Pull-only")
    if pull and bypass_inbox_l2:
        raise ValueError("Inbox L2 bypass is a Push diagnostic; leave the Pull control unchanged")
    inbox_l2 = "NOTALLOC_KEEP" if bypass_inbox_l2 else None
    symbol = "ag_gemm_pull_p0" if pull else ("ag_gemm_push_bypass_l2_p0" if bypass_inbox_l2 else "ag_gemm_p0")

    if aiv_ub_mem:
        symbol = "ag_gemm_pull_910_serial_p0" if serial_pull else "ag_gemm_pull_910_p0"
    elif serial_pull:
        symbol = "ag_gemm_pull_serial_p0"

    if tagged or schedule != "paired":
        tag = ("serial" if serial_pull else "overlap") if schedule == "paired" else schedule
        symbol = f"ag_gemm_pull_910_m{rows}_n{cols}_{tag}"

    # 950PR CANN 9.1 requires the group-local intra-block handshake here;
    # scope 2 compiled but stalled between AIV0 and AIC on the device.
    pull_sync = 4 if aiv_ub_mem else 2
    cube_wait = "PIPE_S" if aiv_ub_mem else "PIPE_MTE2"
    start_pipe = "PIPE_MTE2" if aiv_ub_mem else "PIPE_S"
    done_pipe = "PIPE_MTE3" if aiv_ub_mem else "PIPE_S"

    @T.prim_func
    def kernel(
        A: T.Tensor((2048, 128), "float32"),
        W: T.Tensor((cols, 128), "float32"),
        Inbox: T.Tensor((2 * rows, 128), "float32"),
        Ready: T.Tensor((2,), "uint64"),
        Ack: T.Tensor((2,), "uint64"),
        Out: T.Tensor((4096, cols), "float32"),
    ):
        with T.MixedKernel(1, sids=1):
            rank = TD.rank()
            peer = 1 - rank

            if not comm_only:
                with T.Cube():
                    a_l1 = T.alloc_l1((rows, 128), "float32")
                    w_l1 = T.alloc_l1((cols, 128), "float32")
                    acc = T.alloc_l0c((rows, cols), "float32")
                    T.set_hf32_mode(None)
                    T.copy(W, w_l1)
                    if not aiv_ub_mem:
                        T.ascend_rls_buf("PIPE_MTE1", 0)
                        T.ascend_rls_buf("PIPE_MTE1", 1)
                    for k in T.serial(tiles):
                        tile_row = k * rows
                        slot_row = k % 2 * rows
                        # Flag 2 schedules local GEMM ahead of, or after, the Pull.
                        if not prefetch and not local_only:
                            T.ascend_cross_core_wait_flag(pull_sync, cube_wait, 2)
                        T.copy(A[tile_row : tile_row + rows, :], a_l1)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                        T.ascend_pipe_barrier("PIPE_ALL")
                        T.copy(acc, Out[rank * 2048 + tile_row, 0])
                        T.ascend_pipe_barrier("PIPE_ALL")

                        if not local_only:
                            # Order this AIC MTE2 load after the local handoff. In Push
                            # that handoff carries a counter observation, not acquire.
                            T.ascend_cross_core_wait_flag(pull_sync, cube_wait, 3)
                            if prefetch and k + 1 < tiles:
                                # Ready was consumed; slot for k+1 is free (k-1 finished).
                                T.ascend_cross_core_set_flag(pull_sync, "PIPE_S", 4)
                            # Push diagnostic changes only this DMA's L2 policy, not
                            # the transport, handoff, or source/destination reuse rules.
                            T.copy(Inbox[slot_row : slot_row + rows, :], a_l1, l2_cache_ctrl=inbox_l2)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.gemm(a_l1, w_l1, acc, transpose_B=True, clear_accum=True)
                            T.ascend_pipe_barrier("PIPE_ALL")
                            T.copy(acc, Out[peer * 2048 + tile_row, 0])
                            T.ascend_pipe_barrier("PIPE_ALL")
                            # Conservative: complete remote tile consumption before ACK.
                            if not prefetch:
                                T.ascend_cross_core_set_flag(pull_sync, "PIPE_FIX", 4)
                    if not aiv_ub_mem:
                        T.ascend_get_buf("PIPE_M", 0)
                        T.ascend_get_buf("PIPE_M", 1)

            if not local_only:
                with T.Vector(1):
                    for k in T.serial(tiles):
                        slot = k % 2
                        generation = k // 2 + 1
                        tile_row = k * rows
                        slot_row = slot * rows
                        if pull:
                            # A is immutable on every rank throughout the launch.
                            if aiv_ub_mem and not serial_pull and not prefetch and not comm_only:
                                T.ascend_cross_core_set_flag(pull_sync, start_pipe, 2)
                            req = TD.get(
                                TD.remote(A[tile_row : tile_row + rows, :], peer=peer),
                                Inbox[slot_row : slot_row + rows, :],
                            )
                            if not aiv_ub_mem and not serial_pull:
                                T.ascend_cross_core_set_flag(pull_sync, start_pipe, 2)
                            TD.wait(req)
                            if serial_pull:
                                T.ascend_cross_core_set_flag(pull_sync, start_pipe, 2)
                            # Publish LOCAL Get completion, not a remote RELAX counter.
                            if not comm_only:
                                T.ascend_cross_core_set_flag(pull_sync, done_pipe, 3)
                                if not prefetch or k + 1 < tiles:
                                    T.ascend_cross_core_wait_flag(pull_sync, "PIPE_S", 4)
                        else:
                            if k >= 2:
                                TD._legacy_wait_until(Ack[slot], value=generation - 1)
                            req = TD._legacy_put_signal(
                                A[tile_row : tile_row + rows, :],
                                TD.remote(Inbox[slot_row : slot_row + rows, :], peer=peer),
                                signal=TD.remote(Ready[slot], peer=peer),
                            )
                            T.ascend_cross_core_set_flag(2, "PIPE_S", 2)
                            TD.wait(req)
                            TD._legacy_wait_until(Ready[slot], value=generation)
                            # Diagnostic RELAX observation -> local AIC handoff.
                            # A future documented acquire belongs before this handoff
                            # or in the consumer load path, with the required scope.
                            T.ascend_cross_core_set_flag(2, "PIPE_S", 3)
                            T.ascend_cross_core_wait_flag(2, "PIPE_S", 4)
                            TD.wait(TD._legacy_signal(TD.remote(Ack[slot], peer=peer)))
            else:
                with T.Vector(1):
                    T.ascend_pipe_barrier("PIPE_ALL")

    return kernel.with_attr("global_symbol", symbol)


ag_gemm_p0 = make_ag_gemm(pull=False)
ag_gemm_push_bypass_l2_p0 = make_ag_gemm(pull=False, bypass_inbox_l2=True)
ag_gemm_pull_p0 = make_ag_gemm(pull=True)


@T.prim_func
def region_p0(
    X: T.Tensor((64,), "int32"),
    Y: T.Tensor((64,), "int32"),
    Flag: T.Tensor((2,), "uint64"),
):
    with T.Kernel(1):
        peer = TD.world_size() - 1 - TD.rank()
        TD.wait(TD.put(X[8:15], TD.remote(Y[16:23], peer=peer)))
        TD.wait(TD.get(TD.remote(Y[16:23], peer=peer), X[32:39]))
        TD.wait(TD.put(X[0:0], TD.remote(Y[0:0], peer=peer)))
        TD.wait(TD.get(TD.remote(Y[0:0], peer=peer), X[0:0]))
        TD.wait(TD._legacy_put_signal(X[0:0], TD.remote(Y[0:0], peer=peer), signal=TD.remote(Flag[1], peer=peer)))
        TD._legacy_wait_until(Flag[1], value=4294967296)


@T.prim_func
def pull_copy_910_p0(X: T.Tensor((64,), "int32"), Y: T.Tensor((64,), "int32")):
    with T.Kernel(1):
        peer = TD.world_size() - 1 - TD.rank()
        TD.wait(TD.get(TD.remote(X[8:24], peer=peer), Y[16:32]))
        TD.wait(TD.get(TD.remote(X[0:0], peer=peer), Y[0:0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/p0-step3"))
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--backend", choices=("ain", "aiv_ub_mem"), default="ain")
    parser.add_argument("--sweep-shape", nargs=2, type=int, metavar=("ROWS", "N"))
    args = parser.parse_args()
    if args.sweep_shape and args.backend != "aiv_ub_mem":
        parser.error("--sweep-shape requires the aiv_ub_mem backend")
    args.output.mkdir(parents=True, exist_ok=True)
    pull_only = args.backend == "aiv_ub_mem"
    funcs = (
        (make_ag_gemm(pull=True, aiv_ub_mem=True), make_ag_gemm(pull=True, aiv_ub_mem=True, serial_pull=True), pull_copy_910_p0)
        if pull_only else (ag_gemm_p0, ag_gemm_push_bypass_l2_p0, ag_gemm_pull_p0, region_p0)
    )
    if args.sweep_shape:
        rows, cols = args.sweep_shape
        common = dict(pull=True, aiv_ub_mem=True, rows=rows, cols=cols, tagged=True)
        funcs = (
            make_ag_gemm(**common, serial_pull=True),
            *(make_ag_gemm(**common, schedule=schedule) for schedule in ("paired", "prefetch", "comm", "local")),
            pull_copy_910_p0,
        )
    for func in funcs:
        artifact = export_source(func, allow_relaxed_polling=not pull_only and func is not ag_gemm_pull_p0, backend=args.backend)
        metadata = asdict(artifact)
        stem = args.output / artifact.symbol
        stem.with_suffix(".asc").write_text(metadata.pop("source"))
        stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(stem.with_suffix(".asc"), flush=True)
        if args.compile:
            out = stem.with_suffix(".aibin")
            binary = compile_device(artifact, path_target=out)
            assert binary[:4] == b"\x7fELF"
            print(f"{out}: dav-3510 ELF, {len(binary)} bytes", flush=True)


if __name__ == "__main__":
    main()
